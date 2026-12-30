"""
Indexer - walks directories, chunks files, embeds, and stores.
Handles incremental updates by comparing content hashes.

Memory safety:
  - A file-based lock prevents multiple `ragdoll index` processes from
    running ONNX inference simultaneously (the main source of OOM on
    machines with <= 24 GB RAM).
  - Batch size adapts to available memory: smaller batches on constrained
    machines, larger on well-provisioned ones.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import signal
import stat
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import git

from .chunker import chunk_file, clear_caches, is_undecided, should_skip, MAX_FILE_SIZE, SKIP_DIRS
from .embedder import Embedder, _MAX_BATCH_COUNT
from .search import pack_vector
from .store import MEMORY_REPO, VectorStore

logger = logging.getLogger(__name__)

def _embed_throttle() -> float:
    """Seconds to sleep after each embed batch (from RAGDOLL_THROTTLE_MS).

    Lets a big index stay cool and the machine responsive by capping the embed
    duty cycle, at the cost of wall-clock time. 0 (default) = full speed.
    """
    try:
        return max(0.0, float(os.environ.get("RAGDOLL_THROTTLE_MS", "0")) / 1000.0)
    except ValueError:
        return 0.0


# --- Adaptive batch sizing --------------------------------------------------
# ONNX working-set per batch is roughly: batch_size * max_chunk_chars * 4 bytes
# (tokenizer + attention). We pick batch size based on available RAM so a
# single ragdoll process stays well under pressure, even when the user has
# Chrome, Cursor, Slack, and Zoom open.
#
# Override with RAGDOLL_BATCH_SIZE env var.

_DEFAULT_BATCH_SIZES = {
    "low":    16,   # <= 8 GB RAM
    "medium": 32,   # 8-16 GB
    "high":   64,   # 16-32 GB
    "ultra":  128,  # > 32 GB
}


def _adaptive_batch_size() -> int:
    """Pick a batch size based on total system RAM.

    Conservative: we assume the user is running other apps. A single
    batch of 64 chunks at 8000 chars each uses ~200 MB of ONNX working
    memory. That's fine on 16+ GB machines but can push a 8 GB machine
    into swap when combined with editors, browsers, etc.
    """
    env = os.environ.get("RAGDOLL_BATCH_SIZE")
    if env:
        return int(env)

    try:
        import platform
        if platform.system() == "Darwin":
            # macOS: sysctl is reliable and fast
            import subprocess
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True, timeout=2,
            ).strip()
            total_bytes = int(out)
        else:
            # Linux: /proc/meminfo
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_bytes = int(line.split()[1]) * 1024
                        break
                else:
                    total_bytes = 0
    except Exception:
        return _DEFAULT_BATCH_SIZES["medium"]  # safe default

    gb = total_bytes / (1024 ** 3)
    if gb <= 8:
        return _DEFAULT_BATCH_SIZES["low"]
    elif gb <= 16:
        return _DEFAULT_BATCH_SIZES["medium"]
    elif gb <= 32:
        return _DEFAULT_BATCH_SIZES["high"]
    else:
        return _DEFAULT_BATCH_SIZES["ultra"]


BATCH_SIZE = _adaptive_batch_size()

# Pipeline tuning (directory indexing). A producer thread reads + chunks files
# (disk I/O + CPU) while the main thread embeds (ONNX releases the GIL during
# inference) and writes to SQLite. Chunks are batched across files so the model
# always gets full batches instead of one underfull batch per small file.
#   - PLAN_QUEUE_MAX: how many planned files may wait ahead of the embedder.
#     Bounded so a fast producer can't read the whole repo into RAM.
#   - ROW_FLUSH: how many rows to upsert per transaction (keeps the write
#     amortised without holding the write lock for long).
PLAN_QUEUE_MAX = int(os.environ.get("RAGDOLL_PLAN_QUEUE", 16))
ROW_FLUSH = int(os.environ.get("RAGDOLL_ROW_FLUSH", 512))

# How many pending chunks to accumulate before embedding them. Each window is
# length-sorted to minimise padding waste (onnxruntime pads every sequence in a
# batch to the longest), so a bigger pool means each padded batch is tighter.
# Buffering chunks is cheap (~700 chars each), the producer keeps refilling it,
# so a window well above BATCH_SIZE is a free win.
# Tunable via RAGDOLL_EMBED_WINDOW.
EMBED_WINDOW = int(os.environ.get("RAGDOLL_EMBED_WINDOW", max(BATCH_SIZE * 8, 1024)))

# How many chunks of a window go to the embedder per call. Ctrl+C takes effect
# between calls, so this bounds how long a cancel takes. Larger calls would gain
# nothing: the embedder splits them into batches of _MAX_BATCH_COUNT anyway.
EMBED_BATCH = min(BATCH_SIZE, _MAX_BATCH_COUNT)

# --- Process lock ------------------------------------------------------------
# Prevents multiple `ragdoll index` invocations from loading ONNX models
# simultaneously. Each ONNX model load allocates ~500 MB; 5 parallel
# processes = ~2.5 GB just for model weights, plus per-batch working memory.
# On a 24 GB machine with normal app usage, that's a guaranteed OOM.

_LOCK_PATH = Path(os.environ.get("RAGDOLL_HOME", Path.home() / ".ragdoll")) / ".index.lock"

# Heartbeat file a running index writes so `ragdoll status` can report live
# progress (repo, files done/total, PID to kill). Best-effort: any IO error is
# swallowed so a status write never breaks an index run.
_STATUS_PATH = Path(os.environ.get("RAGDOLL_HOME", Path.home() / ".ragdoll")) / "index.status"


def _write_status(repo: str, done: int, total: int) -> None:
    """Atomically update the index heartbeat file. Never raises."""
    try:
        _STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "pid": os.getpid(),
            "repo": repo,
            "done": done,
            "total": total,
            "updated_at": time.time(),
        }))
        tmp.replace(_STATUS_PATH)
    except Exception:
        pass


def _clear_status() -> None:
    """Remove the heartbeat file when a run ends. Never raises."""
    try:
        _STATUS_PATH.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass

# How long a second process waits for the ONNX inference lock before giving up.
# Overridable so power users on beefier machines can wait longer if they want to
# queue back-to-back runs. Kept short by default: waiting 10 minutes silently
# (the old behaviour) looks exactly like a hang.
_DEFAULT_LOCK_TIMEOUT = int(os.environ.get("RAGDOLL_LOCK_TIMEOUT", "120"))


class LockBusy(RuntimeError):
    """Raised when the single-inference lock can't be acquired in time.

    Signals that another ragdoll process is already running the model. Callers
    should surface a friendly message and exit rather than loading a second
    ~500 MB model and risking OOM.
    """


@contextmanager
def _index_lock(timeout: Optional[int] = None, *, purpose: str = "index"):
    """File lock so only one ragdoll process runs ONNX inference at a time.

    Loading the model costs ~500 MB; letting several processes do it at once is
    the main cause of OOM on memory-constrained machines. A second process
    prints a one-line notice, waits up to `timeout` seconds, then raises
    `LockBusy` (fail fast) instead of blocking silently or piling on another
    model.

    `purpose="search"` uses a lock of its own: searches take turns with each
    other, but do not have to wait for an index run that may take hours.

    Uses fcntl on Unix. On platforms without fcntl, skips locking (better to
    risk contention than to crash).
    """
    if timeout is None:
        timeout = _DEFAULT_LOCK_TIMEOUT
    try:
        import fcntl
    except ImportError:
        # Windows or other platform without fcntl -- skip locking
        yield
        return

    lock_path = _LOCK_PATH.with_name(".search.lock") if purpose == "search" else _LOCK_PATH
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = None
    try:
        lock_fd = open(lock_path, "w")
        deadline = time.monotonic() + timeout
        notified = False
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (BlockingIOError, OSError):
                if time.monotonic() > deadline:
                    raise LockBusy(
                        f"Another ragdoll process is using the model - timed out "
                        f"after {timeout}s waiting to {purpose}. It's still running, "
                        f"not stuck; retry shortly or set RAGDOLL_LOCK_TIMEOUT to wait longer."
                    )
                if not notified:
                    print(
                        f"Another ragdoll process is using the model - "
                        f"waiting up to {timeout}s to {purpose}...",
                        file=sys.stderr,
                        flush=True,
                    )
                    notified = True
                time.sleep(1)
        yield
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except Exception:
                pass
            lock_fd.close()


_model_checked = False  # only validate once per process


@lru_cache(maxsize=4096)
def _real_case_dir(parent: Path) -> dict[str, str]:
    """Return {lowercased_name: actual_on_disk_name} for entries of `parent`.

    Used by `_canonical_path` to recover the true casing of each path
    component on case-insensitive filesystems (macOS APFS/HFS+, Windows NTFS).
    Cached because directories rarely change during a single index run.
    """
    try:
        return {e.name.lower(): e.name for e in os.scandir(parent)}
    except OSError:
        return {}


def _canonical_path(p: Path) -> Path:
    """Return `p` with the actual on-disk casing for every component.

    macOS's filesystem is case-insensitive but case-preserving - `Path.resolve()`
    keeps whatever casing the user typed (`/RAGdoll` vs `/ragdoll`). Indexing
    with two different casings creates two unrelated sets of chunk rows in the
    DB and forces a full re-embed every time the casing changes. Walking each
    component and looking up the directory entry gives us a stable, canonical
    string regardless of how the user typed the path.
    """
    p = p.resolve()
    parts = p.parts
    if not parts:
        return p
    cur = Path(parts[0])  # filesystem root, e.g. "/"
    for part in parts[1:]:
        entries = _real_case_dir(cur)
        cur = cur / entries.get(part.lower(), part)
    return cur


def repo_filter(repo: Optional[str]) -> Optional[str]:
    """Turn a repo as typed (`.`, `~/x`, trailing slash, a folder in it) into the form stored in the DB."""
    if not repo:
        return None
    if repo == MEMORY_REPO:
        return repo
    p = Path(repo).expanduser()
    if not p.is_dir():
        return str(p)
    return _find_repo_root(_canonical_path(p))


@lru_cache(maxsize=128)
def _find_repo_root(path: Path) -> str:
    """Resolve the git repo root for a directory. Cached - avoids re-reading .git per file."""
    try:
        repo = git.Repo(path, search_parent_directories=True)
        root = repo.working_tree_dir
        if root is None:
            return str(path)
        return root
    except git.InvalidGitRepositoryError:
        return str(path)


def _is_rebasing(path: Path) -> bool:
    """True while a rebase runs. Files of the commits it replays are off disk then."""
    root = Path(_find_repo_root(path))
    try:
        git_dir = Path(git.Repo(root).git_dir)
    except (git.InvalidGitRepositoryError, git.NoSuchPathError):
        return False
    return any((git_dir / name).exists() for name in ("rebase-merge", "rebase-apply"))


def _is_gone(path: Path) -> bool:
    """True if a stored file that the walk did not visit has to leave the index.

    That takes proof: it is deleted, or it is something the walk skips on
    purpose. A permission or IO error proves nothing, so the rows are kept.
    """
    try:
        mode = os.stat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        # An unmounted volume leaves an empty folder behind. Git removes emptied
        # folders, so finding one is a better sign of that than of a deletion.
        parent = next(p for p in path.parents if p.is_dir())
        try:
            return any(not e.name.startswith(".") for e in os.scandir(parent))
        except OSError:
            return False
    except OSError:
        return False
    if is_undecided(path):
        return False
    # Stored paths are fully resolved, with the casing on disk. If that no longer
    # holds, a folder became a symlink or was renamed from Docs to docs.
    return not stat.S_ISREG(mode) or should_skip(path) or str(_canonical_path(path)) != str(path)


def _is_blank(path: Path) -> bool:
    """True if a file that produced no chunks really has nothing to index.

    chunk_file() returns nothing for a file it cannot read, too. The rows of such
    a file are kept. Once the file proves readable, chunk_file() is asked again
    in case the error was a passing one.
    """
    if is_undecided(path):
        return False
    if should_skip(path):
        return True
    try:
        with open(path, "rb") as f:
            f.read(MAX_FILE_SIZE)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return not chunk_file(path)


@dataclass
class FilePlan:
    """Result of planning one file: what to write, move, and delete.

    Produced without touching the DB or the embedder, so it can be built on a
    background thread while the main thread embeds the previous batch.
    """
    path: Path
    repo: str
    raw_count: int
    to_write: list = field(default_factory=list)     # (idx, rc, hash) - new content at this index
    moved: list = field(default_factory=list)        # (path, idx, start, end) - only lines differ
    removed: list = field(default_factory=list)      # chunk indices to delete
    unchanged: int = 0                               # chunks whose content is already stored


class Indexer:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self._store = store
        self._embedder = embedder
        self._cancelled = False
        # Per-run stats, reset at the start of each index_path() call so the
        # CLI can report embedded-vs-reused-vs-unchanged instead of one opaque
        # total (a resume of a partial index otherwise looks like a full rebuild).
        self._last_embedded = 0
        self._last_reused = 0
        self._last_unchanged = 0
        # Chunks removed along with their file: deleted, excluded or emptied
        self._last_pruned = 0
        # What `ragdoll status` shows: (repo, files done, total). None for a
        # single file, which is over too soon to report on.
        self._progress: tuple[str, int, int] | None = None
        self._last_beat = 0.0

    def cancel(self) -> None:
        """Request graceful cancellation. Honored between files and batches."""
        self._cancelled = True

    def _heartbeat(self) -> None:
        """Tell `ragdoll status` this run is alive, at most once a second.

        Also called between embed batches: one window of chunks can take minutes,
        and without a beat `status` would call a healthy run stalled.
        """
        now = time.monotonic()
        if self._progress and now - self._last_beat >= 1.0:
            _write_status(*self._progress)
            self._last_beat = now

    @contextmanager
    def _sigint_handler(self):
        """Install a SIGINT handler that flips the cancellation flag.

        onnxruntime's `model.embed()` is a C call that won't return mid-batch
        even when SIGINT fires - Python only delivers the signal when control
        re-enters the interpreter. We can't interrupt the in-flight batch, but
        we can guarantee the loop stops at the next safe point (between files
        or between batches) instead of running to completion.

        First Ctrl+C: set flag, log a notice, keep going to a safe stop.
        Second Ctrl+C: handled by the OS, which kills the process at once.
        """
        if signal.getsignal(signal.SIGINT) is None:
            # Non-main thread - can't install signal handlers. No-op.
            yield
            return

        def handler(signum, frame):
            self._cancelled = True
            # Restore default so the next signal kills the process
            signal.signal(signal.SIGINT, signal.SIG_DFL)
            logger.warning(
                "Cancellation requested - finishing current batch then stopping. "
                "Press Ctrl+C again to abort immediately."
            )

        try:
            previous = signal.signal(signal.SIGINT, handler)
        except ValueError:
            # Not in main thread; can't install
            yield
            return
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)

    def index_path(
        self,
        path: Path,
        progress: Optional[Callable[[int, int], None]] = None,
        force: bool = False,
    ) -> int:
        """Index a file or directory. Returns number of chunks indexed.

        Acquires a file lock so only one ragdoll process runs ONNX
        inference at a time, preventing parallel OOM on memory-constrained
        machines.

        Args:
            progress: Optional callback(files_done, total_files) for progress reporting.
            force: Embed everything again, for example after a model switch. Rows
                are overwritten one batch at a time and never deleted up front, so
                a crash or cancel leaves the remaining old rows searchable.
        """
        # Reset cancellation flag and per-run stats for this run
        self._cancelled = False
        self._last_embedded = 0
        self._last_reused = 0
        self._last_unchanged = 0
        self._last_pruned = 0

        # Validate embedding model against DB on first call. A forced run is
        # there to replace the vectors of another model, so it has no use for the
        # warning. It still records the model if the DB has none.
        global _model_checked
        if not _model_checked and not (force and self._store.get_meta("embed_model")):
            self._store.check_embed_model(self._embedder.model_name, self._embedder.dim)
            _model_checked = True

        # The daemon indexes many times in one process and has to see edits to
        # .ragdollignore and files that were committed since the last run.
        clear_caches()
        _real_case_dir.cache_clear()

        # Normalize on-disk casing once for the run - `_walk_files` does this
        # per-file too, but doing it here covers the single-file branch.
        path = _canonical_path(path)

        with _index_lock(), self._sigint_handler():
            logger.debug(
                f"Index lock acquired, batch_size={BATCH_SIZE}"
            )

            try:
                if path.is_file():
                    return self._index_file(path, force)

                # Collect indexable files first (with directory pruning)
                unlisted: list[str] = []
                files = list(self._walk_files(path, unlisted))
                total = len(files)

                # Also the reason not to prune anything here: an unmounted volume
                # looks just like an empty directory.
                if not files:
                    return 0

                self._progress = (path.name, 0, total)
                self._heartbeat()

                # What the DB holds for this directory, so unchanged chunks can be
                # skipped. Vectors are looked up later, only for changed content.
                known = self._store.chunk_map(str(path), include_unembedded=True)

                indexed, blank = self._index_dir(files, total, known, progress, force)
                if not self._cancelled and not _is_rebasing(path):
                    self._last_pruned = self._prune(files, blank, known, unlisted)
                return indexed
            finally:
                self._progress = None
                _clear_status()
                # Release ONNX model memory immediately. Without this,
                # the model weights (~500 MB) and inference buffers stay
                # resident until process exit, which is the main cause of
                # runaway memory after `ragdoll index` completes.
                self._embedder.unload()

    def _index_dir(self, files, total, known, progress, force) -> tuple[int, list[str]]:
        """Index a directory's files with a read/embed/write pipeline.

        A background thread reads + chunks + plans files (disk I/O + CPU, no DB,
        no embedding). This thread embeds (onnxruntime releases the GIL during
        inference, so planning genuinely overlaps it) and does all DB writes -
        keeping SQLite single-threaded. Chunks are batched across files so the
        model always gets full batches instead of one underfull batch per file.

        Returns the number of rows written, and the files that have rows in the
        DB but produced no chunks this time.
        """
        SENTINEL = object()
        plan_q: queue.Queue = queue.Queue(maxsize=PLAN_QUEUE_MAX)
        stop = threading.Event()

        def produce():
            try:
                for f in files:
                    if self._cancelled or stop.is_set():
                        break
                    plan_q.put((f, self._plan_file(f, known.get(str(f), {}), force)))
            except Exception as exc:  # surface to the consumer, don't die silently
                plan_q.put(exc)
            finally:
                plan_q.put(SENTINEL)

        producer = threading.Thread(
            target=produce, name="ragdoll-planner", daemon=True
        )
        producer.start()

        window: list[FilePlan] = []  # planned files waiting to be written
        window_chunks = 0
        run_vectors: dict[str, bytes] = {}
        blank: list[str] = []
        indexed = 0
        files_done = 0
        all_planned = False
        status_repo = self._progress[0] if self._progress else ""

        try:
            while True:
                item = plan_q.get()
                if item is SENTINEL:
                    all_planned = True
                    break
                if isinstance(item, Exception):
                    raise item

                f, plan = item
                files_done += 1
                if plan is None:
                    if str(f) in known:
                        blank.append(str(f))
                else:
                    self._last_unchanged += plan.unchanged
                    if plan.to_write or plan.moved or plan.removed:
                        window.append(plan)
                        window_chunks += len(plan.to_write)
                    if window_chunks >= EMBED_WINDOW:
                        indexed += self._write_plans(window, run_vectors, force)
                        window.clear()
                        window_chunks = 0

                if progress:
                    progress(files_done, total)

                self._progress = (status_repo, files_done, total)
                self._heartbeat()

                if self._cancelled:
                    logger.warning(
                        f"Cancelled - stopped after {files_done}/{total} files."
                    )
                    break

            # Commit whatever's been planned so far
            indexed += self._write_plans(window, run_vectors, force)
        finally:
            stop.set()
            if not all_planned:
                # We stopped early; a producer parked on a full queue would
                # deadlock the join. Drain until its sentinel to free it. If that
                # has been read already, this would only wait for the timeout.
                while True:
                    try:
                        leftover = plan_q.get(timeout=10)
                    except queue.Empty:
                        break
                    if leftover is SENTINEL:
                        break
            producer.join(timeout=5)

        return indexed, blank

    def _write_plans(
        self, plans: list[FilePlan], run_vectors: dict[str, bytes], force: bool
    ) -> int:
        """Bring the DB in line with some planned files. Returns rows written.

        Only content without a vector goes to the model. The rest reuses one from
        earlier in this run (`run_vectors`, hash -> packed vector) or, unless
        forced, from any chunk in the DB. That way identical chunks (boilerplate
        repeated across files - license headers, shared helm templates, vendored
        snippets) are embedded ONCE instead of once per file. Measured ~18-25% of
        chunks in config-heavy repos are cross-file duplicates.
        """
        pending = [(plan, idx, rc, h) for plan in plans for (idx, rc, h) in plan.to_write]
        need = {h: rc.content for (_, _, rc, h) in pending if h not in run_vectors}
        stored = self._store.vectors_for_hashes(need) if need and not force else {}
        embedded = self._embed({h: text for h, text in need.items() if h not in stored})
        run_vectors.update(embedded)

        rows = []
        for (plan, idx, rc, h) in pending:
            vector = run_vectors.get(h) or stored.get(h)
            if vector is not None:  # None after a cancel, the next run embeds it
                rows.append(self._row(plan.path, plan.repo, idx, rc, h, vector))
        for start in range(0, len(rows), ROW_FLUSH):
            self._store.upsert(rows[start : start + ROW_FLUSH])

        moved = [m for plan in plans for m in plan.moved]
        if moved:
            self._store.update_lines(moved)

        # Last, because their content may just have moved to another index. If we
        # were cancelled that row may be missing, so leave these to the next run.
        if not self._cancelled:
            for plan in plans:
                self._store.delete_chunks_by_index(str(plan.path), plan.removed)

        self._last_embedded += len(embedded)
        self._last_reused += len(rows) - len(embedded)
        return len(rows)

    def _embed(self, texts: dict[str, str]) -> dict[str, bytes]:
        """Embed {hash: text}. Returns {hash: packed vector}, incomplete if cancelled."""
        vectors: dict[str, bytes] = {}
        throttle = _embed_throttle()
        hashes = sorted(texts, key=lambda h: len(texts[h]))
        for start in range(0, len(hashes), EMBED_BATCH):
            if self._cancelled:
                # Don't start another (multi-second) embed batch after Ctrl+C.
                # Partially-indexed files are fine - each chunk row is independent.
                break
            batch = hashes[start : start + EMBED_BATCH]
            for h, vec in zip(batch, self._embedder.embed([texts[h] for h in batch])):
                vectors[h] = pack_vector(vec)
            self._heartbeat()
            if throttle:
                time.sleep(throttle)
        return vectors

    def _prune(
        self, files: list[Path], blank: list[str], known: dict[str, dict], unlisted: list[str]
    ) -> int:
        """Remove the rows of files that are gone, excluded or now blank.

        `known` limits this to rows under the directory that was indexed, and
        `unlisted` holds the directories in it that could not be read. Returns
        the number of chunks removed.
        """
        walked = {str(f) for f in files}
        unlisted_prefixes = tuple(os.path.join(d, "") for d in unlisted)
        dead = [p for p in blank if _is_blank(Path(p))]
        dead += [
            p for p in known
            if p not in walked and not p.startswith(unlisted_prefixes) and _is_gone(Path(p))
        ]
        return self._store.delete_sources(dead)

    def remove_path(self, path: Path) -> None:
        """Remove all chunks for a deleted file."""
        self._store.delete_by_source(str(path))
        logger.debug(f"Removed {path} from index")

    def _walk_files(self, root: Path, unlisted: list[str]):
        """Walk directory tree, pruning skip dirs early and skipping symlinks.

        Directories that can't be listed are added to `unlisted`.
        """
        def on_error(exc: OSError) -> None:
            unlisted.append(exc.filename or str(root))

        for dirpath, dirnames, filenames in os.walk(root, onerror=on_error, followlinks=False):
            if self._cancelled:
                return
            # Prune directories in-place so os.walk doesn't descend into them
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS
                and not d.startswith(".")
                and not Path(dirpath, d).is_symlink()
            ]
            for fname in filenames:
                fpath = Path(dirpath) / fname
                # Skip symlinks at file level too
                if fpath.is_symlink():
                    continue
                # Canonicalize casing so reindexing with /RAGdoll vs /ragdoll
                # (case-insensitive FS) hits the same DB rows instead of
                # creating a duplicate set.
                yield _canonical_path(fpath)

    def _plan_file(
        self,
        path: Path,
        existing: dict[int, tuple[str, int, int]],
        force: bool = False,
    ) -> FilePlan | None:
        """Chunk a file and compare it with its stored chunks - no DB access, no
        embedding. Safe to run on a background thread. None if it has no chunks.

        `existing` is the file's entry in `VectorStore.chunk_map()`. If the chunk
        at position `idx` still has the same content hash, its row is already
        correct apart from the line numbers, which shift when lines are added or
        removed further up. Anything else is written, and `_write_plans` finds
        out whether its content needs embedding: after inserting a function at
        the top of a file, every chunk below has a new index but a known vector.
        """
        raw_chunks = chunk_file(path)
        if not raw_chunks:
            return None

        plan = FilePlan(path=path, repo=_find_repo_root(path.parent), raw_count=len(raw_chunks))
        for idx, rc in enumerate(raw_chunks):
            new_hash = VectorStore.content_hash(rc.content)
            old_hash, start, end = existing.get(idx, ("", 0, 0))
            if force or old_hash != new_hash:
                plan.to_write.append((idx, rc, new_hash))
                continue
            plan.unchanged += 1
            if (start, end) != (rc.start_line, rc.end_line):
                plan.moved.append((str(path), idx, rc.start_line, rc.end_line))
        plan.removed = [idx for idx in existing if idx >= len(raw_chunks)]
        return plan

    @staticmethod
    def _row(path: Path, repo: str, idx: int, rc, content_hash: str, vector) -> dict:
        """Build a chunk row dict for the store."""
        return {
            "id": VectorStore.chunk_id(str(path), idx),
            "content": rc.content,
            "content_hash": content_hash,
            "source_path": str(path),
            "repo": repo,
            "language": rc.language,
            "chunk_index": idx,
            "start_line": rc.start_line,
            "end_line": rc.end_line,
            "vector": vector,
        }

    def _index_file(self, path: Path, force: bool = False) -> int:
        """Index a single file, reusing unchanged chunks.

        Used for the single-file path; directory indexing uses the pipelined
        path in `_index_dir`. Shares planning and writing with it.
        """
        known = self._store.chunk_map(str(path), include_unembedded=True).get(str(path), {})
        plan = self._plan_file(path, known, force)
        if plan is None:
            if known and _is_blank(path):
                self._last_pruned = self._store.delete_by_source(str(path))
            return 0
        self._last_unchanged += plan.unchanged
        return self._write_plans([plan], {}, force)
