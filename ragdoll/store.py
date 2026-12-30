"""
Vector store - SQLite + sqlite-vec + FTS5 for local, file-based persistence.

Single file at ~/.ragdoll/ragdoll.db. Inspect any time with:
  sqlite3 ~/.ragdoll/ragdoll.db

Schema:
  chunks      - metadata (source_path, repo, language, lines, content, hash, indexed_at,
                fts_rowid = rowid of the chunk's row in fts_chunks)
  vec_chunks  - sqlite-vec virtual table, float32 embeddings
  fts_chunks  - FTS5 virtual table, BM25 full-text index over content

Search modes:
  vector  - pure KNN cosine similarity (good for semantic / natural language)
  bm25    - pure FTS5 BM25 (good for exact identifiers, error messages)
  hybrid  - Reciprocal Rank Fusion of both (best overall, default)
"""

from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional

import sqlite3
import sqlite_vec
from pydantic import BaseModel

from .search import (
    RRF_K,
    SearchMode,
    build_fts_query as _build_fts_query,
    pack_vector as _pack_vector,
    reciprocal_rank_fusion,
)

if TYPE_CHECKING:
    from .embedder import Embedder

logger = logging.getLogger(__name__)

EMBED_DIM = 768  # nomic-embed-text-v1.5 / bge-base-en-v1.5 (fallback)

# Bump when the FTS schema changes so existing DBs get rebuilt automatically
FTS_SCHEMA_VERSION = "2"  # v2: porter stemmer for better prose recall
FTS_TOKENIZE = "porter unicode61 remove_diacritics 1"

# Distance metric for the sqlite-vec table. cosine is magnitude-invariant, so
# ranking stays correct even for vectors that aren't perfectly unit-length.
# sqlite-vec defaults to L2, which only ranks correctly on normalized vectors -
# a silent footgun that produced garbage results on unnormalized embeddings.
VEC_DISTANCE_METRIC = "cosine"
# Bump when the vec0 table definition changes (e.g. distance metric). Vectors
# live only in vec_chunks and can't be backfilled from the chunks table, so a
# bump forces a rebuild and requires `ragdoll reindex` to re-embed.
VEC_SCHEMA_VERSION = "2"  # v2: cosine distance metric + unit-normalized vectors

MEMORY_REPO   = "ragdoll://memory"
MEMORY_PREFIX = "ragdoll://memory/"

# How long to wait for the write lock when the schema has to change. Upgrading a
# large DB takes several seconds, and a second process may be waiting on it.
_UPGRADE_WAIT_MS = 60_000

# Values per IN (...) list. SQLite allows 32,766 variables in one statement by
# default, which the chunks of a single large repo can exceed.
_SQL_BATCH = 500

# Matches a path and everything beneath it, with the values of _path_bounds().
_UNDER_PATH = "(source_path = ? OR (source_path >= ? AND source_path < ?))"


def _path_bounds(path: str) -> tuple[str, str, str]:
    """Values for _UNDER_PATH: the path itself, then the range beneath it.

    A range can use the source_path index, and unlike LIKE it is case-sensitive
    and gives no special meaning to % or _.
    """
    base = str(path).rstrip(os.sep)
    return base, base + os.sep, base + chr(ord(os.sep) + 1)


def _batches(items: list):
    for i in range(0, len(items), _SQL_BATCH):
        yield items[i : i + _SQL_BATCH]


def _marks(items: list) -> str:
    return ",".join("?" * len(items))


class SearchResult(BaseModel):
    content: str
    source_path: str
    repo: str
    language: str
    start_line: int
    end_line: int
    score: float


class RepoSummary(BaseModel):
    repo: str
    chunks: int
    languages: list[str]
    last_indexed: Optional[str]   # ISO timestamp or None for legacy rows


class VectorStore:
    def __init__(self, db_path: Path, dim: int = EMBED_DIM):
        """Open (creating if needed) the vector store at `db_path`.

        `dim` is the embedding dimension the vec0 table is built with. It
        defaults to 768 (nomic / bge-base) so existing callers are unaffected;
        the CLI passes 384 for `--fast` (bge-small) into its separate
        ragdoll-fast.db so the two dimensions never share a table.
        """
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._dim = dim
        self._init_db()
        self._migrate_db()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self, write: bool = False, wait_ms: int = 60_000):
        """Open a connection. Commits on success, rolls back on error.

        `write=True` takes the write lock right away. It is for changes that
        depend on rows read first, which nobody else may alter in between.
        `wait_ms` is how long to wait for another process to release a lock.
        """
        con = sqlite3.connect(self.db_path)
        con.enable_load_extension(True)
        sqlite_vec.load(con)
        con.enable_load_extension(False)
        con.row_factory = sqlite3.Row
        # Keep FTS and vec tables in sync with main table on cascade
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute(f"PRAGMA busy_timeout={wait_ms}")
        # vec0 packs 1024 vectors into one 3 MB value. The default cache of 2 MB
        # cannot hold that, so every vector read or written by id would load it anew.
        con.execute("PRAGMA cache_size=-8192")
        try:
            if write:
                con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with self._conn(wait_ms=_UPGRADE_WAIT_MS) as con:
            con.executescript(f"""
                CREATE TABLE IF NOT EXISTS chunks (
                    id           TEXT PRIMARY KEY,
                    content      TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    source_path  TEXT NOT NULL,
                    repo         TEXT NOT NULL,
                    language     TEXT NOT NULL,
                    chunk_index  INTEGER NOT NULL,
                    start_line   INTEGER NOT NULL,
                    end_line     INTEGER NOT NULL,
                    indexed_at   TEXT,
                    fts_rowid    INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_path);
                CREATE INDEX IF NOT EXISTS idx_chunks_repo   ON chunks(repo);
                CREATE INDEX IF NOT EXISTS idx_chunks_hash   ON chunks(content_hash);

                CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                    id     TEXT PRIMARY KEY,
                    vector float[{self._dim}] distance_metric={VEC_DISTANCE_METRIC}
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(
                    id      UNINDEXED,
                    content,
                    tokenize = '{FTS_TOKENIZE}'
                );

                CREATE TABLE IF NOT EXISTS ragdoll_meta (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            """)

    def _schema_state(self, con: sqlite3.Connection) -> tuple[set[str], str | None, str | None]:
        """Return (columns of chunks, FTS schema version, vec schema version)."""
        columns = {r[1] for r in con.execute("PRAGMA table_info(chunks)").fetchall()}
        meta = dict(con.execute("SELECT key, value FROM ragdoll_meta").fetchall())
        return columns, meta.get("fts_schema_version"), meta.get("vec_schema_version")

    def _migrate_db(self) -> None:
        """Apply incremental schema migrations for users upgrading from older builds.

        This runs on every open, so a DB that is up to date must not cost a
        query over chunks, vectors or FTS rows. The state is read again once we
        hold the write lock: another process may have upgraded the DB while we
        waited for it.
        """
        with self._conn(wait_ms=_UPGRADE_WAIT_MS) as con:
            columns, fts_version, vec_version = self._schema_state(con)
            if (
                {"indexed_at", "fts_rowid"} <= columns
                and fts_version == FTS_SCHEMA_VERSION
                and vec_version == VEC_SCHEMA_VERSION
            ):
                return
            con.execute("BEGIN IMMEDIATE")
            columns, fts_version, vec_version = self._schema_state(con)

            # 1. Add indexed_at if missing (pre-timestamp builds)
            if "indexed_at" not in columns:
                con.execute("ALTER TABLE chunks ADD COLUMN indexed_at TEXT")
                logger.info("Migrated: added indexed_at column")

            # 2. If FTS schema version changed, drop + recreate FTS table.
            # Step 4 refills it from chunks. Vectors are untouched.
            if fts_version != FTS_SCHEMA_VERSION:
                logger.info(
                    f"Rebuilding FTS index (schema {fts_version} -> {FTS_SCHEMA_VERSION})"
                )
                con.execute("DROP TABLE IF EXISTS fts_chunks")
                con.execute(f"""
                    CREATE VIRTUAL TABLE fts_chunks USING fts5(
                        id      UNINDEXED,
                        content,
                        tokenize = '{FTS_TOKENIZE}'
                    )
                """)
                con.execute(
                    "INSERT OR REPLACE INTO ragdoll_meta(key, value) VALUES (?, ?)",
                    ("fts_schema_version", FTS_SCHEMA_VERSION),
                )

            # 3. If the vec schema changed (e.g. distance metric), recreate the
            # vec table. Vectors live only here and can't be backfilled from the
            # chunks table, so this empties them - the user must run
            # `ragdoll reindex` to re-embed. Recreate eagerly so any new writes
            # land in a correctly-configured (cosine) table.
            if vec_version != VEC_SCHEMA_VERSION:
                vec_count = con.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]
                con.execute("DROP TABLE IF EXISTS vec_chunks")
                con.execute(f"""
                    CREATE VIRTUAL TABLE vec_chunks USING vec0(
                        id     TEXT PRIMARY KEY,
                        vector float[{self._dim}] distance_metric={VEC_DISTANCE_METRIC}
                    )
                """)
                con.execute(
                    "INSERT OR REPLACE INTO ragdoll_meta(key, value) VALUES (?, ?)",
                    ("vec_schema_version", VEC_SCHEMA_VERSION),
                )
                if vec_count > 0:
                    logger.warning(
                        f"Vector index rebuilt for schema v{vec_version} -> "
                        f"v{VEC_SCHEMA_VERSION} ({vec_count} vectors dropped). "
                        f"Run `ragdoll reindex` to re-embed your repos."
                    )

            # 4. Store each chunk's FTS rowid (older builds had to scan for it),
            # and add the FTS rows that are missing.
            if "fts_rowid" not in columns:
                con.execute("ALTER TABLE chunks ADD COLUMN fts_rowid INTEGER")
            if "fts_rowid" not in columns or fts_version != FTS_SCHEMA_VERSION:
                self._link_fts_rows(con)

    def _link_fts_rows(self, con: sqlite3.Connection) -> None:
        """Give every chunk exactly one FTS row and store its rowid in fts_rowid.

        Also removes FTS rows and vectors whose chunk no longer exists. Chunks
        without a vector stay: the next index run embeds them.
        """
        if con.execute("SELECT 1 FROM chunks LIMIT 1").fetchone():
            # A warning, because info is hidden by default and silence looks like a hang
            logger.warning("Upgrading the ragdoll index. This happens once and can take a few seconds.")
        con.execute("PRAGMA cache_size=-65536")  # 40% faster than with 8 MB on a 437 MB DB
        chunk_ids = {r[0] for r in con.execute("SELECT id FROM chunks")}
        linked: dict[str, int] = {}
        orphans: list[int] = []
        duplicates: list[int] = []
        for rowid, chunk_id in con.execute("SELECT rowid, id FROM fts_chunks ORDER BY rowid"):
            if chunk_id not in chunk_ids:
                orphans.append(rowid)
                continue
            if chunk_id in linked:
                duplicates.append(linked[chunk_id])  # keep the newest
            linked[chunk_id] = rowid
        con.executemany(
            "DELETE FROM fts_chunks WHERE rowid = ?", [(r,) for r in sorted(orphans + duplicates)]
        )

        missing = len(chunk_ids) - len(linked)
        if missing:
            for chunk_id, content in con.execute("SELECT id, content FROM chunks"):
                if chunk_id not in linked:
                    linked[chunk_id] = self._insert_fts_row(con, chunk_id, content)
        con.executemany(
            "UPDATE chunks SET fts_rowid = ? WHERE id = ?", [(r, i) for i, r in linked.items()]
        )
        vectors = con.execute(
            "DELETE FROM vec_chunks WHERE id NOT IN (SELECT id FROM chunks)"
        ).rowcount

        if chunk_ids or orphans or vectors:
            logger.info(
                f"Migrated: linked {len(linked)} chunks to their FTS rows ({missing} added). "
                f"Removed {len(orphans)} orphaned and {len(duplicates)} duplicate FTS rows, "
                f"{vectors} orphaned vectors."
            )

    # ------------------------------------------------------------------
    # Model version tracking
    # ------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        """Read a value from the ragdoll_meta key-value table."""
        with self._conn() as con:
            row = con.execute(
                "SELECT value FROM ragdoll_meta WHERE key = ?", (key,)
            ).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        """Write a value to the ragdoll_meta key-value table."""
        with self._conn() as con:
            con.execute(
                "INSERT OR REPLACE INTO ragdoll_meta(key, value) VALUES (?, ?)",
                (key, value),
            )

    def check_embed_model(self, model_name: str, dim: int) -> None:
        """Record or validate the embedding model used for this DB.

        On first use, stores the model name and dimension.
        On subsequent calls, warns (via logger) if there's a mismatch -
        this means the user switched models and vectors are inconsistent.
        """
        stored_model = self.get_meta("embed_model")
        stored_dim = self.get_meta("embed_dim")

        if not stored_model:
            # First use, or cleared by `reindex` (which blanks these to "").
            # Treat empty/None alike, otherwise the blanked value never gets
            # re-recorded and check_embed_model warns "mismatch" on every run.
            self.set_meta("embed_model", model_name)
            self.set_meta("embed_dim", str(dim))
            return

        if stored_model != model_name:
            logger.warning(
                f"Embedding model mismatch! DB was built with '{stored_model}' "
                f"but current model is '{model_name}'. "
                f"Run 'ragdoll reindex' to rebuild with the new model."
            )
        if stored_dim and int(stored_dim) != dim:
            logger.warning(
                f"Embedding dimension mismatch! DB has {stored_dim}-dim vectors "
                f"but current model produces {dim}-dim. "
                f"Run 'ragdoll reindex' to rebuild."
            )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert(self, chunks: list[dict]) -> None:
        """Insert chunks, overwriting any that are already stored under the same id.

        "vector" is either a list of floats or the packed bytes of one.
        """
        if not chunks:
            return
        now = datetime.now(timezone.utc).isoformat()
        # The last one wins if an id repeats. Both would get an FTS row otherwise.
        rows = {c["id"]: c for c in chunks}
        with self._conn(write=True) as con:
            stored: dict[str, sqlite3.Row] = {}
            for ids in _batches(list(rows)):
                for r in con.execute(
                    "SELECT id, content_hash, fts_rowid FROM chunks "
                    f"WHERE id IN ({_marks(ids)})", ids
                ):
                    stored[r["id"]] = r

            fts_rowids: dict[str, int] = {}
            stale: dict[str, int | None] = {}  # FTS rows to replace, see _delete_fts_rows
            for chunk_id, c in rows.items():
                had_vector = self._put_vector(con, chunk_id, c["vector"])
                old = stored.get(chunk_id)
                if old is None:
                    if had_vector:
                        # Someone deleted only the chunk row, with plain SQL.
                        # Its FTS row is most likely still there as well.
                        stale[chunk_id] = None
                elif old["content_hash"] == c["content_hash"] and old["fts_rowid"] is not None:
                    fts_rowids[chunk_id] = old["fts_rowid"]
                else:
                    stale[chunk_id] = old["fts_rowid"]

            # FTS5 flushes its write buffer whenever a rowid is lower than the
            # one before, so all deletes come first and inserts (which always
            # get a new highest rowid) after them.
            self._delete_fts_rows(con, stale)
            for chunk_id, c in rows.items():
                if chunk_id not in fts_rowids:
                    fts_rowids[chunk_id] = self._insert_fts_row(con, chunk_id, c["content"])

            con.executemany("""
                INSERT INTO chunks
                    (id, content, content_hash, source_path, repo, language,
                     chunk_index, start_line, end_line, indexed_at, fts_rowid)
                VALUES
                    (:id, :content, :content_hash, :source_path, :repo, :language,
                     :chunk_index, :start_line, :end_line, :indexed_at, :fts_rowid)
                ON CONFLICT(id) DO UPDATE SET
                    content      = excluded.content,
                    content_hash = excluded.content_hash,
                    source_path  = excluded.source_path,
                    repo         = excluded.repo,
                    language     = excluded.language,
                    chunk_index  = excluded.chunk_index,
                    start_line   = excluded.start_line,
                    end_line     = excluded.end_line,
                    indexed_at   = excluded.indexed_at,
                    fts_rowid    = excluded.fts_rowid
            """, [
                {**c, "indexed_at": now, "fts_rowid": fts_rowids[chunk_id]}
                for chunk_id, c in rows.items()
            ])

    def update_lines(self, rows: list[tuple[str, int, int, int]]) -> None:
        """Set new line numbers for chunks whose text only moved within its file.

        Each row is (source_path, chunk_index, start_line, end_line).
        """
        with self._conn() as con:
            con.executemany(
                "UPDATE chunks SET start_line = ?, end_line = ? "
                "WHERE source_path = ? AND chunk_index = ?",
                [(start, end, path, index) for path, index, start, end in rows],
            )

    def replace_vectors(self, vectors: dict[str, bytes | list[float]]) -> None:
        """Overwrite the vectors of existing chunks, given as {chunk id: vector}.

        A chunk that has no vector yet gets one. Text and timestamps stay as they
        are. Ids without a chunk are ignored.
        """
        with self._conn(write=True) as con:
            for ids in _batches(list(vectors)):
                known = con.execute(
                    f"SELECT id FROM chunks WHERE id IN ({_marks(ids)})", ids
                ).fetchall()
                for r in known:
                    self._put_vector(con, r["id"], vectors[r["id"]])

    def delete_by_source(self, source_path: str) -> int:
        """Remove all chunks of one file. Returns count removed."""
        return self.delete_sources([source_path])

    def delete_sources(self, source_paths: Iterable[str]) -> int:
        """Remove all chunks of many files in one transaction. Returns count removed."""
        paths = list({str(p) for p in source_paths})
        if not paths:
            return 0
        with self._conn(write=True) as con:
            ids: list[str] = []
            for batch in _batches(paths):
                ids += [
                    r[0] for r in con.execute(
                        f"SELECT id FROM chunks WHERE source_path IN ({_marks(batch)})", batch
                    )
                ]
            return self._delete_ids(con, ids)

    def delete_all_except(self, ids: set[str]) -> int:
        """Remove every chunk but these and memory notes. Returns count removed."""
        with self._conn(write=True) as con:
            stored = [r[0] for r in con.execute("SELECT id FROM chunks WHERE repo != ?", (MEMORY_REPO,))]
            return self._delete_ids(con, [i for i in stored if i not in ids])

    def delete_by_prefix(self, path_prefix: str) -> int:
        """Remove all chunks of exactly this path or anything beneath it. Returns count removed."""
        with self._conn(write=True) as con:
            ids = [
                r[0] for r in con.execute(
                    f"SELECT id FROM chunks WHERE {_UNDER_PATH}", _path_bounds(path_prefix)
                )
            ]
            return self._delete_ids(con, ids)

    def _delete_ids(self, con: sqlite3.Connection, ids: list[str]) -> int:
        """Remove chunks with their vectors and FTS rows. Returns count removed."""
        fts_rowids: dict[str, int | None] = {}
        for batch in _batches(ids):
            fts_rowids.update(con.execute(
                f"SELECT id, fts_rowid FROM chunks WHERE id IN ({_marks(batch)})", batch
            ).fetchall())
        self._delete_fts_rows(con, fts_rowids)
        for batch in _batches(ids):
            con.execute(f"DELETE FROM chunks WHERE id IN ({_marks(batch)})", batch)
        # One by one: vec0 answers "id IN (...)" by scanning the whole table.
        con.executemany("DELETE FROM vec_chunks WHERE id = ?", [(i,) for i in ids])
        return len(fts_rowids)

    def _put_vector(
        self, con: sqlite3.Connection, chunk_id: str, vector: bytes | list[float]
    ) -> bool:
        """Store a chunk's vector. Returns True if it replaced an existing one."""
        blob = vector if isinstance(vector, bytes) else _pack_vector(vector)
        # vec0 has no upsert. Updating in place matters because it stores vectors
        # in blocks of 1024 and only refills the newest one: delete + insert would
        # leave a hole in an old block every time.
        updated = con.execute(
            "UPDATE vec_chunks SET vector = ? WHERE id = ?", (blob, chunk_id)
        ).rowcount
        if not updated:
            con.execute("INSERT INTO vec_chunks(id, vector) VALUES (?, ?)", (chunk_id, blob))
        return bool(updated)

    def _insert_fts_row(self, con: sqlite3.Connection, chunk_id: str, content: str) -> int:
        """Add a chunk to the FTS index. Returns the rowid to store as its fts_rowid."""
        return con.execute(
            "INSERT INTO fts_chunks(id, content) VALUES (?, ?)", (chunk_id, content)
        ).lastrowid

    def _delete_fts_rows(self, con: sqlite3.Connection, fts_rowids: dict[str, int | None]) -> None:
        """Delete the FTS rows of the given chunks, given as {chunk id: fts_rowid}.

        Chunks written by an older ragdoll have no fts_rowid (None). Theirs is
        looked up by id, which FTS5 can only do by scanning the table.
        """
        rowids = [r for r in fts_rowids.values() if r is not None]
        for ids in _batches([i for i, r in fts_rowids.items() if r is None]):
            rowids += [
                r[0] for r in con.execute(
                    f"SELECT rowid FROM fts_chunks WHERE id IN ({_marks(ids)})", ids
                )
            ]
        con.executemany(
            "DELETE FROM fts_chunks WHERE rowid = ?", [(r,) for r in sorted(rowids)]
        )

    # ------------------------------------------------------------------
    # Memory (explicit notes stored alongside code)
    # ------------------------------------------------------------------

    def add_memory(
        self,
        text: str,
        tags: list[str] | None = None,
        embedder: "Embedder | None" = None,
    ) -> str:
        """Store a free-text note. Returns the memory ID.

        Args:
            embedder: An Embedder instance. Pass one in - creating a new one per
                      call works but wastes time on the lazy model load check.
        """
        if embedder is None:
            from .embedder import Embedder
            embedder = Embedder()

        memory_id = hashlib.sha256(
            f"{text}{datetime.now(timezone.utc).isoformat()}".encode()
        ).hexdigest()[:16]
        source_path = f"{MEMORY_PREFIX}{memory_id}"
        tag_line = f"[tags: {', '.join(tags)}]\n" if tags else ""
        full_content = f"{tag_line}{text}"

        vector = embedder.embed([full_content])[0]

        self.upsert([{
            "id": self.chunk_id(source_path, 0),
            "content": full_content,
            "content_hash": self.content_hash(full_content),
            "source_path": source_path,
            "repo": MEMORY_REPO,
            "language": "note",
            "chunk_index": 0,
            "start_line": 1,
            "end_line": 1,
            "vector": vector,
        }])
        return memory_id

    def list_memories(self) -> list[dict]:
        with self._conn() as con:
            rows = con.execute("""
                SELECT source_path, content, indexed_at
                FROM   chunks
                WHERE  repo = ?
                ORDER  BY indexed_at DESC
            """, (MEMORY_REPO,)).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, memory_id: str) -> bool:
        return self.delete_by_source(f"{MEMORY_PREFIX}{memory_id}") > 0

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: list[float],
        query_text: str = "",
        top_k: int = 10,
        repo: Optional[str] = None,
        mode: SearchMode = "hybrid",
        include_memories: bool = True,
    ) -> list[SearchResult]:
        if mode == "vector":
            return self._vector_search(query_vector, top_k, repo, include_memories)
        if mode == "bm25":
            return self._bm25_search(query_text, top_k, repo, include_memories)
        return self._hybrid_search(query_vector, query_text, top_k, repo, include_memories)

    def _vector_search(
        self, query_vector: list[float], top_k: int, repo: Optional[str], include_memories: bool
    ) -> list[SearchResult]:
        fetch_k = top_k * 5 if (repo or not include_memories) else top_k
        with self._conn() as con:
            rows = con.execute("""
                SELECT c.content, c.source_path, c.repo, c.language,
                       c.start_line, c.end_line, v.distance AS score
                FROM (
                    SELECT id, distance
                    FROM   vec_chunks
                    WHERE  vector MATCH ?
                    AND    k = ?
                ) v
                JOIN chunks c ON c.id = v.id
                ORDER BY v.distance
            """, (_pack_vector(query_vector), fetch_k)).fetchall()
        return self._filter_and_limit(rows, top_k, repo, include_memories, score_key="score")

    def _bm25_search(
        self, query_text: str, top_k: int, repo: Optional[str], include_memories: bool
    ) -> list[SearchResult]:
        fts_query = _build_fts_query(query_text)
        if not fts_query:
            return []
        fetch_k = top_k * 5 if (repo or not include_memories) else top_k
        with self._conn() as con:
            rows = con.execute("""
                SELECT c.content, c.source_path, c.repo, c.language,
                       c.start_line, c.end_line,
                       -fts.rank AS score
                FROM fts_chunks fts
                JOIN chunks c ON c.id = fts.id
                WHERE fts_chunks MATCH ?
                ORDER BY fts.rank
                LIMIT ?
            """, (fts_query, fetch_k)).fetchall()
        return self._filter_and_limit(rows, top_k, repo, include_memories, score_key="score")

    def _hybrid_search(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int,
        repo: Optional[str],
        include_memories: bool,
    ) -> list[SearchResult]:
        """Reciprocal Rank Fusion of vector + BM25 results."""
        fetch_k = top_k * 5

        with self._conn() as con:
            # Vector results
            vec_rows = con.execute("""
                SELECT id, distance
                FROM   vec_chunks
                WHERE  vector MATCH ?
                AND    k = ?
                ORDER  BY distance
            """, (_pack_vector(query_vector), fetch_k)).fetchall()

            # BM25 results
            fts_query = _build_fts_query(query_text)
            bm25_rows = []
            if fts_query:
                try:
                    bm25_rows = con.execute("""
                        SELECT id, rank
                        FROM   fts_chunks
                        WHERE  fts_chunks MATCH ?
                        ORDER  BY rank
                        LIMIT  ?
                    """, (fts_query, fetch_k)).fetchall()
                except sqlite3.OperationalError:
                    # Malformed FTS query - degrade gracefully to vector-only
                    logger.debug(f"FTS query failed for '{fts_query}', using vector only")

            # RRF fusion
            rrf_scores = reciprocal_rank_fusion(
                [[r[0] for r in vec_rows], [r[0] for r in bm25_rows]],
                k=RRF_K,
            )

            # Fetch metadata for merged candidate ids
            if not rrf_scores:
                return []
            candidate_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:fetch_k]
            placeholders = ",".join("?" * len(candidate_ids))
            meta = {
                r["id"]: r for r in con.execute(
                    f"SELECT * FROM chunks WHERE id IN ({placeholders})", candidate_ids
                ).fetchall()
            }

        results: list[SearchResult] = []
        for chunk_id in candidate_ids:
            if chunk_id not in meta:
                continue
            r = meta[chunk_id]
            if repo and r["repo"] != repo:
                continue
            if not include_memories and r["repo"] == MEMORY_REPO:
                continue
            results.append(SearchResult(
                content=r["content"],
                source_path=r["source_path"],
                repo=r["repo"],
                language=r["language"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                score=rrf_scores[chunk_id],
            ))
            if len(results) >= top_k:
                break
        return results

    def _filter_and_limit(
        self, rows, top_k: int, repo: Optional[str], include_memories: bool, score_key: str
    ) -> list[SearchResult]:
        results: list[SearchResult] = []
        for r in rows:
            if repo and r["repo"] != repo:
                continue
            if not include_memories and r["repo"] == MEMORY_REPO:
                continue
            results.append(SearchResult(
                content=r["content"],
                source_path=r["source_path"],
                repo=r["repo"],
                language=r["language"],
                start_line=r["start_line"],
                end_line=r["end_line"],
                score=float(r[score_key]),
            ))
            if len(results) >= top_k:
                break
        return results

    def explain(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int = 10,
        repo: Optional[str] = None,
    ) -> list[dict]:
        """Hybrid search with per-result scoring breakdown for debugging.

        Returns list of dicts with: source_path, start_line, end_line, language,
        content, vector_rank, bm25_rank, rrf_score.
        """
        fetch_k = top_k * 5
        with self._conn() as con:
            vec_rows = con.execute(
                """
                SELECT id, distance FROM vec_chunks
                WHERE vector MATCH ? AND k = ?
                ORDER BY distance
                """,
                (_pack_vector(query_vector), fetch_k),
            ).fetchall()

            fts_query = _build_fts_query(query_text)
            bm25_rows = []
            if fts_query:
                try:
                    bm25_rows = con.execute(
                        """
                        SELECT id, rank FROM fts_chunks
                        WHERE fts_chunks MATCH ?
                        ORDER BY rank LIMIT ?
                        """,
                        (fts_query, fetch_k),
                    ).fetchall()
                except sqlite3.OperationalError:
                    pass

            vec_rank = {row[0]: i + 1 for i, row in enumerate(vec_rows)}
            bm25_rank = {row[0]: i + 1 for i, row in enumerate(bm25_rows)}

            rrf_scores = reciprocal_rank_fusion(
                [[r[0] for r in vec_rows], [r[0] for r in bm25_rows]],
                k=RRF_K,
            )
            if not rrf_scores:
                return []
            top_ids = sorted(rrf_scores, key=rrf_scores.__getitem__, reverse=True)[:fetch_k]
            placeholders = ",".join("?" * len(top_ids))
            meta = {
                r["id"]: r
                for r in con.execute(
                    f"SELECT * FROM chunks WHERE id IN ({placeholders})", top_ids
                ).fetchall()
            }

        out: list[dict] = []
        for cid in top_ids:
            if cid not in meta:
                continue
            r = meta[cid]
            if repo and r["repo"] != repo:
                continue
            out.append({
                "source_path": r["source_path"],
                "language": r["language"],
                "start_line": r["start_line"],
                "end_line": r["end_line"],
                "content": r["content"],
                "vector_rank": vec_rank.get(cid),
                "bm25_rank": bm25_rank.get(cid),
                "rrf_score": rrf_scores[cid],
            })
            if len(out) >= top_k:
                break
        return out

    @staticmethod
    def deduplicate(results: list[SearchResult]) -> list[SearchResult]:
        """Remove overlapping chunks from the same file, keeping the higher-scored one.

        Two chunks overlap if they share the same source_path and their line
        ranges intersect (a.start <= b.end and b.start <= a.end).
        """
        kept: list[SearchResult] = []
        for r in results:
            is_dup = False
            for existing in kept:
                if (
                    r.source_path == existing.source_path
                    and r.start_line <= existing.end_line
                    and existing.start_line <= r.end_line
                ):
                    is_dup = True
                    break
            if not is_dup:
                kept.append(r)
        return kept

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_repos(self) -> list[RepoSummary]:
        with self._conn() as con:
            rows = con.execute("""
                SELECT
                    repo,
                    COUNT(*)                              AS chunks,
                    GROUP_CONCAT(DISTINCT language)       AS languages,
                    MAX(indexed_at)                       AS last_indexed
                FROM chunks
                WHERE repo != ?
                GROUP BY repo
                ORDER BY last_indexed DESC NULLS LAST
            """, (MEMORY_REPO,)).fetchall()
        return [
            RepoSummary(
                repo=r["repo"],
                chunks=r["chunks"],
                languages=sorted((r["languages"] or "").split(",")),
                last_indexed=r["last_indexed"],
            )
            for r in rows
        ]

    def stats_breakdown(self) -> list[dict]:
        with self._conn() as con:
            return [
                dict(r) for r in con.execute("""
                    SELECT
                        repo,
                        language,
                        COUNT(*) AS chunks,
                        MAX(indexed_at) AS last_indexed
                    FROM chunks
                    WHERE repo != ?
                    GROUP BY repo, language
                    ORDER BY repo, chunks DESC
                """, (MEMORY_REPO,)).fetchall()
            ]

    def known_hashes(self, source_path: str) -> set[str]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT content_hash FROM chunks WHERE source_path = ?", (source_path,)
            ).fetchall()
        return {r[0] for r in rows}

    def hashes_by_index(self, source_path: str) -> dict[int, str]:
        """Return {chunk_index: content_hash} for a given source file.

        Used for per-chunk incremental indexing - skip embedding chunks whose
        content hash is unchanged at the same position.
        """
        with self._conn() as con:
            rows = con.execute(
                "SELECT chunk_index, content_hash FROM chunks WHERE source_path = ?",
                (source_path,),
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def delete_chunks_by_index(
        self, source_path: str, indices: list[int]
    ) -> None:
        """Delete specific chunks of a file by their chunk_index values."""
        if not indices:
            return
        with self._conn(write=True) as con:
            ids = [
                self.chunk_id(source_path, i) for i in indices
            ]
            self._delete_ids(con, ids)

    def all_hashes(self) -> dict[str, set[str]]:
        """Preload all content hashes, keyed by source_path.

        Use this before a bulk indexing run so we don't hit the DB per file.
        """
        result: dict[str, set[str]] = {}
        with self._conn() as con:
            rows = con.execute("SELECT source_path, content_hash FROM chunks").fetchall()
        for r in rows:
            result.setdefault(r[0], set()).add(r[1])
        return result

    def chunk_map(
        self, root: str, include_unembedded: bool = False
    ) -> dict[str, dict[int, tuple[str, int, int]]]:
        """Return {source_path: {chunk_index: (content_hash, start_line, end_line)}}
        for rows at or under `root`. The indexer compares files against this.

        Chunks without a vector are left out, so they count as new and get
        embedded. `include_unembedded` lists those as well, with an empty hash
        that no content matches, for callers that need to know every row.
        """
        result: dict[str, dict[int, tuple[str, int, int]]] = {}
        with self._conn() as con:
            rows = con.execute(f"""
                SELECT id, source_path, chunk_index, content_hash, start_line, end_line
                FROM   chunks
                WHERE  {_UNDER_PATH}
            """, _path_bounds(root)).fetchall()
            embedded = self._ids_with_vector(con, [r["id"] for r in rows])
        for r in rows:
            has_vector = r["id"] in embedded
            if has_vector or include_unembedded:
                result.setdefault(r["source_path"], {})[r["chunk_index"]] = (
                    r["content_hash"] if has_vector else "", r["start_line"], r["end_line"]
                )
        return result

    def _ids_with_vector(self, con: sqlite3.Connection, ids: list[str]) -> set[str]:
        """Return the given chunk ids that have a vector, and possibly others."""
        # A vec0 lookup by id also reads the vector (0.2 ms and up), a scan over
        # the ids alone does not. So past a few hundred ids the scan is faster.
        if len(ids) > _SQL_BATCH:
            return {r[0] for r in con.execute("SELECT id FROM vec_chunks")}
        return {
            i for i in ids
            if con.execute("SELECT 1 FROM vec_chunks WHERE id = ?", (i,)).fetchone()
        }

    def vectors_for_hashes(self, hashes: Iterable[str]) -> dict[str, bytes]:
        """Return {content_hash: packed vector} for the hashes that have a vector.

        Lets identical content anywhere in the DB share one embedding. Reads one
        vector per hash, however many chunks (license headers, vendored files)
        have the same content.
        """
        result: dict[str, bytes] = {}
        with self._conn() as con:
            for h in hashes:
                row = con.execute("""
                    SELECT v.vector
                    FROM   chunks c
                    JOIN   vec_chunks v ON v.id = c.id
                    WHERE  c.content_hash = ?
                    LIMIT  1
                """, (h,)).fetchone()
                if row:
                    result[h] = row[0]
        return result

    def iter_all_chunks(self):
        """Yield every chunk row with its vector. Used by export."""
        with self._conn() as con:
            rows = con.execute("""
                SELECT c.id, c.content, c.content_hash, c.source_path, c.repo,
                       c.language, c.chunk_index, c.start_line, c.end_line,
                       c.indexed_at, v.vector
                FROM   chunks c
                JOIN   vec_chunks v ON v.id = c.id
            """).fetchall()
        for r in rows:
            vec_blob = r["vector"]
            # Unpack the float32 blob
            import struct as _struct
            n = len(vec_blob) // 4
            vec = list(_struct.unpack(f"<{n}f", vec_blob))
            yield {
                "id": r["id"],
                "content": r["content"],
                "content_hash": r["content_hash"],
                "source_path": r["source_path"],
                "repo": r["repo"],
                "language": r["language"],
                "chunk_index": r["chunk_index"],
                "start_line": r["start_line"],
                "end_line": r["end_line"],
                "indexed_at": r["indexed_at"],
                "vector": vec,
            }

    def count(self) -> int:
        with self._conn() as con:
            return con.execute(
                "SELECT COUNT(*) FROM chunks WHERE repo != ?", (MEMORY_REPO,)
            ).fetchone()[0]

    def without_vectors(self, repo: Optional[str] = None) -> list[tuple[str, str]]:
        """(chunk id, repo) of every chunk that vector search can't find.

        One scan of all vector ids beats a lookup per chunk for the whole DB
        (0.4s vs 9s at 57k chunks); for a single small repo it's the reverse.
        """
        with self._conn() as con:
            if repo is None:
                rows = con.execute(
                    "SELECT id, repo FROM chunks "
                    "WHERE id NOT IN (SELECT id FROM vec_chunks)"
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT id, repo FROM chunks c WHERE repo = ? "
                    "AND NOT EXISTS (SELECT 1 FROM vec_chunks v WHERE v.id = c.id)",
                    (repo,),
                ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def chunk_counts_by_file(self) -> dict[str, int]:
        """Return {source_path: chunk_count} for all indexed files."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT source_path, COUNT(*) FROM chunks "
                "WHERE repo != ? GROUP BY source_path",
                (MEMORY_REPO,),
            ).fetchall()
            return {r[0]: r[1] for r in rows}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def chunk_id(source_path: str, chunk_index: int) -> str:
        return hashlib.sha256(f"{source_path}:{chunk_index}".encode()).hexdigest()

    @staticmethod
    def content_hash(content: str) -> str:
        return hashlib.sha256(content.encode()).hexdigest()
