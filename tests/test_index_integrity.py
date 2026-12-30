"""
Index integrity tests - the DB has to keep matching the files on disk.

Covers path deletes, pruning, line drift, the link between chunks and their
keyword rows (and the migration that adds it), forced re-embeds, cancellation
and the search lock. Uses the fake embedder from test_integration, so nothing
is downloaded.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import sqlite_vec

import ragdoll.indexer as ind
from ragdoll.chunker import MAX_FILE_SIZE, chunk_file
from ragdoll.indexer import Indexer
from ragdoll.search import pack_vector
from ragdoll.store import VectorStore

from .test_integration import _FakeEmbedder

posix_only = pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals and locks")
needs_permissions = pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs file permissions that apply to us"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Embedder(_FakeEmbedder):
    """Fake embedder that records every text it is given.

    `sign=-1` flips its vectors, standing in for a different model. `on_call`
    runs before each batch, so a test can cancel or fail part way through.
    """

    def __init__(self, sign: float = 1.0, on_call=None):
        self.sign = sign
        self.on_call = on_call
        self.calls: list[list[str]] = []

    @property
    def texts(self) -> list[str]:
        return [t for call in self.calls for t in call]

    def vector(self, text: str) -> list[float]:
        return [self.sign * x for x in self._vectorize(text)]

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.on_call:
            self.on_call()
        return [self.vector(t) for t in texts]


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    """Keep lock and status files out of the real ~/.ragdoll."""
    monkeypatch.setattr(ind, "_LOCK_PATH", tmp_path / "home" / ".index.lock")
    monkeypatch.setattr(ind, "_STATUS_PATH", tmp_path / "home" / "index.status")


@pytest.fixture()
def store(tmp_path):
    return VectorStore(tmp_path / "test.db")


@pytest.fixture()
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    return root


def _py(*names: str) -> str:
    """Source of a module with one small function, so one chunk, per name."""
    return "\n\n".join(f"def {n}():\n    return '{n}'" for n in names) + "\n"


def _write(root: Path, **files: str) -> None:
    """_write(root, a=src) creates root/a.py."""
    for name, text in files.items():
        (root / f"{name}.py").write_text(text)


def _row(path: str, idx: int = 0, text: str = "hello world", **extra) -> dict:
    return {
        "id": VectorStore.chunk_id(path, idx),
        "content": text,
        "content_hash": VectorStore.content_hash(text),
        "source_path": path,
        "repo": "/x",
        "language": "python",
        "chunk_index": idx,
        "start_line": 1,
        "end_line": 5,
        "vector": [0.1] * 768,
        **extra,
    }


def _query(store: VectorStore, sql: str, args=()) -> list[tuple]:
    with store._conn() as con:
        return [tuple(r) for r in con.execute(sql, args).fetchall()]


def _counts(store: VectorStore) -> tuple[int, int, int]:
    """(chunks, vectors, keyword rows)"""
    return tuple(
        _query(store, f"SELECT COUNT(*) FROM {t}")[0][0]
        for t in ("chunks", "vec_chunks", "fts_chunks")
    )


def _assert_in_step(store: VectorStore) -> None:
    """Every chunk has one vector and one keyword row, and points at the latter."""
    chunks, vectors, keywords = _counts(store)
    assert chunks == vectors == keywords
    linked = _query(store, """
        SELECT COUNT(*) FROM chunks c JOIN fts_chunks f ON f.rowid = c.fts_rowid
        WHERE f.id = c.id AND f.content = c.content
    """)[0][0]
    assert linked == chunks


def _paths(store: VectorStore) -> set[str]:
    return set(store.chunk_counts_by_file())


def _names(store: VectorStore) -> set[str]:
    return {Path(p).name for p in _paths(store)}


def _find(store: VectorStore, word: str) -> list[str]:
    """File names the keyword search returns for `word`."""
    hits = store.search([], query_text=word, top_k=50, mode="bm25")
    return sorted(Path(h.source_path).name for h in hits)


def _drop_vector(store: VectorStore, where: str, args=()) -> None:
    """Remove vectors only, as a rebuild of the vector table does."""
    with store._conn() as con:
        con.execute(f"DELETE FROM vec_chunks WHERE id IN (SELECT id FROM chunks WHERE {where})", args)


# ---------------------------------------------------------------------------
# Deleting by path
# ---------------------------------------------------------------------------

class TestDeleteByPath:
    def test_sibling_with_same_prefix_survives(self, store):
        """Forgetting /x/proj must not take /x/proj-v2 with it."""
        paths = ["/x/proj/a.py", "/x/proj/sub/b.py", "/x/proj-v2/a.py", "/x/proj.py", "/x/proj0/c.py"]
        store.upsert([_row(p) for p in paths])
        assert store.delete_by_prefix("/x/proj") == 2
        assert _paths(store) == {"/x/proj-v2/a.py", "/x/proj.py", "/x/proj0/c.py"}
        _assert_in_step(store)

    def test_percent_and_underscore_are_literal(self, store):
        store.upsert([_row(p) for p in (
            "/x/a_b/f.py", "/x/aXb/f.py", "/x/50%/f.py", "/x/50abc/f.py",
        )])
        assert store.delete_by_prefix("/x/a_b") == 1
        assert store.delete_by_prefix("/x/50%") == 1
        assert _paths(store) == {"/x/aXb/f.py", "/x/50abc/f.py"}

    def test_case_must_match(self, store):
        store.upsert([_row("/x/Proj/a.py"), _row("/x/proj/a.py")])
        assert store.delete_by_prefix("/x/proj") == 1
        assert _paths(store) == {"/x/Proj/a.py"}

    def test_trailing_slash(self, store):
        store.upsert([_row("/x/proj/a.py"), _row("/x/proj-v2/a.py")])
        assert store.delete_by_prefix("/x/proj/") == 1
        assert _paths(store) == {"/x/proj-v2/a.py"}

    def test_exact_file_path(self, store):
        """A file path removes that file, not another one that starts the same."""
        rows = [_row("/x/a.py", i, f"part {i}") for i in range(3)] + [_row("/x/a.pyi")]
        store.upsert(rows)
        assert store.delete_by_prefix("/x/a.py") == 3
        assert _paths(store) == {"/x/a.pyi"}

        store.upsert(rows)
        assert store.delete_by_source("/x/a.py") == 3
        assert store.delete_by_source("/x/a.py") == 0
        assert _paths(store) == {"/x/a.pyi"}
        _assert_in_step(store)

    def test_windows_separator(self, store, monkeypatch):
        store.upsert([_row("C:\\w\\proj\\a.py"), _row("C:\\w\\proj-v2\\a.py")])
        monkeypatch.setattr(os, "sep", "\\")
        assert store.delete_by_prefix("C:\\w\\proj") == 1
        assert _paths(store) == {"C:\\w\\proj-v2\\a.py"}

    def test_notes_survive_deleting_the_root(self, store):
        store.add_memory("remember the milk", embedder=_FakeEmbedder())
        store.upsert([_row("/x/a.py")])
        assert store.delete_by_prefix("/") == 1
        assert len(store.list_memories()) == 1

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="needs Connection.setlimit")
    def test_more_rows_than_sql_variables(self, store, monkeypatch):
        """A repo with more chunks than SQLite's variable limit must be deletable."""
        store.upsert([_row("/x/big.py", i, f"part {i}") for i in range(1200)])
        connect = sqlite3.connect

        def limited(*args, **kwargs):
            con = connect(*args, **kwargs)
            con.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
            return con

        monkeypatch.setattr(sqlite3, "connect", limited)
        assert store.delete_by_prefix("/x") == 1200
        assert _counts(store) == (0, 0, 0)

    def test_many_files_in_one_call(self, store):
        store.upsert([_row(f"/x/f{i}.py") for i in range(700)] + [_row("/x/f1.py", 1, "second")])
        gone = [f"/x/f{i}.py" for i in range(600)]
        assert store.delete_sources(gone + gone[:5] + ["/x/never-indexed.py"]) == 601
        assert len(_paths(store)) == 100
        assert store.delete_sources([]) == 0
        _assert_in_step(store)


# ---------------------------------------------------------------------------
# Writing rows
# ---------------------------------------------------------------------------

class TestUpsert:
    def test_vector_as_floats_or_bytes(self, store):
        vec = [0.25] * 768
        store.upsert([
            _row("/x/a.py", vector=vec),
            _row("/x/b.py", text="other", vector=pack_vector(vec)),
        ])
        got = store.vectors_for_hashes([
            VectorStore.content_hash("hello world"), VectorStore.content_hash("other"),
        ])
        assert list(got.values()) == [pack_vector(vec)] * 2

    def test_changed_text_replaces_the_keyword_row(self, store):
        store.upsert([_row("/x/a.py", text="walrus"), _row("/x/b.py", text="walrus")])
        store.upsert([_row("/x/a.py", text="penguin")])
        assert _find(store, "walrus") == ["b.py"]
        assert _find(store, "penguin") == ["a.py"]
        _assert_in_step(store)

    def test_same_text_keeps_the_keyword_row(self, store):
        """Rewriting a row with the same text must not touch the keyword index."""
        store.upsert([_row("/x/a.py"), _row("/x/b.py", text="other")])
        before = _query(store, "SELECT id, fts_rowid FROM chunks ORDER BY id")
        store.upsert([_row("/x/a.py", start_line=7, end_line=9, vector=[0.5] * 768)])
        assert _query(store, "SELECT id, fts_rowid FROM chunks ORDER BY id") == before
        assert _query(store, "SELECT start_line, end_line FROM chunks WHERE source_path = '/x/a.py'") == [(7, 9)]
        assert store.vectors_for_hashes([VectorStore.content_hash("hello world")]).popitem()[1] == \
            pack_vector([0.5] * 768)
        _assert_in_step(store)

    def test_overwriting_does_not_grow_the_vector_table(self, store):
        """vec0 only refills its newest block of 1024, so rewrites must be in place."""
        rows = [_row("/x/a.py", i, f"part {i}") for i in range(1100)]
        store.upsert(rows)
        pages = _query(store, "PRAGMA page_count")
        store.upsert(rows[:1000])
        assert _query(store, "PRAGMA page_count") == pages

    def test_repeated_id_in_one_batch(self, store):
        store.upsert([_row("/x/a.py", text="walrus"), _row("/x/a.py", text="penguin")])
        assert _find(store, "walrus") == []
        assert _find(store, "penguin") == ["a.py"]
        _assert_in_step(store)

    def test_vector_and_keyword_row_left_by_a_plain_sql_delete(self, store):
        """Writing a chunk whose row was deleted by hand must not fail or duplicate."""
        store.upsert([_row("/x/a.py", text="walrus"), _row("/x/b.py", text="other")])
        with store._conn() as con:
            con.execute("DELETE FROM chunks WHERE source_path = '/x/a.py'")
        store.upsert([_row("/x/a.py", text="penguin")])
        assert _find(store, "walrus") == []
        assert _find(store, "penguin") == ["a.py"]
        _assert_in_step(store)

    def test_replace_vectors_leaves_text_and_time_alone(self, store):
        """`reindex` swaps the vectors of notes, which have no file to read again."""
        store.upsert([_row("/x/a.py"), _row("/x/b.py", text="other"), _row("/x/c.py", text="third")])
        a, b, c = (VectorStore.chunk_id(f"/x/{n}.py", 0) for n in "abc")
        _drop_vector(store, "source_path = '/x/b.py'")
        text = _query(store, "SELECT * FROM chunks ORDER BY id")

        store.replace_vectors({a: [0.5] * 768, b: pack_vector([0.6] * 768), "no-such-id": [0.7] * 768})
        assert _query(store, "SELECT * FROM chunks ORDER BY id") == text
        assert dict(_query(store, "SELECT id, vector FROM vec_chunks")) == {
            a: pack_vector([0.5] * 768),
            b: pack_vector([0.6] * 768),
            c: pack_vector([0.1] * 768),
        }

    def test_update_lines_only_touches_lines(self, store):
        store.upsert([_row("/x/a.py", i, f"part {i}") for i in range(3)])
        columns = "id, content, content_hash, indexed_at, fts_rowid"
        before = _query(store, f"SELECT {columns} FROM chunks ORDER BY chunk_index")
        store.update_lines([("/x/a.py", 0, 11, 12), ("/x/a.py", 2, 31, 32)])
        assert _query(store, "SELECT start_line, end_line FROM chunks ORDER BY chunk_index") == \
            [(11, 12), (1, 5), (31, 32)]
        assert _query(store, f"SELECT {columns} FROM chunks ORDER BY chunk_index") == before


class TestLookups:
    def test_one_vector_per_hash(self, store):
        """A shared hash returns one vector, even if some of its chunks have none."""
        store.upsert(
            [_row(f"/x/f{i}.py", text="shared") for i in range(20)]
            + [_row("/x/bare.py", text="bare"), _row("/x/other.py", text="other")]
        )
        _drop_vector(store, "source_path IN ('/x/f0.py', '/x/f1.py', '/x/bare.py')")
        shared, bare, unknown = map(VectorStore.content_hash, ("shared", "bare", "unknown"))
        assert store.vectors_for_hashes([shared, bare, unknown]) == {shared: pack_vector([0.1] * 768)}
        assert store.vectors_for_hashes([]) == {}

    def test_chunk_map_covers_only_the_root(self, store):
        store.upsert([
            _row("/x/proj/a.py", 0, "one"), _row("/x/proj/a.py", 1, "two", start_line=6, end_line=9),
            _row("/x/proj/sub/b.py", text="three"), _row("/x/proj-v2/a.py"),
        ])
        one, two, three = map(VectorStore.content_hash, ("one", "two", "three"))
        a = {0: (one, 1, 5), 1: (two, 6, 9)}
        assert store.chunk_map("/x/proj") == {"/x/proj/a.py": a, "/x/proj/sub/b.py": {0: (three, 1, 5)}}
        assert store.chunk_map("/x/proj/") == store.chunk_map("/x/proj")
        assert store.chunk_map("/x/proj/a.py") == {"/x/proj/a.py": a}
        assert store.chunk_map("/nowhere") == {}

    @pytest.mark.parametrize("extra", [0, 600])
    def test_chunk_map_leaves_out_chunks_without_a_vector(self, store, extra):
        """Few rows and many rows are checked in different ways, so try both."""
        store.upsert([_row("/x/a.py", i, f"part {i}") for i in range(4 + extra)])
        _drop_vector(store, "chunk_index IN (1, 3)")
        found = store.chunk_map("/x")["/x/a.py"]
        assert set(found) == set(range(4 + extra)) - {1, 3}


# ---------------------------------------------------------------------------
# Migration and compatibility with older builds
# ---------------------------------------------------------------------------

_OLD_SCHEMA = """
    CREATE TABLE chunks (
        id TEXT PRIMARY KEY, content TEXT NOT NULL, content_hash TEXT NOT NULL,
        source_path TEXT NOT NULL, repo TEXT NOT NULL, language TEXT NOT NULL,
        chunk_index INTEGER NOT NULL, start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL, indexed_at TEXT
    );
    CREATE INDEX idx_chunks_source ON chunks(source_path);
    CREATE INDEX idx_chunks_repo ON chunks(repo);
    CREATE VIRTUAL TABLE vec_chunks USING vec0(
        id TEXT PRIMARY KEY, vector float[768] distance_metric=cosine
    );
    CREATE VIRTUAL TABLE fts_chunks USING fts5(
        id UNINDEXED, content, tokenize = 'porter unicode61 remove_diacritics 1'
    );
    CREATE TABLE ragdoll_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    INSERT INTO ragdoll_meta VALUES ('fts_schema_version', '2'), ('vec_schema_version', '2');
"""


def _old_insert(con: sqlite3.Connection, row: dict) -> None:
    """Store a row with the statements ragdoll used before chunks.fts_rowid."""
    con.execute("""
        INSERT OR REPLACE INTO chunks
            (id, content, content_hash, source_path, repo, language,
             chunk_index, start_line, end_line, indexed_at)
        VALUES
            (:id, :content, :content_hash, :source_path, :repo, :language,
             :chunk_index, :start_line, :end_line, 'then')
    """, row)
    con.execute("DELETE FROM vec_chunks WHERE id = ?", (row["id"],))
    con.execute("INSERT INTO vec_chunks(id, vector) VALUES (?, ?)", (row["id"], pack_vector(row["vector"])))
    con.execute("DELETE FROM fts_chunks WHERE id = ?", (row["id"],))
    con.execute("INSERT INTO fts_chunks(id, content) VALUES (?, ?)", (row["id"], row["content"]))


@pytest.fixture()
def old_db(tmp_path) -> Path:
    """A DB from an older build, damaged in every way seen in real ones.

    /x/ok.py       fine
    /x/gone.py     chunk row deleted, vector and keyword row left behind (2 of each)
    /x/twice.py    two keyword rows
    /x/novec.py    no vector
    /x/nokey.py    no keyword row
    """
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.executescript(_OLD_SCHEMA)
    for row in (
        _row("/x/gone.py", 0, "ghost one"), _row("/x/ok.py", text="walrus"),
        _row("/x/twice.py", text="penguin"), _row("/x/novec.py", text="ostrich"),
        _row("/x/gone.py", 1, "ghost two"), _row("/x/nokey.py", text="marmot"),
    ):
        _old_insert(con, row)
    con.execute("DELETE FROM chunks WHERE source_path = '/x/gone.py'")
    con.execute(
        "INSERT INTO fts_chunks(id, content) VALUES (?, 'penguin')",
        (VectorStore.chunk_id("/x/twice.py", 0),),
    )
    con.execute("DELETE FROM vec_chunks WHERE id = ?", (VectorStore.chunk_id("/x/novec.py", 0),))
    con.execute("DELETE FROM fts_chunks WHERE id = ?", (VectorStore.chunk_id("/x/nokey.py", 0),))
    con.commit()
    con.close()
    return path


class TestMigration:
    def _assert_migrated(self, store: VectorStore) -> None:
        # Four chunks each with a keyword row; /x/novec.py still has no vector.
        assert _counts(store) == (4, 3, 4)
        assert _query(store, """
            SELECT COUNT(*) FROM chunks c JOIN fts_chunks f ON f.rowid = c.fts_rowid
            WHERE f.id = c.id AND f.content = c.content
        """) == [(4,)]

    def test_old_db_is_linked_and_cleaned(self, old_db, caplog):
        with caplog.at_level(logging.INFO, logger="ragdoll.store"):
            store = VectorStore(old_db)
        self._assert_migrated(store)
        assert _find(store, "ghost") == []
        for word, name in (("walrus", "ok"), ("penguin", "twice"), ("ostrich", "novec"), ("marmot", "nokey")):
            assert _find(store, word) == [f"{name}.py"]
        assert len([r for r in caplog.records if "Migrated" in r.getMessage()]) == 1

        # A second open finds nothing left to do.
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="ragdoll.store"):
            self._assert_migrated(VectorStore(old_db))
        assert not caplog.records

    def test_first_open_from_several_places_at_once(self, old_db):
        """An editor's MCP server and a CLI command can both be first after an upgrade."""
        ready = threading.Barrier(8)

        def open_store(_):
            ready.wait()
            return VectorStore(old_db)

        with ThreadPoolExecutor(8) as pool:
            stores = list(pool.map(open_store, range(8)))
        self._assert_migrated(stores[0])

    def test_new_db_opened_from_several_places_at_once(self, tmp_path):
        for attempt in range(10):
            ready = threading.Barrier(8)

            def open_store(_):
                ready.wait()
                return VectorStore(tmp_path / f"{attempt}.db")

            with ThreadPoolExecutor(8) as pool:
                assert len(list(pool.map(open_store, range(8)))) == 8

    def test_opening_a_current_db_scans_nothing(self, store, monkeypatch):
        store.upsert([_row("/x/a.py")])
        ran: list[str] = []
        connect = sqlite3.connect

        def traced(*args, **kwargs):
            con = connect(*args, **kwargs)
            con.set_trace_callback(ran.append)
            return con

        monkeypatch.setattr(sqlite3, "connect", traced)
        VectorStore(store.db_path)
        assert ran
        assert not [s for s in ran if re.search(r"FROM\s+(chunks|vec_chunks|fts_chunks)\b", s, re.I)]

    def test_keyword_index_rebuild_links_rows_again(self, store):
        store.upsert([_row("/x/a.py", i, f"part {i}") for i in range(3)])
        store.delete_chunks_by_index("/x/a.py", [0])
        store.set_meta("fts_schema_version", "1")
        _assert_in_step(VectorStore(store.db_path))

    def test_rows_written_by_an_older_version(self, store):
        """An older ragdoll leaves fts_rowid empty. Its rows must still be replaceable."""
        store.upsert([_row("/x/a.py", text="walrus"), _row("/x/b.py", text="walrus"), _row("/x/c.py")])
        with store._conn() as con:
            for name in "ab":
                _old_insert(con, _row(f"/x/{name}.py", text="penguin"))
        assert _query(store, "SELECT COUNT(*) FROM chunks WHERE fts_rowid IS NULL") == [(2,)]

        store.upsert([_row("/x/a.py", text="ostrich")])
        assert _find(store, "penguin") == ["b.py"]
        assert store.delete_by_source("/x/b.py") == 1
        assert _find(store, "penguin") == []
        assert _find(store, "ostrich") == ["a.py"]
        _assert_in_step(store)


# ---------------------------------------------------------------------------
# Pruning - rows of files that are gone, emptied or excluded
# ---------------------------------------------------------------------------

class TestPruning:
    def test_deleted_file_is_removed(self, repo, store):
        (repo / "sub").mkdir()
        _write(repo, keep=_py("keep"), gone=_py("gone"))
        _write(repo / "sub", deep=_py("deep_one", "deep_two"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)

        expected = len(chunk_file(repo / "gone.py")) + len(chunk_file(repo / "sub" / "deep.py"))
        (repo / "gone.py").unlink()
        (repo / "sub" / "deep.py").unlink()
        (repo / "sub").rmdir()
        (repo / "sub").write_text("a file where a folder used to be\n")
        indexer.index_path(repo)
        assert _names(store) == {"keep.py", "sub"}
        assert _find(store, "deep_one") == []
        assert indexer._last_pruned == expected
        _assert_in_step(store)

        indexer.index_path(repo)
        assert indexer._last_pruned == 0

    @pytest.mark.parametrize("content", [
        b"", b"\n \n", b"\x00\x01binary", b"x = 1\n" * (MAX_FILE_SIZE // 6 + 1),
    ], ids=["empty", "blank", "binary", "too-large"])
    @pytest.mark.parametrize("single_file", [False, True])
    def test_file_with_nothing_left_to_index(self, repo, store, content, single_file):
        _write(repo, a=_py("walrus"), b=_py("penguin"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        (repo / "a.py").write_bytes(content)
        indexer.index_path(repo / "a.py" if single_file else repo)
        assert _find(store, "walrus") == []
        assert _names(store) == {"b.py"}
        assert indexer._last_pruned == 1
        _assert_in_step(store)

    def test_newly_ignored_file(self, repo, store):
        """Also covers a daemon, which indexes many times without restarting."""
        _write(repo, a=_py("walrus"), b=_py("penguin"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        (repo / ".ragdollignore").write_text("a.py\n")
        indexer.index_path(repo)
        assert _names(store) == {"b.py"}
        assert indexer._last_pruned == 1

    def test_file_in_a_folder_that_is_never_walked(self, repo, store):
        """Rows from before a folder was excluded are found although it is skipped."""
        skipped = repo / "node_modules"
        skipped.mkdir()
        _write(repo, a=_py("a"))
        _write(skipped, dep=_py("dep"))
        store.upsert([_row(str(ind._canonical_path(skipped / "dep.py")))])
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        assert _names(store) == {"a.py"}
        assert indexer._last_pruned == 1

    def test_file_replaced_by_a_symlink(self, repo, store):
        """Symlinks are not followed, so the old text could never be refreshed."""
        _write(repo, a=_py("a"), b=_py("b"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        (repo / "a.py").unlink()
        try:
            (repo / "a.py").symlink_to(repo / "b.py")
        except OSError:
            pytest.skip("cannot create symlinks here")
        indexer.index_path(repo)
        assert _names(store) == {"b.py"}

    def test_dot_folder_indexed_on_purpose_is_kept(self, repo, store):
        """Walking the parent skips it, but the user asked for it by name."""
        hidden = repo / ".github"
        hidden.mkdir()
        _write(hidden, flow=_py("flow"))
        _write(repo, a=_py("a"), gone=_py("gone"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(hidden)
        indexer.index_path(repo)
        (repo / "gone.py").unlink()
        indexer.index_path(repo)
        assert _names(store) == {"a.py", "flow.py"}

    def test_rows_without_a_vector_are_pruned_too(self, repo, store):
        _write(repo, a=_py("a"), b=_py("b"), gone=_py("gone"), short=_py("one", "two", "three"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        _drop_vector(store, "source_path LIKE '%gone.py' OR source_path LIKE '%b.py' OR chunk_index = 2")
        (repo / "gone.py").unlink()
        _write(repo, b="", short=_py("one", "two"))
        indexer.index_path(repo)
        assert _names(store) == {"a.py", "short.py"}
        assert _find(store, "three") == []
        _assert_in_step(store)

    @needs_permissions
    def test_unreadable_file_keeps_its_rows(self, repo, store):
        _write(repo, locked=_py("locked"), gone=_py("gone"), a=_py("a"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        (repo / "gone.py").unlink()
        (repo / "locked.py").chmod(0)
        try:
            indexer.index_path(repo)
            assert _names(store) == {"a.py", "locked.py"}
            indexer.index_path(repo / "locked.py")
            assert _names(store) == {"a.py", "locked.py"}
        finally:
            (repo / "locked.py").chmod(0o644)

    @needs_permissions
    @pytest.mark.parametrize("mode", [0o000, 0o300], ids=["no-access", "no-listing"])
    def test_folder_that_cannot_be_listed_keeps_its_rows(self, repo, store, mode):
        """With 0o300 a stat inside works, but the listing still cannot be trusted."""
        (repo / "sub").mkdir()
        _write(repo, a=_py("a"), gone=_py("gone"))
        _write(repo / "sub", b=_py("b"), c=_py("c"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        (repo / "gone.py").unlink()
        (repo / "sub" / "b.py").unlink()
        (repo / "sub").chmod(mode)
        try:
            indexer.index_path(repo)
            assert _names(store) == {"a.py", "b.py", "c.py"}
        finally:
            (repo / "sub").chmod(0o755)
        indexer.index_path(repo)
        assert _names(store) == {"a.py", "c.py"}

    def test_empty_walk_prunes_nothing(self, repo, store):
        """An unmounted volume looks like an empty folder."""
        _write(repo, a=_py("a"), b=_py("b"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        (repo / "a.py").unlink()
        (repo / "b.py").unlink()
        indexer.index_path(repo)
        assert _names(store) == {"a.py", "b.py"}
        _write(repo, b=_py("b"))
        indexer.index_path(repo)
        assert _names(store) == {"b.py"}

    def test_indexing_a_subfolder_leaves_siblings_alone(self, repo, store):
        for name in ("one", "one-more", "two"):
            (repo / name).mkdir()
            _write(repo / name, keep=_py("keep"), gone=_py("gone"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        for name in ("one", "one-more", "two"):
            (repo / name / "gone.py").unlink()
        indexer.index_path(repo / "one")
        left = {str(Path(p).relative_to(ind._canonical_path(repo))) for p in _paths(store)}
        assert left == {
            os.path.join("one", "keep.py"),
            os.path.join("one-more", "keep.py"), os.path.join("one-more", "gone.py"),
            os.path.join("two", "keep.py"), os.path.join("two", "gone.py"),
        }

    def test_cancelled_run_prunes_nothing(self, repo, store):
        _write(repo, a=_py("a"), b=_py("b"), gone=_py("gone"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        (repo / "gone.py").unlink()
        _write(repo, b="")
        indexer.index_path(repo, progress=lambda done, total: indexer.cancel())
        assert _names(store) == {"a.py", "b.py", "gone.py"}
        assert indexer._last_pruned == 0
        indexer.index_path(repo)
        assert _names(store) == {"a.py"}


# ---------------------------------------------------------------------------
# Edits - line numbers, repeated changes, reuse
# ---------------------------------------------------------------------------

class TestEdits:
    def _assert_lines_match(self, store: VectorStore, path: Path) -> None:
        rows = _query(
            store, "SELECT content, start_line, end_line FROM chunks WHERE source_path = ? ORDER BY chunk_index",
            (str(ind._canonical_path(path)),),
        )
        assert rows == [(c.content, c.start_line, c.end_line) for c in chunk_file(path)]

    @pytest.mark.parametrize("single_file", [False, True])
    def test_lines_added_above_move_the_chunk(self, repo, store, single_file):
        _write(repo, a=_py("alpha", "beta"), b=_py("other"))
        emb = _Embedder()
        indexer = Indexer(store, emb)
        indexer.index_path(repo)
        same = "SELECT id, content_hash, indexed_at, fts_rowid FROM chunks ORDER BY id"
        before = _query(store, same)
        emb.calls.clear()

        (repo / "a.py").write_text("\n\n\n" + _py("alpha", "beta"))
        target = repo / "a.py" if single_file else repo
        assert indexer.index_path(target) == 0
        self._assert_lines_match(store, repo / "a.py")
        # Nothing but the line numbers was written.
        assert emb.calls == []
        assert _query(store, same) == before
        assert (indexer._last_embedded, indexer._last_reused) == (0, 0)
        assert indexer._last_unchanged == (2 if single_file else 3)

    def test_counts_stay_equal_over_repeated_edits(self, repo, store):
        _write(repo, a=_py("alpha", "beta"), b=_py("steady"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        for text, found, lost in (
            (_py("alpha", "gamma"), "gamma", "beta"),
            (_py("zero", "alpha", "gamma", "delta"), "delta", "beta"),
            (_py("delta"), "delta", "gamma"),
            ("", "steady", "delta"),
            (_py("alpha", "beta"), "beta", "delta"),
            # alpha changes, beta only moves down
            (_py("alpha", "beta").replace("():\n", "():\n    extra = 1\n", 1), "extra", "delta"),
            (_py("omega", "omega"), "omega", "beta"),
        ):
            _write(repo, a=text)
            indexer.index_path(repo)
            assert _find(store, lost) == []
            assert set(_find(store, found)) == {"b.py" if found == "steady" else "a.py"}
            self._assert_lines_match(store, repo / "a.py")
            _assert_in_step(store)

    @pytest.mark.parametrize("single_file", [False, True])
    def test_chunk_without_a_vector_is_embedded_next_time(self, repo, store, single_file):
        """Its hash looks unchanged, so it used to stay invisible to vector search."""
        _write(repo, a=_py("alpha", "beta"), b=_py("other"))
        emb = _Embedder()
        indexer = Indexer(store, emb)
        indexer.index_path(repo)
        _drop_vector(store, "source_path LIKE '%a.py' AND chunk_index = 1")
        emb.calls.clear()
        indexer.index_path(repo / "a.py" if single_file else repo)
        assert len(emb.texts) == 1 and "beta" in emb.texts[0]
        _assert_in_step(store)

    def test_duplicates_embed_once_across_windows(self, repo, store, monkeypatch):
        """Copies that land in different embed windows still share one embedding."""
        monkeypatch.setattr(ind, "EMBED_WINDOW", 3)
        monkeypatch.setattr(ind, "ROW_FLUSH", 2)
        for i in range(10):
            _write(repo, **{f"f{i}": _py("shared", f"only_{i}")})
        emb = _Embedder()
        indexer = Indexer(store, emb)
        assert indexer.index_path(repo) == 20
        assert len(emb.texts) == len(set(emb.texts)) == 11
        assert (indexer._last_embedded, indexer._last_reused) == (11, 9)
        _assert_in_step(store)

        # A copy added later reuses the stored vector.
        emb.calls.clear()
        _write(repo, late=_py("shared"))
        assert indexer.index_path(repo) == 1
        assert emb.calls == []
        assert (indexer._last_reused, indexer._last_unchanged) == (1, 20)

    def test_only_changed_chunks_are_looked_up(self, repo, store, monkeypatch):
        """Loading every stored vector up front cost 10 s and 1.7 GB on a real DB."""
        _write(repo, a=_py("alpha", "beta"), b=_py("other"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        asked: list[str] = []
        lookup = store.vectors_for_hashes
        monkeypatch.setattr(store, "vectors_for_hashes", lambda hs: asked.extend(hs) or lookup(hs))
        indexer.index_path(repo)
        assert asked == []
        _write(repo, c=_py("fresh"))
        indexer.index_path(repo)
        assert asked == [VectorStore.content_hash(c.content) for c in chunk_file(repo / "c.py")]


# ---------------------------------------------------------------------------
# Forced re-embedding
# ---------------------------------------------------------------------------

class TestForce:
    def _vectors(self, store: VectorStore) -> dict[str, bytes]:
        return dict(_query(store, "SELECT c.content, v.vector FROM chunks c JOIN vec_chunks v ON v.id = c.id"))

    @pytest.mark.parametrize("single_file", [False, True])
    def test_re_embeds_everything_in_place(self, repo, store, single_file):
        _write(repo, a=_py("alpha", "beta"))
        if not single_file:
            _write(repo, b=_py("alpha", "gamma"))
        Indexer(store, _Embedder()).index_path(repo)
        before = _query(store, "SELECT id, content, fts_rowid FROM chunks ORDER BY id")

        new = _Embedder(sign=-1)
        indexer = Indexer(store, new)
        n = indexer.index_path(repo / "a.py" if single_file else repo, force=True)
        assert n == len(before)
        assert sorted(new.texts) == sorted({content for _, content, _ in before})
        assert self._vectors(store) == {t: pack_vector(new.vector(t)) for t in new.texts}
        assert _query(store, "SELECT id, content, fts_rowid FROM chunks ORDER BY id") == before
        assert indexer._last_embedded + indexer._last_reused == n
        assert indexer._last_unchanged == 0
        _assert_in_step(store)

    @pytest.mark.parametrize("crash", [False, True])
    def test_stopping_half_way_keeps_the_old_rows(self, repo, store, crash):
        for i in range(200):
            _write(repo, **{f"f{i}": _py(f"name_{i}")})
        old = _Embedder()
        Indexer(store, old).index_path(repo)
        texts = _query(store, "SELECT id, content FROM chunks ORDER BY id")

        new = _Embedder(sign=-1)
        indexer = Indexer(store, new)

        def stop():
            if len(new.calls) == 2:
                if crash:
                    raise RuntimeError("model died")
                indexer.cancel()

        new.on_call = stop
        if crash:
            with pytest.raises(RuntimeError, match="model died"):
                indexer.index_path(repo, force=True)
        else:
            assert indexer.index_path(repo, force=True) == len(new.texts) < 200
        assert _query(store, "SELECT id, content FROM chunks ORDER BY id") == texts
        vectors = self._vectors(store)
        assert len(vectors) == 200
        redone = {t for t, v in vectors.items() if v == pack_vector(new.vector(t))}
        assert redone <= set(new.texts) if crash else redone == set(new.texts)
        assert all(vectors[t] == pack_vector(old.vector(t)) for t in set(vectors) - redone)
        _assert_in_step(store)

    def test_still_removes_what_is_gone(self, repo, store):
        _write(repo, a=_py("alpha", "beta", "gamma"), b=_py("delta"))
        indexer = Indexer(store, _Embedder())
        indexer.index_path(repo)
        _write(repo, a=_py("gamma"))
        (repo / "b.py").unlink()
        indexer.index_path(repo, force=True)
        assert _find(store, "beta") == _find(store, "delta") == []
        assert _find(store, "gamma") == ["a.py"]
        assert indexer._last_pruned == 1
        _assert_in_step(store)

    def test_no_model_mismatch_warning(self, repo, store, monkeypatch, caplog):
        _write(repo, a=_py("alpha"))
        store.check_embed_model("some/other-model", 768)
        monkeypatch.setattr(ind, "_model_checked", False)
        with caplog.at_level(logging.WARNING):
            Indexer(store, _Embedder()).index_path(repo, force=True)
        assert "mismatch" not in caplog.text
        # A later plain run in the same process still has to check.
        with caplog.at_level(logging.WARNING):
            Indexer(store, _Embedder()).index_path(repo)
        assert "mismatch" in caplog.text

    def test_records_the_model_of_a_new_db(self, repo, store, monkeypatch):
        _write(repo, a=_py("alpha"))
        monkeypatch.setattr(ind, "_model_checked", False)
        Indexer(store, _Embedder()).index_path(repo, force=True)
        assert store.get_meta("embed_model") == _Embedder.model_name


# ---------------------------------------------------------------------------
# Cancelling
# ---------------------------------------------------------------------------

_SLOW_INDEX = """
import sys, time
from pathlib import Path
from ragdoll.indexer import Indexer
from ragdoll.store import VectorStore
from tests.test_integration import _FakeEmbedder

class Slow(_FakeEmbedder):
    def embed(self, texts):
        print("embedding", flush=True)
        time.sleep(60)
        return super().embed(texts)

Indexer(VectorStore(Path(sys.argv[1])), Slow()).index_path(Path(sys.argv[2]))
"""


class TestCancel:
    @pytest.mark.parametrize("single_file, window", [(False, 1024), (False, 20), (True, 1024)])
    def test_stops_after_one_small_batch(self, repo, store, monkeypatch, single_file, window):
        """Cancelling used to embed the rest of the 1024-chunk window first.

        With a window of 20 the cancel comes while files are still being planned.
        """
        monkeypatch.setattr(ind, "EMBED_WINDOW", window)
        if single_file:
            _write(repo, big=_py(*(f"name_{i}" for i in range(300))))
        else:
            for i in range(300):
                _write(repo, **{f"f{i}": _py(f"name_{i}")})
        target = repo / "big.py" if single_file else repo
        emb = _Embedder()
        indexer = Indexer(store, emb)
        emb.on_call = indexer.cancel
        start = time.monotonic()
        n = indexer.index_path(target)
        # It also used to wait 10 s for a planner thread that was already done.
        assert time.monotonic() - start < 5
        assert len(emb.calls) == 1
        assert len(emb.texts) <= 64
        # What was embedded is kept, and the next run does only the rest.
        assert n == store.count() == len(emb.texts)
        _assert_in_step(store)
        emb.on_call = None
        indexer.index_path(target)
        assert store.count() == 300
        assert len(emb.texts) == 300

    def test_rows_with_a_known_vector_are_still_written(self, repo, store):
        _write(repo, a=_py("alpha"))
        emb = _Embedder()
        indexer = Indexer(store, emb)
        indexer.index_path(repo)
        emb.calls.clear()
        _write(repo, copy=_py("alpha"), new=_py("beta"))
        indexer.index_path(repo, progress=lambda done, total: done == total and indexer.cancel())
        assert _names(store) == {"a.py", "copy.py"}
        assert emb.calls == []
        assert (indexer._last_embedded, indexer._last_reused) == (0, 1)
        _assert_in_step(store)

    @posix_only
    def test_second_ctrl_c_exits_at_once(self, repo, tmp_path):
        """It used to take a third press, although the message says "again"."""
        _write(repo, a=_py("alpha"))
        proc = subprocess.Popen(
            [sys.executable, "-c", _SLOW_INDEX, str(tmp_path / "slow.db"), str(repo)],
            cwd=Path(__file__).parent.parent,
            env={**os.environ, "RAGDOLL_HOME": str(tmp_path / "home")},
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            assert proc.stdout.readline() == "embedding\n"
            proc.send_signal(signal.SIGINT)
            assert "Press Ctrl+C again" in proc.stderr.readline()
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=5) == -signal.SIGINT
        finally:
            proc.kill()
            proc.communicate()

    def test_previous_handler_is_restored(self, repo, store):
        _write(repo, a=_py("alpha"))
        before = signal.getsignal(signal.SIGINT)
        emb = _Embedder(on_call=lambda: signal.raise_signal(signal.SIGINT))
        indexer = Indexer(store, emb)
        indexer.index_path(repo)
        assert indexer._cancelled
        assert signal.getsignal(signal.SIGINT) is before


# ---------------------------------------------------------------------------
# Search lock
# ---------------------------------------------------------------------------

@posix_only
class TestSearchLock:
    def test_search_does_not_wait_for_a_running_index(self):
        with ind._index_lock():
            with ind._index_lock(timeout=0, purpose="search"):
                assert ind._LOCK_PATH.with_name(".search.lock").exists()

    def test_only_one_search_at_a_time(self):
        with ind._index_lock(purpose="search"):
            # An index can start while a search runs ...
            with ind._index_lock(timeout=0):
                pass
            # ... but a second search has to wait.
            with pytest.raises(ind.LockBusy, match="waiting to search"):
                with ind._index_lock(timeout=0, purpose="search"):
                    pass


class TestHeartbeatDuringEmbedding:
    def test_status_stays_fresh_while_one_window_embeds(self, tmp_path, monkeypatch):
        """A window of chunks can embed for minutes. `ragdoll status` must not
        call that stalled, so the heartbeat has to move between embed batches."""
        import ragdoll.indexer as ind
        beats = []
        monkeypatch.setattr(ind, "_write_status", lambda *args: beats.append(args))
        clock = iter(range(0, 1_000_000, 2))  # every reading is 2s after the last
        monkeypatch.setattr(ind.time, "monotonic", lambda: next(clock))

        repo = tmp_path / "repo"
        repo.mkdir()
        for i in range(ind.EMBED_BATCH * 3):
            (repo / f"f{i:03d}.py").write_text(f"def function_number_{i}():\n    return {i}\n")
        indexer = Indexer(VectorStore(tmp_path / "t.db"), _FakeEmbedder())
        indexer.index_path(repo)

        total = ind.EMBED_BATCH * 3
        assert beats.count(("repo", total, total)) >= 3  # one per embed batch, after the last file
        assert indexer._progress is None

    def test_upgrade_of_an_old_db_is_announced(self, tmp_path, caplog):
        db = tmp_path / "t.db"
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "a.py").write_text("def a():\n    return 1\n")
        Indexer(VectorStore(db), _FakeEmbedder()).index_path(repo)
        assert "Upgrading" not in caplog.text  # a new DB has nothing to upgrade
        with VectorStore(db)._conn() as con:
            con.execute("ALTER TABLE chunks DROP COLUMN fts_rowid")
        VectorStore(db)
        assert "Upgrading the ragdoll index" in caplog.text
