"""Commands that delete or overwrite rows must never take more than was asked."""

from __future__ import annotations

import json
import os
import signal

import git
import pytest
from typer.testing import CliRunner

import ragdoll.indexer as ind
from ragdoll import cli
from ragdoll.store import MEMORY_REPO, VectorStore

from .test_integration import _FakeEmbedder


class _Embedder(_FakeEmbedder):
    """Stands in for ragdoll.embedder.Embedder, which takes a model name."""

    before_embed = None  # test hook, called before every embed batch

    def __init__(self, model_name: str = "nomic-ai/nomic-embed-text-v1.5"):
        self.model_name = model_name

    def _load_model(self):
        return self

    def embed(self, texts):
        if type(self).before_embed:
            type(self).before_embed()
        return super().embed(texts)


class _Env:
    def __init__(self, root, db):
        self.root, self.db = root, db

    def repo(self, name: str, files: int = 3):
        """A git repo with a few small, distinct files."""
        path = self.root / name
        path.mkdir()
        git.Repo.init(path)
        for i in range(files):
            (path / f"f{i:02d}.py").write_text(f"def {name.replace('-', '_')}_{i}():\n    return {i}\n")
        return path

    def run(self, *args):
        return CliRunner().invoke(cli.app, [str(a) for a in args])

    def store(self) -> VectorStore:
        return VectorStore(self.db)

    def sql(self, query: str, *args):
        with self.store()._conn() as con:
            return [tuple(r) for r in con.execute(query, args).fetchall()]

    def rows(self, path) -> int:
        """Chunks stored for files inside `path`."""
        return sum(p.startswith(f"{path}/") for (p,) in self.sql("SELECT source_path FROM chunks"))

    def table_sizes(self) -> set[int]:
        return {
            self.sql(f"SELECT COUNT(*) FROM {t}")[0][0]
            for t in ("chunks", "vec_chunks", "fts_chunks")
        }


@pytest.fixture()
def env(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    db = root / "store" / "test.db"
    monkeypatch.setenv("RAGDOLL_DB", str(db))
    monkeypatch.setenv("RAGDOLL_PROGRESS", "none")
    monkeypatch.setattr(cli, "_CONFIG_PATH", root / "config.json")
    monkeypatch.setattr("ragdoll.embedder.Embedder", _Embedder)
    monkeypatch.setattr(_Embedder, "before_embed", None)
    monkeypatch.setattr(ind, "_LOCK_PATH", root / ".index.lock")
    monkeypatch.setattr(ind, "_STATUS_PATH", root / "index.status")
    monkeypatch.setattr(ind, "_model_checked", False)
    return _Env(root, db)


class TestForget:
    def test_leaves_repos_with_a_similar_name(self, env):
        proj, v2 = env.repo("proj"), env.repo("proj-v2")
        env.run("index", proj)
        env.run("index", v2)
        result = env.run("forget", proj)
        assert "Removed 3 chunks" in result.output
        assert env.rows(proj) == 0
        assert env.rows(v2) == 3

    def test_file_that_is_already_gone_from_disk(self, env):
        proj = env.repo("proj")
        env.run("index", proj)
        (proj / "f00.py").unlink()
        result = env.run("forget", proj / "f00.py")
        assert "Removed 1 chunks" in result.output
        assert env.rows(proj) == 2

    def test_says_so_when_nothing_matched(self, env):
        proj = env.repo("proj")
        env.run("index", proj)
        result = env.run("forget", env.root / "nope")
        assert "Nothing indexed" in result.output
        assert env.rows(proj) == 3


class TestReindex:
    def test_ctrl_c_keeps_every_repo(self, env):
        a, b = env.repo("a"), env.repo("b")
        env.run("index", a)
        env.run("index", b)
        # list_repos() puts the most recently indexed first, so b runs first.
        before_a = env.sql("SELECT id, indexed_at FROM chunks WHERE repo = ? ORDER BY id", str(a))
        _Embedder.before_embed = lambda: os.kill(os.getpid(), signal.SIGINT)
        result = env.run("reindex")
        assert result.exit_code == 130
        assert "Nothing was deleted" in " ".join(result.output.split())
        assert (env.rows(a), env.rows(b)) == (3, 3)
        assert env.sql("SELECT id, indexed_at FROM chunks WHERE repo = ? ORDER BY id", str(a)) == before_a

    def test_busy_lock_changes_nothing(self, env, monkeypatch):
        fcntl = pytest.importorskip("fcntl")
        a = env.repo("a")
        env.run("index", a)
        monkeypatch.setattr(ind, "_DEFAULT_LOCK_TIMEOUT", 0)
        with open(ind._LOCK_PATH, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            result = env.run("reindex")
        assert result.exit_code == 1
        assert env.rows(a) == 3

    def test_refuses_a_model_with_another_dimension(self, env):
        a = env.repo("a")
        env.run("index", a)
        env.store().set_meta("embed_dim", "384")
        result = env.run("reindex")
        assert result.exit_code == 2
        assert "Nothing was changed" in " ".join(result.output.split())
        assert env.rows(a) == 3

    def test_model_is_recorded_only_after_a_full_run(self, env):
        a = env.repo("a")
        env.run("index", a)
        env.store().set_meta("embed_model", "old/model")
        _Embedder.before_embed = lambda: os.kill(os.getpid(), signal.SIGINT)
        env.run("reindex")
        assert env.store().get_meta("embed_model") == "old/model"
        _Embedder.before_embed = None
        assert env.run("reindex").exit_code == 0
        assert env.store().get_meta("embed_model") == "nomic-ai/nomic-embed-text-v1.5"

    def test_notes_are_re_embedded_with_text_and_date_intact(self, env):
        env.run("index", env.repo("a"))
        env.run("remember", "we use JWT not sessions", "--tags", "auth")
        store = env.store()
        note = store.list_memories()[0]
        cid = store.chunk_id(note["source_path"], 0)
        store.replace_vectors({cid: [1.0] + [0.0] * 767})
        assert env.run("reindex").exit_code == 0
        assert store.list_memories() == [note]
        best = store.search(_Embedder().embed_query(note["content"]), mode="vector", top_k=1)[0]
        assert best.repo == MEMORY_REPO and best.score == pytest.approx(0, abs=1e-5)


class TestImport:
    def _export(self, env):
        out = env.root / "export.jsonl"
        env.run("export", out)
        return out

    def test_bad_line_with_replace_keeps_the_old_index(self, env):
        a = env.repo("a")
        env.run("index", a)
        out = self._export(env)
        lines = out.read_text().splitlines()
        out.write_text("\n".join([lines[0], lines[1][:40], lines[2]]) + "\n")
        result = env.run("import", out, "--replace")
        assert result.exit_code == 1
        assert "Line 2" in result.output
        assert env.rows(a) == 3

    def test_row_missing_a_field_is_named(self, env):
        a = env.repo("a")
        env.run("index", a)
        out = self._export(env)
        row = json.loads(out.read_text().splitlines()[0])
        del row["end_line"]
        out.write_text(json.dumps(row) + "\n")
        result = env.run("import", out, "--replace")
        assert result.exit_code == 1 and "end_line" in result.output
        assert env.rows(a) == 3

    def test_empty_file_with_replace_keeps_the_old_index(self, env):
        a = env.repo("a")
        env.run("index", a)
        empty = env.root / "empty.jsonl"
        empty.write_text("\n")
        result = env.run("import", empty, "--replace")
        assert result.exit_code == 0 and "Nothing was imported" in " ".join(result.output.split())
        assert env.rows(a) == 3

    def test_replace_round_trip(self, env):
        a, b = env.repo("a"), env.repo("b")
        env.run("index", a)
        out = self._export(env)
        env.run("index", b)
        assert env.run("import", out, "--replace").exit_code == 0
        assert (env.rows(a), env.rows(b)) == (3, 0)
        assert env.table_sizes() == {3}


class TestIndexCommand:
    def test_deleted_file_is_removed_and_reported(self, env):
        a = env.repo("a")
        env.run("index", a)
        (a / "f01.py").unlink()
        result = env.run("index", a)
        assert "1 removed" in result.output
        assert env.rows(a) == 2
        assert env.table_sizes() == {2}

    def test_secret_indexed_by_an_older_version_is_removed(self, env):
        a = env.repo("a")
        env.run("index", a)
        state = a / "terraform.tfstate"
        state.write_text('{"password": "hunter2"}')
        env.store().upsert([{
            "id": VectorStore.chunk_id(str(state), 0), "content": state.read_text(),
            "content_hash": VectorStore.content_hash(state.read_text()),
            "source_path": str(state), "repo": str(a), "language": "unknown",
            "chunk_index": 0, "start_line": 1, "end_line": 1, "vector": [0.1] * 768,
        }])
        env.run("index", a)
        assert env.sql("SELECT COUNT(*) FROM chunks WHERE content LIKE '%hunter2%'") == [(0,)]
        assert env.table_sizes() == {3}

    def test_note_without_a_vector_is_repaired(self, env):
        a = env.repo("a")
        env.run("remember", "prod deploys are on tuesdays")
        note = env.store().list_memories()
        with env.store()._conn() as con:
            con.execute("DELETE FROM vec_chunks")
        env.run("index", a)
        assert env.store().without_vectors() == []
        assert env.store().list_memories() == note


class TestDedupe:
    def test_leaves_no_orphans(self, env):
        a = env.repo("a")
        if not (a / "F00.PY").exists():
            pytest.skip("needs a case-insensitive disk")
        os.link(a / "f01.py", a / "link.py")  # shares an inode, but is no duplicate
        env.run("index", a)
        (a / "link.py").unlink()
        os.link(a / "f01.py", a / "link.py")
        with env.store()._conn() as con:  # as an older build stored it
            old = dict(con.execute("SELECT * FROM chunks WHERE source_path = ?", (str(a / "link.py"),)).fetchone())
        (a / "link.py").unlink()
        env.run("index", a)
        path = str(a / "F00.PY")
        env.store().upsert([{**old, "id": VectorStore.chunk_id(path, 0), "source_path": path, "vector": [0.1] * 768}])
        os.link(a / "f01.py", a / "link.py")
        env.store().upsert([{**old, "vector": [0.1] * 768}])
        assert env.table_sizes() == {5}
        assert "Deleted 1 chunk rows" in env.run("dedupe").output
        assert env.table_sizes() == {4}


class TestFoundInReview:
    def test_rebase_does_not_drop_files_of_replayed_commits(self, env):
        a = env.repo("a")
        g = git.Repo(a).git
        with git.Repo(a).config_writer() as cfg:
            cfg.set_value("user", "name", "t").set_value("user", "email", "t@t")
        g.add("-A"); g.commit("-qm", "one"); g.checkout("-qb", "feature")
        (a / "feature.py").write_text("def feature():\n    return 1\n")
        g.add("-A"); g.commit("-qm", "feature"); g.checkout("-q", "-")
        (a / "base.py").write_text("def base():\n    return 1\n")
        g.add("-A"); g.commit("-qm", "base"); base = g.rev_parse("HEAD"); g.checkout("-q", "feature")
        env.run("index", a)
        # What the post-checkout hook does at the start of a rebase, checked in a real one
        hook = a / ".git" / "hooks" / "post-checkout"
        hook.write_text("#!/bin/sh\nls .git > ../state; ls > ../files\n"); hook.chmod(0o755)
        g.rebase(base)
        assert "rebase-" in (env.root / "state").read_text()
        assert "feature.py" not in (env.root / "files").read_text()
        (a / ".git" / "rebase-merge").mkdir(); (a / "feature.py").unlink()
        env.run("index", a)
        assert env.sql("SELECT COUNT(*) FROM chunks WHERE source_path LIKE '%feature.py'") == [(1,)]
        (a / ".git" / "rebase-merge").rmdir()
        env.run("index", a)
        assert env.sql("SELECT COUNT(*) FROM chunks WHERE source_path LIKE '%feature.py'") == [(0,)]

    def test_failing_git_keeps_committed_config(self, env, monkeypatch):
        a = env.repo("a")
        (a / "dev.tfvars").write_text("region = 1")
        git.Repo(a).git.add("-A")
        env.run("index", a)
        assert env.rows(a) == 4
        monkeypatch.setenv("GIT_CONFIG_COUNT", "bogus")  # makes every git call fail
        env.run("index", a)
        assert env.rows(a) == 4

    def test_ignore_pattern_does_not_match_folders_above_the_repo(self, env):
        (env.root / "projects").mkdir()
        a = env.repo("projects/a")
        (a / ".ragdollignore").write_text("projects/\nf01.py\n")
        env.run("index", a)
        assert env.rows(a) == 2

    def test_folder_that_looks_unmounted_keeps_its_rows(self, env):
        a = env.repo("a")
        (a / "vol").mkdir(); (a / "vol" / "x.py").write_text("x = 1\n")
        env.run("index", a)
        (a / "vol" / "x.py").unlink(); (a / "vol" / ".DS_Store").write_text("")
        env.run("index", a)
        assert env.rows(a) == 4

    def test_case_only_rename_leaves_one_copy(self, env):
        a = env.repo("a")
        (a / "Docs").mkdir(); (a / "Docs" / "x.py").write_text("x = 1\n")
        env.run("index", a)
        (a / "Docs").rename(a / "docs")
        env.run("index", a)
        assert env.rows(a) == 4

    def test_named_pipe_does_not_hang(self, env):
        a = env.repo("a")
        os.mkfifo(a / "pipe.py")
        assert env.run("index", a).exit_code == 0

    def test_interrupted_replace_loses_nothing(self, env, monkeypatch):
        a = env.repo("a")
        env.run("index", a)
        out = env.root / "e.jsonl"
        env.run("export", out)
        b = env.repo("b"); env.run("index", b)
        monkeypatch.setattr(VectorStore, "upsert", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        env.run("import", out, "--replace")
        assert (env.rows(a), env.rows(b)) == (3, 3)


class TestDoctor:
    def test_reports_chunks_without_a_vector(self, env):
        a = env.repo("a")
        env.run("index", a)
        cid = env.sql("SELECT id FROM chunks LIMIT 1")[0][0]
        with env.store()._conn() as con:
            con.execute("DELETE FROM vec_chunks WHERE id = ?", (cid,))
        result = env.run("doctor")
        assert result.exit_code == 1
        assert "Missing vectors" in result.output and "a: 1" in result.output

        env.run("index", a)
        assert env.store().without_vectors() == []

    def test_deleted_files_are_checked_past_the_first_fifty(self, env):
        a = env.repo("a", files=60)
        env.run("index", a)
        (a / "f59.py").unlink()
        result = env.run("doctor")
        assert "1 indexed file(s) no longer on disk" in " ".join(result.output.split())
