"""`--repo` has to search the whole repo, not filter the global top results."""

from __future__ import annotations

import git
import pytest
from typer.testing import CliRunner

import ragdoll.cli as cli
from ragdoll.indexer import repo_filter
from ragdoll.store import EMBED_DIM, VectorStore


def _vec(x: float) -> list[float]:
    return [1.0, x] + [0.0] * (EMBED_DIM - 2)


def _row(repo: str, i: int, content: str, vector: list[float]) -> dict:
    path = f"{repo}/f{i}.py"
    return {
        "id": VectorStore.chunk_id(path, 0), "content": content,
        "content_hash": VectorStore.content_hash(content), "source_path": path,
        "repo": repo, "language": "python", "chunk_index": 0,
        "start_line": 1, "end_line": 1, "vector": vector,
    }


@pytest.fixture
def store(tmp_path):
    """100 strong matches in /big, 5 weaker ones in /small."""
    s = VectorStore(tmp_path / "t.db")
    s.upsert([_row("/big", i, f"deploy deploy deploy {i}", _vec(i / 1000)) for i in range(100)])
    s.upsert([
        _row("/small", i, f"deploy {i} " + "filler " * 40, _vec(1 + i)) for i in range(5)
    ])
    return s


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_small_repo_is_not_crowded_out(store, mode):
    hits = store.search(_vec(0), "deploy", top_k=3, repo="/small", mode=mode)
    assert len(hits) == 3
    assert {h.repo for h in hits} == {"/small"}


def test_vector_order_within_repo(store):
    hits = store.search(_vec(0), "deploy", top_k=5, repo="/small", mode="vector")
    assert [h.source_path for h in hits] == [f"/small/f{i}.py" for i in range(5)]


def test_explain_ranks_within_repo(store):
    rows = store.explain(_vec(0), "deploy", top_k=5, repo="/small")
    assert len(rows) == 5
    assert sorted(r["vector_rank"] for r in rows) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_unknown_repo_is_empty_and_no_repo_searches_all(store, mode):
    assert store.search(_vec(0), "deploy", top_k=3, repo="/nope", mode=mode) == []
    assert {h.repo for h in store.search(_vec(0), "deploy", top_k=3, mode=mode)} == {"/big"}


def test_repo_filter_accepts_how_people_type_paths(tmp_path, monkeypatch):
    repo = tmp_path / "proj"
    repo.mkdir()
    want = str(repo.resolve())
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(repo)
    for typed in (str(repo), f"{repo}/", ".", "~/proj", "~/proj/"):
        assert repo_filter(typed) == want
    assert repo_filter(None) is None
    assert repo_filter("") is None
    assert repo_filter("/deleted/repo/") == "/deleted/repo"
    assert repo_filter("ragdoll://memory") == "ragdoll://memory"


def test_repo_filter_finds_the_repo_from_a_folder_in_it(tmp_path, monkeypatch):
    sub = tmp_path / "proj" / "src" / "deep"
    sub.mkdir(parents=True)
    git.Repo.init(tmp_path / "proj")
    monkeypatch.chdir(sub)
    assert repo_filter(".") == str((tmp_path / "proj").resolve())


@pytest.mark.parametrize("command", ["search", "context"])
def test_cli_resolves_repo_before_asking_the_daemon(command, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_daemon_search", lambda q, k, repo, mode, db: seen.append(repo) or [])
    monkeypatch.chdir(tmp_path)
    CliRunner().invoke(cli.app, [command, "x", "--repo", "."])
    assert seen == [str(tmp_path.resolve())]
