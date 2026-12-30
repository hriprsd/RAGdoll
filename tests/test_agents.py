"""The Claude Code and Cursor setup must never damage files the user wrote."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/agents.sh"
NAME = "ragdoll"
BASH = "/bin/bash" if os.path.exists("/bin/bash") else "bash"  # 3.2 on macOS

pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")

MINE = "# My rules\n\n- be brief\n"


@pytest.fixture
def home(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".cursor").mkdir()
    return tmp_path


def run(home: Path, *args: str) -> str:
    done = subprocess.run([BASH, str(SCRIPT), *args], capture_output=True, text=True,
                          env={"HOME": str(home), "PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def files(home: Path) -> dict[str, str]:
    return {str(p.relative_to(home)): p.read_text() for p in sorted(home.rglob("*")) if p.is_file()}


def test_install_then_uninstall_leaves_nothing_behind(home):
    claude = home / ".claude/CLAUDE.md"
    claude.write_text(MINE)
    before = files(home)
    run(home, "install")
    after = files(home)
    assert set(after) - set(before) == {
        f".claude/skills/{NAME}/SKILL.md", f".cursor/skills/{NAME}/SKILL.md", f".cursor/rules/{NAME}.mdc"}
    assert after[".claude/CLAUDE.md"].startswith(MINE)
    assert (ROOT / "examples/CLAUDE.md").read_text() in after[".claude/CLAUDE.md"]
    for name, text in after.items():
        if name.endswith(("SKILL.md", ".mdc")):
            assert text.startswith("---\n") and text.count(f"Installed by {NAME}") == 1

    run(home, "uninstall", "--dry-run")
    assert files(home) == after
    run(home, "uninstall")
    assert files(home) == before
    assert not (home / f".claude/skills/{NAME}").exists()


def test_installing_again_changes_nothing(home):
    (home / ".claude/CLAUDE.md").write_text(MINE)
    run(home, "install")
    once = files(home)
    run(home, "install")
    assert files(home) == once


def test_text_after_the_block_survives_an_update(home):
    claude = home / ".claude/CLAUDE.md"
    run(home, "install")
    claude.write_text(claude.read_text().replace("\n- ", "\n- OLD ", 1) + "\n# Mine\n- keep me\n")
    run(home, "install")
    text = claude.read_text()
    assert "OLD" not in text and "# Mine\n- keep me\n" in text and text.count(f"{NAME}:start") == 1


def test_own_instructions_are_left_alone(home):
    own = "# Tools\n- always run `ragdoll search` first\n"
    (home / ".claude/CLAUDE.md").write_text(own)
    assert "Skipped" in run(home, "install")
    assert (home / ".claude/CLAUDE.md").read_text() == own


def test_broken_markers_are_left_alone(home):
    broken = f"<!-- {NAME}:start -->\nhalf\n# Mine\n"
    (home / ".claude/CLAUDE.md").write_text(broken)
    run(home, "install")
    run(home, "uninstall")
    assert (home / ".claude/CLAUDE.md").read_text() == broken


def test_own_rule_file_is_backed_up_and_not_uninstalled(home):
    rule = home / f".cursor/rules/{NAME}.mdc"
    rule.parent.mkdir()
    rule.write_text("mine")
    run(home, "uninstall")
    assert rule.read_text() == "mine"
    run(home, "install")
    assert Path(f"{rule}.bak").read_text() == "mine"


def test_symlinked_claude_md_stays_a_link(home):
    real = home / "dotfiles.md"
    real.write_text(MINE)
    (home / ".claude/CLAUDE.md").symlink_to(real)
    run(home, "install")
    assert (home / ".claude/CLAUDE.md").is_symlink() and f"{NAME}:start" in real.read_text()


def test_only_sets_up_tools_that_are_there(tmp_path):
    assert "nothing to set up" in run(tmp_path, "install")
    assert files(tmp_path) == {}


def test_cursor_and_claude_rules_say_the_same():
    rule = (ROOT / f"examples/{NAME}.mdc").read_text()
    assert rule.split("---\n", 2)[2].strip() == (ROOT / "examples/CLAUDE.md").read_text().strip()
