#!/usr/bin/env bash
# Teach Claude Code and Cursor to use ragdoll: a short always-on rule and a skill
# with the details. install.sh and uninstall.sh call this, or run it yourself:
#
#   bash scripts/agents.sh install
#   bash scripts/agents.sh uninstall [--dry-run]
#
# Works with bash 3.2 (stock macOS).
set -euo pipefail

NAME="ragdoll"
OWN_SECTION="ragdoll search"  # in CLAUDE.md outside our block: the user wrote their own rule
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/examples"
START="<!-- $NAME:start -->"
END="<!-- $NAME:end -->"
OURS="<!-- Installed by $NAME. Reinstalling overwrites this file. -->"
CLAUDE_MD="$HOME/.claude/CLAUDE.md"
DRY_RUN=false

say() { echo "[$NAME] $1"; }

# CLAUDE.md without our block
without_block() {
    awk -v s="$START" -v e="$END" '$0==s{skip=1;next} $0==e{skip=0;next} !skip' "$CLAUDE_MD"
}

block_is_broken() {
    [[ "$(grep -cxF -- "$START" "$CLAUDE_MD" || true)" != "$(grep -cxF -- "$END" "$CLAUDE_MD" || true)" ]]
}

# Strip blank lines at the end of stdin
trim_end() { awk '/^[[:space:]]*$/{blank=blank $0 "\n";next} {printf "%s%s\n",blank,$0;blank=""}'; }

install_claude_rule() {
    if [[ -f "$CLAUDE_MD" ]]; then
        if block_is_broken; then
            say "Skipped $CLAUDE_MD: its $NAME markers don't pair up. Fix them and run this again."
            return
        fi
        if without_block | grep -qF -- "$OWN_SECTION"; then
            say "Skipped $CLAUDE_MD: it already has your own $NAME instructions."
            say "  To use ours, remove those and run this again."
            return
        fi
    fi
    local tmp; tmp="$(mktemp)"
    if [[ -f "$CLAUDE_MD" ]]; then without_block | trim_end > "$tmp"; fi
    if [[ -s "$tmp" ]]; then echo >> "$tmp"; fi
    { echo "$START"; cat "$SRC/CLAUDE.md"; echo "$END"; } >> "$tmp"
    cat "$tmp" > "$CLAUDE_MD"  # not mv, the file may be a symlink
    rm -f "$tmp"
    say "Rule:  $CLAUDE_MD"
}

# Copy a file with front matter, adding our marker right after it
install_file() {
    local from="$1" to="$2" label="$3"
    if [[ -e "$to" ]] && ! grep -qF -- "$OURS" "$to"; then
        cp "$to" "$to.bak"
        say "Kept your old $to as $(basename "$to").bak"
    fi
    mkdir -p "$(dirname "$to")"
    awk -v m="$OURS" '{print} $0=="---" && ++n==2 {print ""; print m}' "$from" > "$to"
    say "$label $to"
}

remove_file() {
    local file="$1"
    [[ -f "$file" ]] && grep -qF -- "$OURS" "$file" || return 0
    if [[ "$DRY_RUN" == true ]]; then say "Would remove: $file"; return; fi
    rm -f "$file"
    say "Removed: $file"
}

do_install() {
    local found=false
    if [[ -d "$HOME/.claude" ]]; then
        found=true
        install_claude_rule
        install_file "$SRC/skills/$NAME/SKILL.md" "$HOME/.claude/skills/$NAME/SKILL.md" "Skill:"
    fi
    if [[ -d "$HOME/.cursor" ]]; then
        found=true
        install_file "$SRC/$NAME.mdc" "$HOME/.cursor/rules/$NAME.mdc" "Rule: "
        install_file "$SRC/skills/$NAME/SKILL.md" "$HOME/.cursor/skills/$NAME/SKILL.md" "Skill:"
    fi
    if [[ "$found" == false ]]; then
        say "Found neither ~/.claude nor ~/.cursor, nothing to set up."
    fi
}

do_uninstall() {
    if [[ -f "$CLAUDE_MD" ]] && grep -qxF -- "$START" "$CLAUDE_MD"; then
        if block_is_broken; then
            say "Left $CLAUDE_MD alone: its $NAME markers don't pair up."
        elif [[ "$DRY_RUN" == true ]]; then
            say "Would remove the $NAME block from $CLAUDE_MD"
        else
            local tmp; tmp="$(mktemp)"
            without_block | trim_end > "$tmp"
            cat "$tmp" > "$CLAUDE_MD"
            rm -f "$tmp"
            say "Removed the $NAME block from $CLAUDE_MD"
        fi
    fi
    remove_file "$HOME/.cursor/rules/$NAME.mdc"
    local dir
    for dir in "$HOME/.claude/skills/$NAME" "$HOME/.cursor/skills/$NAME"; do
        remove_file "$dir/SKILL.md"
        if [[ "$DRY_RUN" == false && -d "$dir" ]]; then rmdir "$dir" 2>/dev/null || true; fi
    done
}

if [[ "${2:-}" == "--dry-run" ]]; then DRY_RUN=true; fi
case "${1:-}" in
    install)   do_install ;;
    uninstall) do_uninstall ;;
    *)         echo "Usage: bash $(basename "$0") install | uninstall [--dry-run]"; exit 1 ;;
esac
