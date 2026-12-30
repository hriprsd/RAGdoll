<p align="center">
  <img src="assets/logo.svg" width="120" alt="RAGdoll">
</p>

<h1 align="center">RAGdoll</h1>

<p align="center">
  <strong>Search all your projects at once, by meaning or by keyword.<br>Fully local. One SQLite file.</strong>
</p>

<p align="center">
  <a href="#install">Install</a> &middot;
  <a href="#usage">Usage</a> &middot;
  <a href="#connect-your-editor">Claude Code and Cursor</a> &middot;
  <a href="#what-gets-indexed">What gets indexed</a> &middot;
  <a href="#troubleshooting">Troubleshooting</a> &middot;
  <a href="#learn-more">Docs</a>
</p>

---

AI coding tools see the repo you're in and forget everything when the session ends. RAGdoll fills those gaps:

- **Every repo at once.** Ask "how did I handle auth in the Go service?" while working in the Python one.
- **Decisions, not just code.** `ragdoll remember "we use JWT, mobile can't do cookies"` shows up in search next to your code.
- **Context for any LLM.** `ragdoll context "auth flow" | pbcopy` packs the best matches into a token budget.

```bash
ragdoll index ~/my-project
ragdoll search "how do we handle rate limiting"
```

## Install

Needs Python 3.11+ and about 500 MB of disk for dependencies and the model.

```bash
git clone https://github.com/hriprsd/RAGdoll
cd RAGdoll
./scripts/install.sh          # add --yes to skip the prompts
```

This creates a virtualenv in `~/.ragdoll/venv` and puts a `ragdoll` command on your `PATH`. The embedding model (~200 MB) is downloaded once, during install or on first use. After that, nothing leaves your machine.

<details>
<summary><strong>Windows</strong></summary>

Run `bash scripts/install.sh` from **Git Bash** (ships with [Git for Windows](https://git-scm.com/download/win)). The `ragdoll` command works from Git Bash. From PowerShell or cmd, call the binary directly:

```powershell
$env:USERPROFILE\.ragdoll\venv\Scripts\ragdoll.exe --help
```

</details>

<details>
<summary><strong>Uninstall</strong></summary>

```bash
./scripts/uninstall.sh        # asks before deleting your index
./scripts/uninstall.sh --yes  # no prompts, keeps your index
```

Also removes RAGdoll's git hooks, launchd agent, `PATH` entry, and Claude Code and Cursor setup. Anything else in those files is left alone.

</details>

## Usage

| Command | What it does |
|---|---|
| `ragdoll index <path>` | Index a repo, or update it |
| `ragdoll search "query"` | Search everything |
| `ragdoll context "query"` | Pack the best matches into one block for an LLM |
| `ragdoll remember "note"` | Save a searchable note. `ragdoll memories` lists them |
| `ragdoll forget <path or id>` | Remove a repo, file or note from the index |
| `ragdoll list` / `stats` / `status` | See what's indexed, and the progress of a running index |
| `ragdoll serve` / `stop` | Run or stop the optional background server |
| `ragdoll doctor` | Check the index and the install |

### Index

```bash
ragdoll index ~/my-project
```

The first run embeds everything. After that only changed content is embedded, and files that were deleted or are now ignored are removed. Stopping early is safe: run it again and it carries on.

For big repos:

```bash
ragdoll --quantized index ~/my-project     # ~2x faster, tiny recall cost
ragdoll --fast index ~/my-project          # ~3x faster, slightly weaker recall
ragdoll index ~/my-project --throttle 150  # slower, but keeps the machine cool
```

`--quantized` and `--fast` use a different model, so each has its own index file. RAGdoll remembers the last one you picked. `--standard` switches back.

To keep an index fresh automatically, use git hooks or the file watcher:

```bash
ragdoll hooks install                  # update after checkout, merge and rebase
ragdoll serve --watch ~/my-project     # update on save
```

### Search

```bash
ragdoll search "how do we handle rate limiting"     # hybrid: meaning + keywords (default)
ragdoll search "handleRateLimit" --mode bm25        # exact names and error strings
ragdoll search "auth flow" --mode vector            # meaning only
ragdoll search "JWT" --repo . --top-k 5             # only the repo you're in
```

### Pack context for an LLM

```bash
ragdoll context "auth flow" --tokens 4000 | pbcopy
ragdoll context "rate limiting" --repo ~/my-project > ctx.txt
```

### Background server (optional)

Loading the model takes a moment on every search. `ragdoll serve` keeps it loaded, and `search` and `context` use it automatically.

It listens on `127.0.0.1:7474` with no authentication, so skip it on shared machines.

## Connect your editor

**Claude Code and Cursor:** the installer offers to add a short rule, so the assistant knows when to search, and a skill with the full reference. To do it later:

```bash
bash scripts/agents.sh install      # or: uninstall
```

In `~/.claude/CLAUDE.md` it only touches its own marked block. This is all you need if your assistant can run shell commands.

**As an MCP server:** RAGdoll also works as an MCP tool. Add this to `.cursor/mcp.json` for **Cursor**, or `.mcp.json` in your project for **Claude Code**:

```json
{
  "mcpServers": {
    "ragdoll": { "command": "ragdoll", "args": ["mcp"] }
  }
}
```

For Claude Code in every project, run this instead:

```bash
claude mcp add --scope user ragdoll -- ragdoll mcp
```

Either way, your assistant gets a `search_codebase` tool. Other tools can use the HTTP API or the [OpenAI-compatible embeddings endpoint](docs/advanced.md#openai-compatible-embeddings-endpoint).

## What gets indexed

Text and code files up to 1 MB. These are always skipped:

| | |
|---|---|
| **Secrets** | `.env`, `*.pem`, `*.key`, `id_rsa`, `credentials.json`, Terraform state |
| **Possible secrets** | `*.tfvars`, `*secret*.yaml`, `kubeconfig` and similar, **unless git tracks them** |
| **Dependencies and builds** | `node_modules/`, `.venv/`, `dist/`, `build/`, lock files, minified files |
| **Everything else** | Binaries, media, archives, symlinks, most dotfiles |

If a possible secret is tracked by git, your uncommitted edits to it are indexed too.

To skip more, add a `.ragdollignore`. It uses `.gitignore` syntax and works in any directory:

```
tests/fixtures/
*.generated.ts
crds/
```

`.gitignore` itself is not read yet.

## How it works

1. **Split** each file into chunks: by function or class for Python, TypeScript, JavaScript, Go and Rust, by heading for Markdown, by line window for the rest.
2. **Embed** each chunk locally with [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) on ONNX Runtime. No PyTorch, no API key.
3. **Store** text, vectors ([sqlite-vec](https://github.com/asg017/sqlite-vec)) and a keyword index (FTS5) in `~/.ragdoll/ragdoll.db`.
4. **Search** by meaning and by keyword, then merge the two rankings with Reciprocal Rank Fusion.

Indexing a large repo peaks at around 2-3 GB of RAM. [Tuning](docs/advanced.md#performance-tuning) covers the settings.

## Troubleshooting

Start with `ragdoll doctor`. It finds most problems and says how to fix them.

| Symptom | Fix |
|---|---|
| Missing vectors, partial, unindexed or deleted files | `ragdoll index <repo>` |
| A repo you deleted still shows up | `ragdoll forget <path>` |
| Model mismatch warning, or junk results on a new machine | `ragdoll reindex` |
| First search hangs for minutes | The model is downloading. It happens once |
| Model download fails behind a proxy | Put the model files in `~/.cache/fastembed/` and set `HF_HUB_OFFLINE=1` |
| Port 7474 is taken | `ragdoll serve --port 7475` |
| Watcher misses files in Documents, Desktop or iCloud (macOS) | Give your terminal Full Disk Access |
| `fastembed` or `onnxruntime` won't install | `pip install --upgrade pip` inside the venv, then run the installer again |

## Learn more

- [Advanced usage](docs/advanced.md): tuning, multiple indexes, backup and sharing, start at login, debugging a query
- [How it works](docs/how-it-works.md): embeddings, BM25 and rank fusion from scratch
- [Architecture](docs/architecture.md): indexing, search and server diagrams

On Medium: [why I built it](https://medium.com/@hriprsd/i-built-a-local-rag-engine-because-my-ai-tools-keep-forgetting-everything-6f6a550817d5), [ONNX and hybrid search](https://medium.com/@hriprsd/building-ragdoll-part-2-onnx-hybrid-search-and-why-i-skipped-pytorch-f33e967f0912), [indexing a 10,000-file repo](https://medium.com/@hriprsd/building-ragdoll-part-3-what-happened-when-i-indexed-a-10-000-file-repo-436d35bcdd1e).

## License

MIT. Logo inspired by Dangerous Dave and Raggedy Ann.
