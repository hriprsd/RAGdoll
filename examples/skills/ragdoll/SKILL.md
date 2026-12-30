---
name: ragdoll
description: Reference for the ragdoll CLI, a local semantic search index over code and docs. Use when indexing or updating a repo, writing a .ragdollignore, saving or finding notes, debugging missing or poor search results, or when a ragdoll command fails.
---

# RAGdoll

RAGdoll indexes repos into one local SQLite file and searches them by meaning and by keyword. Nothing leaves the machine.

## Search

| Command | Use it for |
|---|---|
| `ragdoll search "query"` | Meaning and keywords together. The default |
| `ragdoll search "query" --mode bm25` | Exact names and error strings |
| `ragdoll search "query" --mode vector` | Meaning only |
| `ragdoll search "query" --repo <path>` | One repo. `.` works from anywhere inside it |
| `ragdoll search "query" -k 20` | More results |
| `ragdoll context "query" --tokens 4000` | The best matches as one block of text |
| `ragdoll explain "query"` | Why each result ranked where it did |

Phrase the query as a question or a short description. For a bare identifier, `rg` is faster.

## Index

1. Look for noise first, with `scout tree` or `ls`: generated files, vendored code, CRDs, large fixtures.
2. If there is any, put a `.ragdollignore` in the repo root. It uses `.gitignore` syntax:

   ```
   crds/
   *.generated.ts
   tests/fixtures/
   ```

3. Run `ragdoll index <path>`. A big repo can take from minutes to an hour the first time. Stopping is safe, the next run carries on.

Run the same command to update. It embeds only what changed and removes files that were deleted or are now ignored. `ragdoll forget <path>` removes a repo that no longer exists.

Skipped by default, no need to list: `.git`, `node_modules`, virtualenvs, build output, lock files, minified files, binaries, media, archives, most dotfiles, files over 1 MB, `.env`, keys and Terraform state. Files that often hold secrets, such as `*.tfvars` and `*secret*.yaml`, are indexed only if git tracks them. `.gitignore` is not read, so ignored folders with other names need a line in `.ragdollignore`.

## Notes

```bash
ragdoll remember "we use JWT, mobile can't do cookies" --tags auth
ragdoll memories       # list notes and their ids
ragdoll forget <id>
```

Notes show up in search next to code. Save one only when the user asks.

## Problems

Start with `ragdoll doctor`.

| Problem | Fix |
|---|---|
| Missing vectors, partial, unindexed or deleted files | `ragdoll index <repo>` |
| Results point to a repo that is gone | `ragdoll forget <path>` |
| Model mismatch | `ragdoll reindex`. It embeds everything again, so ask first |
| A command waits for another ragdoll process | Only one index runs at a time. `ragdoll status` shows it |
| Search is slow to start | It loads the model each time. `ragdoll serve` keeps it loaded |

Never delete `~/.ragdoll/ragdoll.db`. It holds the whole index and the saved notes.
