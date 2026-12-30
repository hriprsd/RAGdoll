## RAGdoll: search by meaning

- To find code, docs or past decisions by meaning, or across repos, run `ragdoll search "how do we handle X"`. Add `--repo .` to search only the current repo.
- For an exact string or name, use `rg`. If you already know the file, just read it.
- If nothing useful comes back, check `ragdoll list` to see whether the repo is indexed. Ask before indexing a new one, it can take a while.
- For indexing, ignore rules, saved notes or problems, use the `ragdoll` skill.
