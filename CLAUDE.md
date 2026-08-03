See @AGENTS.md

## Python: uv only

Dependencies are managed by [uv](https://docs.astral.sh/uv/) and locked in `uv.lock`.

```bash
uv sync --frozen                 # create/refresh .venv exactly from the lock
uv run --frozen pytest tests/ -q # run anything inside it
uv add <pkg>                     # add a dependency (updates pyproject.toml + uv.lock)
```

- **Always `--frozen`.** These numbers were produced with a specific 111-package graph. Without
  `--frozen`, uv may re-resolve and a run can silently drift from the lock that the reported results
  depend on.
- **Never `pip install` into `.venv`** — it desynchronises the lock from reality, which is precisely
  the failure the lockfile exists to prevent.
- **Commit `uv.lock`.** It is the reproducibility claim, not a build artifact.
- **`package = false`** in `pyproject.toml`: the harness is run from the repo, not installed as a
  library, so uv resolves dependencies without trying to build this project.

`litellm` is pinned to `1.91.4` for a reason that will look arbitrary otherwise: 1.92+ ships a Rust
extension whose sdist needs Cargo `edition2024`, which fails to build on older toolchains. Do not
bump it without checking a wheel exists.

## Verifying anything that runs inside a SWE-bench container

The container's default `python3` is 3.11; **the agent's shell is not that shell.** `BASH_ENV`
activates the testbed's conda env, which pins the interpreter the repository needed at the time —
often 3.6, with no UTF-8 locale. Code that runs fine in the default shell can be dead in the agent's.

So verify container-side code the way the agent will actually run it:

```bash
docker run --rm --platform linux/amd64 -e BASH_ENV=/root/.bashrc <image> bash -c '...'
```

This is not a hypothetical. Two harness components ran silently inert through entire scored
benchmark runs because they used Python 3.7+ APIs and were "verified" in the wrong shell.

## Agent skills

### Issue tracker

Issues live in this repo's GitHub Issues (noczero/security-and-swe-agent-harness), via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default label vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
