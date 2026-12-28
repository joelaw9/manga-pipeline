# manga_pipeline

Suwayomi to Kavita manga pipeline: junk removal, metadata, bad-download repair, AVIF conversion

## Setup

Python 3.13+ (system install) and pip 25.1+. Installs the runtime and dev dependencies listed in `pyproject.toml`:

```bash
python -m pip install --group dev
```

The pipeline's database is a PostgreSQL 17 server (`database.*` in the config). The tests need one on this machine at `localhost:5432`, set up once as its superuser (`postgres`):

- `ALTER SYSTEM SET max_connections = 300`, then restart the service: a parallel run holds about 100 connections.
- In `pg_hba.conf`, above the other lines, then `SELECT pg_reload_conf()`: `host all mp_test 127.0.0.1/32 trust` and `host all mp_test ::1/128 trust`.
- `CREATE ROLE mp_test LOGIN CREATEDB PASSWORD 'mp_test'`. The role must never exist on the pipeline's own server.

The tests keep a pool of databases `mp_test_pool_<n>` on that server between runs (about 7.5 MB each); drop them with no run going to get the space back.

## Usage

```bash
python -m manga_pipeline.cli --help
```

Commands: `intake`, `process`, `export` (the 3 parts, each on its own timer), `status`, `retry CHAPTER_ID` / `retry --series ID`, `state reset --yes`, `state adopt --yes`, `smoke` (checks Suwayomi and Kavita with reads only; exit 1 when a check fails). `--config` and `--set` go before the command. A part refuses to run (exit 4) until this database owns the share: run `state adopt --yes` once, with the share mounted.

## Tests

```bash
python -m pytest -q -n auto
```

Affected tests only, for iterating (pytest-testmon); CI runs the full suite on every pull request push:

```bash
python -m pytest -q --testmon
```

## Configuration

`config.yaml` holds this machine's own settings and secrets and is not committed. It starts as a copy of `config.yaml.example`, which is committed and holds no secrets. Every key in `config.yaml` must also be in the example, with the same type: the program refuses to start otherwise and names the key.

Any key can also come from an environment variable, `MANGA_PIPELINE_` plus the key in capitals with `.` as `_` (e.g. `MANGA_PIPELINE_LOGGING_LEVEL`), or for one run from `--set logging.level=DEBUG`. A flag beats the variable, which beats the file; a key supplied that way may be left out of `config.yaml`.

The settings that are the same on every machine are kept in the pipeline's database. `manga_pipeline/settings.yaml` lists them, with the value a new pipeline starts with. Print them, and change them for every machine, with:

```bash
python -m manga_pipeline.cli settings list
```

```bash
python -m manga_pipeline.cli settings set export.rewrites_open=20
```

## Merging

`main` changes only through a pull request whose 2 required checks (`.github/workflows/tests.yml`) pass: `tests` (lint, format, types, import contracts, dead code, the full test suite on Windows) and `tests-linux` (the gitleaks history scan, the full test suite on Linux), each job gathering its shards' results; its `audit` job (pip-audit, on every PR and weekly) is not required. Once the repo is on GitHub, apply the rule once with the GitHub CLI from the project folder. GitHub enforces it on public repos, and on private ones only with GitHub Pro or a paid organization plan:

```bash
gh api --method POST "repos/{owner}/{repo}/rulesets" --input .github/rulesets/main.json
```

To update a ruleset that already exists, send the file with a `PUT` on its id, which `gh api "repos/{owner}/{repo}/rulesets" --jq '.[] | select(.name == "main") | .id'` prints:

```bash
gh api --method PUT "repos/{owner}/{repo}/rulesets/RULESET_ID" --input .github/rulesets/main.json
```

Locally, git hooks in `.githooks/` check every commit: secrets (gitleaks), the staged files' comments, no tracked file that a `.gitignore` covers, lint, format, SPEC citations and the Layout table of `AGENTS.md`. A merge commit or squash commit also runs the types, import contracts, dead code and every file's comments. A failing check refuses the commit. A fast-forward creates no commit and runs no hook: `git merge --ff` / `--ff-only` and `git pull` (fast-forward only here) move a branch without them, so merge branches with a plain `git merge BRANCH`. The scaffold turns the hooks on; a fresh clone needs:

```bash
git config core.hooksPath .githooks
```

Keep that path relative: git then runs each worktree's own `.githooks`; an absolute path makes every worktree run the hooks of the checkout it names.

```bash
git config merge.ff false
```

```bash
git config pull.ff only
```

`merge.ff false` makes a plain `git merge` create a merge commit, so the hook runs; a squash merge then needs `git merge --squash --ff BRANCH` (the checks run when you commit it). An abandoned squash leaves `.git/SQUASH_MSG`, and every commit runs the checks until `git reset` removes it.

## Preflight

Before its work the program checks its requirements (SPEC "Preflight"): a hard problem stops the run with exit code 4, a soft one (e.g. less free disk space than `preflight.min_free_mb`) is logged as a warning.

## Logs

Log records go to the console. `intake`, `process` and `export` also write them to their own file in the `logging.dir` folder (`intake.log`, `process.log`, `export.log`). A new file starts each midnight; the newest `logging.keep_days` dated files of each are kept.
