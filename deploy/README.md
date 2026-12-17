# Deploy (LXC and Windows)

Units: `deploy/systemd/manga-pipeline-{intake,process,export,junk-review,watch,official-copies}.{service,timer}` (SPEC "Parts"; `watch`: SPEC "Needs human"; `official-copies`: `scripts/queue_official_copies.py` weekly, SPEC "Source review"). They run `/opt/manga-pipeline/.venv/bin/python` and read `/etc/manga-pipeline/pipeline.env` (mode 600, root: the 3 secret keys, never in a session or log; never `ANTHROPIC_API_KEY`). Single-quote a value that holds `$`, a space or `#`, so systemd and the shell read it the same.

## Install

Python 3.13+ with pip 25.1+ (`--group`; the program is not packaged). Each machine installs exactly 1 `onnxruntime` build matching its `junk.ocr_device` (see `pyproject.toml` `[dependency-groups]`):

- LXC (Debian + NVIDIA CUDA, `junk.ocr_device: cuda`):

```bash
/opt/manga-pipeline/.venv/bin/python -m pip install --group runtime --group ocr-cuda
```

- Windows dev/worker machines (Celestia, Luna; DirectML, `junk.ocr_device: dml`):

```bash
python -m pip install --group dev
```

(`dev` includes `runtime`, `train`, and `onnxruntime-directml` on Windows; a Windows worker that needs no dev or training tools installs `--group runtime` and `onnxruntime-directml` instead. Retraining with `scripts/train_junk_ml.py` requires `--group train`, already included in `dev`.)

Link the units (1 command per line in the LXC shell):

```bash
systemctl link /opt/manga-pipeline/deploy/systemd/manga-pipeline-{intake,process,export,junk-review,watch,official-copies}.{service,timer}
```

```bash
systemctl daemon-reload
```

Start the timers (only at the plan's start step):

```bash
systemctl enable --now manga-pipeline-{intake,process,export,junk-review,watch,official-copies}.timer
```

Every unit starts its command with `--scheduled`: while the automation is paused (`state pause`) the run ends at once, doing nothing (SPEC "Parts"). A command run by hand never passes it, so it works during a pause.

On Celestia and Luna, the scheduled task `manga-pipeline process` runs every 10 minutes: the machine's Python with the arguments `-m manga_pipeline.cli --scheduled process`, the checkout as working directory, whether logged on or not, below-normal priority, `IgnoreNew`, a 4-hour limit.

A command by hand runs from the checkout (the program is not packaged) with the env file loaded in a subshell:

```bash
( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m manga_pipeline.cli status )
```

## Deploy or change a shared setting

1. `state pause` on any machine (by hand, as above, `state pause` in place of `status`): it pauses every timer's and task's run and returns once none is still running, printing how many it waits for each minute. Manual commands keep working. Timers and tasks stay enabled.
2. Pull and install on all 3 machines (using each machine's install groups above); `systemctl daemon-reload` on the LXC; edit the configs right after the pull, with `python -m scripts.set_config KEY=VALUE ...` from the checkout (a key the program dropped removed in the same call, `--remove KEY`) (`python -m scripts.set_config workflow.attempt_limit=5`; on the LXC, with the env file loaded as for the other hand commands: `( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m scripts.set_config workflow.attempt_limit=5 )`): a scheduled run started between the 2 fails its config check (exit 2) and does nothing. A run started mid-pull may fail on import (exit 1), touching nothing. On Windows, a `pip install` that fails on a file in use is run again.
3. `state version --yes` on Celestia only.
4. `state resume`. Timers and tasks stopped on purpose before the deploy (junk review, say) stay as they were.
5. Each machine's next `process` checks the version (exit 4 before any work if it differs).
6. Run `watch` by hand: it must exit 0 (a config or schema every command refuses is reported by nothing else); `status` shows no pause.

A machine-local setting (SPEC "Config") changes on its own machine with `scripts/set_config.py`, without a pause or `state version`.

## Junk review smoke test

Before or at a deploy that changes junk review (prompt, candidate sheets, review runner, or junk CLI), run 1 real review against synthetic chapters on Celestia (requires the local test PostgreSQL server with role `mp_test`, and `junk.claude_path` / `junk.claude_token`; touches neither the live database nor the live share):

```bash
python -m scripts.review_smoke
```

Pass `--config PATH` to use another config file. Exit codes: 0 passed, 1 failed (retries once from scratch on a verdict miss), 2 config cannot start Claude.

## ML bundle and embedding backfill

Versioned ML bundles live under `<paths.ml_models>/<model_id>/` on the share (`manifest.json`, CLIP ONNX, LightGBM head ONNX, and the text model `.npz`; SPEC "Junk decisions"). Retraining runs read-only with `--group train`:

```bash
python -m scripts.train_junk_ml --out <paths.ml_models>/<model_id>
```

Before switching the fleet to a new `junk.ml_model` (or after `junk restore`), populate `junk_decision_embedding` for active non-ML `decided/` images. The backfill script is fill-only and idempotent (`ON CONFLICT DO NOTHING`), safe to run alongside workers or resume after interruption:

```bash
python -m scripts.backfill_junk_embeddings --set junk.ml_model=<model_id>
```

Flags: `--config PATH`, `--set KEY=VALUE`, `--batch-size N` (images per read and commit, each embedded alone; default 64), `--threads N` (default 0 = all CPU cores), `--workers N` (default 12). When a retrained head reuses the same `clip_sha256`, existing bank rows are kept and only missing decisions are embedded.

Then roll out `junk.ml_model` (and `junk.ml_auto_junk`) as a shared setting across all 3 machines (`state pause`, `scripts/set_config.py`, `state version --yes` on Celestia, `state resume`, `watch`).

## Retire a machine or part owner

After permanently removing a worker machine (or retiring an owner name), remove its 5 run-record keys (`last_start`, `last_end`, `last_result`, `last_success`, `first_start`) from `meta` so `watch` stops reporting it as stalled:

```bash
python -m manga_pipeline.cli state retire-owner process@old-host --yes
```

Takes no lock. Refuses with exit 2 if the owner has no run records, currently holds a run lock, still holds active chapter claims, or is `junk-review` with an open review.

## Back up and restore

Proxmox backs up the database's LXC daily. Restoring the LXC rolls back the database without rolling back the share, so after an LXC restore pause automation (`state pause`), run `state doctor`, and expect drift for files published after the backup. `junk backup` remains separate for portable junk knowledge.

`junk backup DIR` (no lock, any time) writes the decisions with their history, the acts, the sightings and the watermarks into a new `junk-<time>` folder in DIR; `junk_decision_embedding` is excluded. A new database regains them with `junk restore DIR/junk-<time>`, run first, before any part (a part's baseline fills the decisions, and restore needs every junk table empty), by the program that wrote the backup or a later one (each table must have the backup's columns; a later program's steps that rewrite junk rows do not reach the restored rows):

```bash
( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m manga_pipeline.cli junk restore /backups/junk-20261125-120000 )
```

If `junk.ml_model` is set, run `scripts/backfill_junk_embeddings.py` right after `junk restore` (before resuming `process`): with fewer than 1,000 rows in `junk_decision_embedding`, `process` treats the ML model as `Unreachable` and skips the `junk` stage (for chapters with an ML-eligible pick to score) until backfill (recommended first) or the next `junk review` fills `junk_decision_embedding`:

```bash
( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m scripts.backfill_junk_embeddings )
```
