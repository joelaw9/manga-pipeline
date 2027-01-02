# Deploy (LXC and Windows)

Units: `deploy/systemd/manga-pipeline-{intake,process,export,junk-review,junk-resolve,watch,official-copies}.{service,timer}` (SPEC "Parts"; `watch`: SPEC "Needs human"; `official-copies`: `scripts/queue_official_copies.py` weekly, SPEC "Source review"), and the LXC's 1 long-running service, `manga-pipeline-review.service` (the human review tool, below). They run `/opt/manga-pipeline/.venv/bin/python` and read `/etc/manga-pipeline/pipeline.env` (mode 600, root: the secret keys, never in a session or log; never `ANTHROPIC_API_KEY`). Single-quote a value that holds `$`, a space or `#`, so systemd and the shell read it the same.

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
systemctl link /opt/manga-pipeline/deploy/systemd/manga-pipeline-{intake,process,export,junk-review,junk-resolve,watch,official-copies}.{service,timer}
```

```bash
systemctl daemon-reload
```

The human review tool's service is linked and started apart: see "Human review tool".

Start the timers (only at the plan's start step):

```bash
systemctl enable --now manga-pipeline-{intake,process,export,junk-review,junk-resolve,watch,official-copies}.timer
```

Every unit starts its command with `--scheduled`: while the automation is paused (`state pause`) the run ends at once, doing nothing (SPEC "Parts"). A command run by hand never passes it, so it works during a pause.

On Celestia and Luna, the scheduled task `manga-pipeline process` runs every 10 minutes: the machine's Python with the arguments `-m manga_pipeline.cli --scheduled process`, the checkout as working directory, whether logged on or not, below-normal priority, `IgnoreNew`, a 4-hour limit.

A command by hand runs from the checkout (the program is not packaged) with the env file loaded in a subshell:

```bash
( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m manga_pipeline.cli status )
```

`junk resolve` by hand also takes the unit's `--set` values, `--set junk.ocr_device=cpu --set convert.workers=4`: beside `process`, its OCR models do not fit the GPU, and each thread of its `junk cut` and `junk blank` checks holds a whole decoded page in the memory `process` shares.

## Deploy

1. On the LXC, `systemctl stop manga-pipeline-review` (the human review tool: it takes no lock, so `state pause` does not stop it). Then `state pause` on any machine (by hand, as above, `state pause` in place of `status`): it pauses every timer's and task's run and returns once none is still running, printing how many it waits for each minute. Manual commands keep working. Timers and tasks stay enabled.
2. Pull and install on all 3 machines (using each machine's install groups above); `systemctl daemon-reload` on the LXC; edit each machine's own settings right after the pull, with `python -m scripts.set_config KEY=VALUE ...` from the checkout (a key the program dropped removed in the same call, `--remove KEY`) (`python -m scripts.set_config convert.workers=5`; on the LXC, with the env file loaded as for the other hand commands: `( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m scripts.set_config convert.workers=5 )`): a scheduled run started between the 2 fails its config check (exit 2) and does nothing. A run started mid-pull may fail on import (exit 1), touching nothing. On Windows, a `pip install` that fails on a file in use is run again.
3. On Celestia only: when the new program reads a new shared setting, or a value changes with the deploy, `settings set KEY=VALUE ...` (a command that lacks one exits 4 naming it); then `state version --yes`.
4. `state resume`. Timers and tasks stopped on purpose before the deploy (junk review, say) stay as they were.
5. Each machine's next `process` checks the version (exit 4 before any work if it differs).
6. Run `watch` by hand: it must exit 0 (a config or schema every command refuses is reported by nothing else); `status` shows no pause.
7. On the LXC, `systemctl start manga-pipeline-review`.

A per-machine setting (SPEC "Config") changes on its own machine with `scripts/set_config.py`, without a pause or `state version`.

## Change a shared setting

On any machine, with no `state version` (SPEC "Config"):

```bash
python -m manga_pipeline.cli settings set export.rewrites_open=20
```

A running command keeps the values it started with, so 2 machines may work on different ones for up to `convert.run_budget_minutes` (plus the chapter in hand). For a setting that changes what is published (the `junk` lists, `junk.ml_model`, `junk.ml_auto_junk`, `junk.ml_audit_keep_every`, `junk.ml_audit_junk_every`), run `state pause` first and `state resume` after. The human review tool restarts by itself.

The database holds the only copy. Save the settings beside each `junk backup`:

```bash
python -m manga_pipeline.cli settings list > settings-backup.yaml
```

A new database gets them in this order: `junk restore` (or `state adopt` with no backup), `settings set --file settings-backup.yaml` (with no backup, `manga_pipeline/settings.yaml` with the library's own values), `state version --yes`.

## Human review tool

`manga-pipeline-review.service` runs `scripts/human_review/server.py` on the LXC, bound to `0.0.0.0:8765` for the LAN (`Type=simple`, `Restart=on-failure`, `Nice=10`). It takes no lock and is not paused by `state pause`: its writes are `junk` acts and the `reviewed` tag, which take none. Its Status tab can pause, stop and resume the automation (as `state pause`, `state pause --stop-runs` and `state resume`, without waiting) and queue rebuilds by file id (`rewrite rebuild` as a command, which takes its own checks); it still takes no lock. OCR and scoring run on the cpu, never the GPU `process` uses. When the database's fleet version, schema steps or shared settings change under it, its next act or refresh exits 1 and systemd starts the code on disk, with the settings now stored, 30 s later. It refuses to start (exit 2, retried every 30 s) bound beyond loopback with no `review.token` or one under 32 characters or with other than URL-safe characters, with an empty `--allow-host`, or while the database's fleet version is not its code's (`state version` not yet run), or when a shared setting changes while it starts.

`pipeline.env` holds 2 lines for it: `MANGA_PIPELINE_REVIEW_TOKEN=<token>` (a secret: make it with `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`, never in a session or log) and `REVIEW_ALLOW_HOST=<LXC IP>:8765` (the address a browser uses; the unit also serves `<hostname>:8765`, systemd's `%H`). A browser's Host must be one of those 2, case-blind (or `127.0.0.1:8765` / `localhost:8765`): a name with a DNS suffix (`<hostname>.lan`) is refused unless it is the one `REVIEW_ALLOW_HOST` names.

Install once, after the env lines:

```bash
systemctl link /opt/manga-pipeline/deploy/systemd/manga-pipeline-review.service
```

```bash
systemctl daemon-reload
```

```bash
systemctl enable --now manga-pipeline-review
```

Open `http://<LXC IP>:8765/?token=<token>` once per browser: it sets an `HttpOnly; SameSite=Strict` cookie (400 days) and redirects to `/`. Every other request without the cookie gets 401. Paste the link into the address bar or a bookmark: a link clicked on another site is refused (401 or 403: no strict cookie on a cross-site request) until it is opened from the address bar. Logs: `journalctl -u manga-pipeline-review` and `human-review.log` in `logging.dir`; no line holds a query string.

A batch link opens the Gallery on a list of decisions: `http://<LXC IP>:8765/#view=gallery&ids=101,102,103&title=Cut%20credits` (decision ids, comma separated, active or not; `title` optional, shown as text). Paste it into the address bar; a browser not yet signed in opens the token link first, whose redirect keeps the `#...` part. The page resolves the ids to their units once (`POST /api/units`) and shows only those units, 1 card per active decision (Individual mode, every review status, both controls disabled), with a header counting ids, units, cards shown, units with no active decision and ids not found; Clear returns to the whole Gallery. A link takes at most 20000 ids (`UNITS_MAX`; a 180 KB link): split a longer list. Nothing is stored.

Known limits: plain HTTP on the LAN, so the token and cookie are readable on the wire; the token link stays in the browser's history. A changed token takes effect at the next start (`systemctl restart manga-pipeline-review`) and every browser opens the new link.

## Junk review smoke test

Before or at a deploy that changes junk review (prompt, candidate sheets, review runner, or junk CLI), run 1 real review against synthetic chapters on Celestia (requires the local test PostgreSQL server with role `mp_test`, and `junk.claude_path` / `junk.claude_token`; touches neither the live database nor the live share):

```bash
python -m scripts.review_smoke --model MODEL
```

`MODEL` is the Claude model the review uses: `junk.claude_model` in `settings list`. Pass `--config PATH` to use another config file. Exit codes: 0 passed, 1 failed (retries once from scratch on a verdict miss), 2 config cannot start Claude.

## Primary OCR models

Primary OCR loads `PP-OCRv6_det_medium.onnx` and `PP-OCRv6_rec_medium.onnx` from `<paths.ml_models>/ocr/` on the shared NAS (1 copy shared by Celestia, Luna, and the LXC). Populate or verify it once from Celestia (and optionally `--check` on Luna and the LXC):

```bash
python -m scripts.fetch_ocr_models
```

```bash
python -m scripts.fetch_ocr_models --check
```

## ML bundle and embedding backfill

Versioned ML bundles live under `<paths.ml_models>/<model_id>/` on the share (`manifest.json`, CLIP ONNX, LightGBM head ONNX, and the text model `.npz`; SPEC "Junk decisions"). Retraining runs read-only with `--group train`:

```bash
python -m scripts.train_junk_ml --out <paths.ml_models>/<model_id>
```

Before switching the fleet to a new `junk.ml_model` (or after `junk restore`), populate `embedding` for active non-ML `decided/` images. The backfill script is fill-only and idempotent (`ON CONFLICT DO NOTHING`), safe to run alongside workers or resume after interruption:

```bash
python -m scripts.backfill_junk_embeddings --set junk.ml_model=<model_id>
```

Flags: `--config PATH`, `--set KEY=VALUE`, `--batch-size N` (images per read and commit, each embedded alone; default 64), `--threads N` (default 0 = all CPU cores), `--workers N` (default 12). When a retrained head reuses the same `clip_sha256`, existing bank rows are kept and only missing decisions are embedded.

Then switch the fleet, on any machine: `state pause`, `settings set junk.ml_model=<model_id>` (and `junk.ml_auto_junk`), `state resume`, `watch`.

## Retire a machine or part owner

After permanently removing a worker machine (or retiring an owner name), remove its 6 run-record keys (`last_start`, `last_end`, `last_result`, `last_success`, `first_start`, `last_heartbeat`) from `meta` so `watch` stops reporting it as stalled:

```bash
python -m manga_pipeline.cli state retire-owner process@old-host --yes
```

Takes no lock. Refuses with exit 2 if the owner has no run records, currently holds a run lock, still holds active chapter claims, or is `junk-review` with an open review.

## Back up and restore

Proxmox backs up the database's LXC daily. Restoring the LXC rolls back the database without rolling back the share, so after an LXC restore pause automation (`state pause`), run `state doctor`, and expect drift for files published after the backup. `junk backup` remains separate for portable junk knowledge.

`junk backup DIR` (no lock, any time) writes the decisions with their history, the acts, the sightings and the watermarks into a new `junk-<time>` folder in DIR; `embedding` is excluded. A new database regains them with `junk restore DIR/junk-<time>`, run first, before any part (a part's baseline fills the decisions, and restore needs every junk table empty), by the program that wrote the backup or a later one (each table must have the backup's columns; a later program's steps that rewrite junk rows do not reach the restored rows):

```bash
( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m manga_pipeline.cli junk restore /backups/junk-20261125-120000 )
```

Then give it its settings ("Change a shared setting"): `settings set --file settings-backup.yaml`.

If `junk.ml_model` is set, run `scripts/backfill_junk_embeddings.py` next (before resuming `process`): with fewer than 1,000 rows in `embedding`, `process` treats the ML model as `Unreachable` and skips the `junk` stage (for chapters with an ML-eligible pick to score) until backfill (recommended first) or the next `junk review` fills `embedding`:

```bash
( cd /opt/manga-pipeline && set -a && . /etc/manga-pipeline/pipeline.env && set +a && .venv/bin/python -m scripts.backfill_junk_embeddings )
```
