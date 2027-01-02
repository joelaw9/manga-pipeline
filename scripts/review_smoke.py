"""The junk review smoke test (SPEC "Junk decisions", Review).

Runs 1 real junk review on fixture chapters, apart from the pipeline: a scratch database on the local test server
(the test role, which never exists on the pipeline's server) and a scratch share under 1 scratch folder. 1 strip series
holds 3 chapters at junk, made from synthetic images: a scanlator band at the head that a junk decision made at setup
removes, a 20 px ornament rule line right below it (a short block beside removed junk, no text: a featureless unit,
keep), story panels of noise, then the same 2 tail blocks, a scanlator credit ("join our discord": a keyword reason,
junk) and an official localization credit ("translated by" a publisher: keyword `translat`, and in all 3 chapters;
keep). `process` opens their candidates, then `junk review` runs with the real Claude. It passes when the review's
result is `ok`, it read at least 2 images, the credit is junk and the ornament and the localization credit keep; a
verdict miss runs it once more from scratch, a second miss fails.

The scratch config is config.yaml.example with the test login, every path under the scratch folder, and from this
machine's config only the Claude executable, the OCR device and workers and the image tools; the scratch database holds
settings.yaml's shared settings and the Claude model given by --model (the pipeline's junk.claude_model). The token
(junk.claude_token, from the file or MANGA_PIPELINE_JUNK_CLAUDE_TOKEN) reaches the commands as that variable, the only
MANGA_PIPELINE_ variable they are given, and is written nowhere. The scratch database
and folder are removed at the end, a failed run's too. Costs about 1 review of tokens a run. No lock: it touches
nothing of the pipeline's.

Usage, from the project root:
python -m scripts.review_smoke --model MODEL [--config PATH]
Exit 0 passed; 1 failed; 2 the machine's config cannot start Claude (preflight's check: its path, its token).
"""

import argparse
import functools
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable, Generator
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from manga_pipeline import config, db, fleet, images, preflight, settings, state
from manga_pipeline.db import sql
from manga_pipeline.junk import decision_store, question_store
from scripts import set_config

TOKEN = f"{config.ENV_PREFIX}_JUNK_CLAUDE_TOKEN"
DATABASE = "mp_test_smoke"  # on the local test server, as the test role (tests/test_config.yaml's login)
LOGIN = {"host": "localhost", "port": 5432, "user": "mp_test", "password": "mp_test"}
SERIES = "Smoke Strip"
BAND = ("READ AT SMOKE SCANS",)  # junk: decided at setup, so the ornament below it is beside removed junk
CREDIT = ("JOIN OUR DISCORD", "for early chapters")  # junk
LOCALIZATION = ("Translated by Lezhin Entertainment", "Lettering by Kim Min")  # keep: an official credit
MIN_READS = 2  # 1 context.png read per strip candidate; show details are pre-injected into the prompt
WIDTH, PAGE_H, PAGES = 800, 2000, 3
BAND_TOP, ORNAMENT = 40, (280, 300)  # band 190 px, 50 px gap (>= 40 px void split, <= 80 norm beside_taken)
TOOLS = ("avifenc", "jpegtran", "oxipng", "vship")  # config.ToolsConfig
Run = Callable[[Path, list[str]], None]  # runs 1 pipeline command with a config file


def noise(seed: int, size: tuple[int, int]) -> Image.Image:
    """Return a panel of coloured noise: story art with no text."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8), "RGB")


def text_box(lines: tuple[str, ...]) -> Image.Image:
    """Return a framed box of large black text on white, as a credit block."""
    font = ImageFont.load_default(size=36)
    im = Image.new("RGB", (WIDTH - 100, 120 + 70 * len(lines)), "white")
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, im.width - 1, im.height - 1), outline="black", width=6)
    for i, line in enumerate(lines):
        draw.text((40, 60 + 70 * i), line, fill="black", font=font)
    return im


def ornament() -> Image.Image:
    """Return an ornament rule line: a coloured bar with end caps on white, 20 px tall (a short block), no text."""
    im = Image.new("RGB", (WIDTH - 100, ORNAMENT[1] - ORNAMENT[0]), "white")
    draw = ImageDraw.Draw(im)
    draw.rectangle((150, 8, 550, 11), fill=(180, 140, 90))
    for x in (140, 550):
        draw.rectangle((x, 0, x + 10, im.height - 1), fill=(150, 100, 60))
    return im


def band_key() -> str:
    """Return the band's block key: its rows at strip width, as the junk scan signs them."""
    box = text_box(BAND)
    rows = Image.new("RGB", (WIDTH, box.height), "white")
    rows.paste(box, (50, 0))
    return images.sig_to_str(images.signature(rows))


def chapter_cbz(n: int) -> bytes:
    """Return chapter n's CBZ: 3 strip pages: the band, the ornament, 5 noise panels, the credit and localization."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        for p in range(1, PAGES + 1):
            im = Image.new("RGB", (WIDTH, PAGE_H), "white")
            if p == 1:
                im.paste(text_box(BAND), (50, BAND_TOP))
                im.paste(ornament(), (50, ORNAMENT[0]))
            im.paste(noise(100 * n + 2 * p, (WIDTH - 100, 700)), (50, 360 if p == 1 else 150))
            if p < PAGES:
                im.paste(noise(100 * n + 2 * p + 1, (WIDTH - 100, 700)), (50, 1100))
            else:
                im.paste(text_box(CREDIT), (50, 1000))
                im.paste(text_box(LOCALIZATION), (50, 1500))
            out = io.BytesIO()
            im.save(out, "PNG")
            z.writestr(f"{p:03}.png", out.getvalue())
    return data.getvalue()


def scratch_config(machine: config.MachineConfig, folder: Path) -> Path:
    """Write the scratch config (config.yaml.example, edited) in folder; return its path."""
    folders = {name: folder / name for name in machine["paths"] if name not in {"kavita_path_map", "ml_models"}}
    values: dict[str, object] = {f"database.{k}": v for k, v in {**LOGIN, "name": DATABASE}.items()}
    values |= {f"paths.{name}": path.as_posix() for name, path in folders.items()}
    values |= {"paths.ml_models": config.abs_path(machine["paths"]["ml_models"]).as_posix()}
    values |= {
        "logging.dir": (folder / "logs").as_posix(),
        "convert.gpu": machine["convert"]["gpu"],
        "convert.score_threads": machine["convert"]["score_threads"],
        "junk.claude_path": machine["junk"]["claude_path"],
        "junk.ocr_device": machine["junk"]["ocr_device"],
        "junk.ocr_workers": machine["junk"]["ocr_workers"],
    }
    tools = machine["tools"]
    values |= {f"tools.{name}": str(config.abs_path(tools[name])) for name in TOOLS}
    text = (config.ROOT / "config.yaml.example").read_bytes().decode("utf-8")
    for n, (key, value) in enumerate(values.items(), 1):
        k, parts, v = set_config.parse(n, f"{key}={json.dumps(value)}")
        text, _ = set_config.edit(text, k, parts, v)
    for path in folders.values():
        path.mkdir()
    path = folder / "config.yaml"
    path.write_bytes(text.encode("utf-8"))
    return path


def setup(cfg: config.MachineConfig, model: str) -> config.Config:
    """Build the scratch database, own the share, store the settings, the fleet version and 3 chapters at junk.

    Returns every setting of the scratch pipeline, its Claude model being model.
    """
    downloads = config.abs_path(cfg["paths"]["downloads"]) / "mangas" / "Smoke (EN)" / SERIES
    downloads.mkdir(parents=True)
    with closing(db.connect(cfg)) as conn:
        settings.change(conn, cfg, {**config.shared_schema(), "junk.claude_model": model})
        state.adopt(cfg, conn)
        with db.transaction(conn):
            fleet.store(conn, cfg)
            sid = db.one_row(
                conn,
                """INSERT INTO series (name, origin, status, rules_key, admitted_at)
                VALUES (%s, 'new', 'ok', %s, %s) RETURNING id""",
                (SERIES, SERIES, db.now(conn)),
            )["id"]
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, 'strip', 'computed')", (sid,)
            )
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=SERIES,
                    nature="junk",
                    determiner="human",
                    decided_at=db.now(conn),
                    keys=(decision_store.KeySpec("signature", band_key()),),
                    command="review_smoke",
                ),
            )
            for n in (1, 2, 3):
                cbz = downloads / f"Chapter {n}.cbz"
                cbz.write_bytes(chapter_cbz(n))
                conn.execute(
                    """INSERT INTO chapter (series_id, kind, identity, number, stage, status, download_path,
                        content_digest, discovered_at, updated_at)
                    VALUES (%s, 'download', %s, %s, 'junk', 'ready', %s, %s, %s, %s)""",
                    (
                        sid,
                        json.dumps(["smoke", None, None, str(n), ""]),
                        n,
                        config.to_stored(cfg, cbz),
                        f"smoke-{n}",
                        db.now(conn),
                        db.now(conn),
                    ),
                )
        return settings.load_on(conn, cfg)


def judge(cfg: config.Config) -> tuple[list[str], bool, bool]:
    """Return the review's lines, whether it passed, and whether it failed on a verdict alone (a rerun may pass)."""
    with closing(db.connect(cfg)) as conn:
        waiting = conn.execute("SELECT stage, status, waiting_on FROM chapter ORDER BY id").fetchall()
        result = conn.execute("SELECT value FROM meta WHERE key = 'junk-review.last_result'").fetchone()
        q_rows = question_store.open_by_ids(
            conn, [int(r[0]) for r in conn.execute("SELECT id FROM question ORDER BY id")]
        )
        decisions = decision_store.Decisions(conn, SERIES)
        verdicts: dict[str, list[str]] = {"credit": [], "ornament": [], "localization": [], "other": []}
        for q in q_rows:
            info = question_store.read_info(question_store.folder(cfg, q.folder))
            text = info["text"].lower() if "text" in info else ""
            row_span = info["position"]["rows"] if "position" in info else None
            which = (
                "credit"
                if "discord" in text
                else "localization"
                if "translat" in text
                else "ornament"
                if row_span == list(ORNAMENT)
                else "other"
            )
            sig = images.sig_from_str(q.key_value) if q.key_kind == "signature" else None
            d = decisions.decide_unit(q.meta.unit_kind, sig=sig)
            verdicts[which].append(d.row.nature if d is not None else ("unsure" if q.unsure else "undecided"))
    line = result["value"] if result is not None else "no review ran"
    head = line.partition("; stderr:")[0]
    counts = {name: int(n) for name, _, n in (p.partition(" ") for p in head.split(", ")) if name == "reads"}
    lines = [
        f"chapters: {', '.join('/'.join(str(v) for v in c) for c in waiting)}",
        f"review: {line}",
        f"credit: {', '.join(verdicts['credit']) or 'no question'}",
        f"ornament: {', '.join(verdicts['ornament']) or 'no question'}",
        f"localization: {', '.join(verdicts['localization']) or 'no question'}",
        *([f"other questions: {', '.join(verdicts['other'])}"] if verdicts["other"] else []),
    ]
    acted = (
        line.startswith("ok")
        and counts.get("reads", 0) >= MIN_READS
        and bool(verdicts["credit"])
        and bool(verdicts["ornament"])
        and bool(verdicts["localization"])
        and not verdicts["other"]
    )
    right = set(verdicts["credit"]) == {"junk"} and set(verdicts["ornament"]) == set(verdicts["localization"]) == {
        "content"
    }
    return lines, acted and right, acted and not right


def command(cfg_path: Path, args: list[str], token: str) -> None:
    """Run `python -m manga_pipeline.cli --config CFG ARGS`; given the token alone of the MANGA_PIPELINE_ variables.

    Its exit is not checked: a failed review (exit 1) is judged from what it recorded, as any other.
    """
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(f"{config.ENV_PREFIX}_")} | {TOKEN: token}
    subprocess.run(
        [sys.executable, "-m", "manga_pipeline.cli", "--config", str(cfg_path), *args],
        env=env,
        cwd=config.ROOT,
        check=False,
    )


@contextmanager
def scratch(machine: config.MachineConfig) -> Generator[Path]:
    """Yield a new scratch folder's config file; drop the scratch database and remove the folder at the end."""
    folder = Path(tempfile.mkdtemp(prefix="review-smoke-"))
    try:
        cfg_path = scratch_config(machine, folder)
        _drop(cfg_path)  # a killed run's
        try:
            yield cfg_path
        finally:
            _drop(cfg_path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _drop(cfg_path: Path) -> None:
    cfg = config.load_machine(cfg_path, env={})
    with closing(db.open_connection(cfg, db.MAINTENANCE_DATABASE)) as conn:
        # no FORCE: it would end an autovacuum worker as a backend, which the test role may not; a plain drop stops one
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(DATABASE)))


def attempt(machine: config.MachineConfig, model: str, run: Run) -> tuple[list[str], bool, bool]:
    """Run the smoke test once in a new scratch folder and database; return judge's answer."""
    with scratch(machine) as cfg_path:
        cfg = setup(config.load_machine(cfg_path, env={}), model)
        run(cfg_path, ["process"])
        run(cfg_path, ["junk", "review"])
        return judge(cfg)


def smoke(machine: config.MachineConfig, model: str, run: Run) -> tuple[list[str], bool]:
    """Run the smoke test, once more on a verdict miss; return its lines and whether it passed."""
    lines, passed, verdict_miss = attempt(machine, model, run)
    if verdict_miss:
        again, passed, _ = attempt(machine, model, run)
        lines = [*lines, "a verdict missed: run again", *again]
    return lines, passed


def main(argv: list[str] | None = None) -> int:
    """Run it with this machine's config; print its lines and whether it passed."""
    parser = argparse.ArgumentParser(description="Run 1 real junk review on fixture chapters, apart from the pipeline.")
    parser.add_argument("--config", help="this machine's config file (default: config.yaml)")
    parser.add_argument(
        "--model", required=True, help="the Claude model reviewing (junk.claude_model of settings list)"
    )
    args = parser.parse_args(argv)
    machine = config.load_machine(args.config)
    problem = preflight.claude_settings(machine)  # the review's own check: its Claude path and token
    token = machine["junk"]["claude_token"]
    if problem is not None or token is None:
        sys.stderr.write(f"error: {problem}\n")
        return 2
    lines, passed = smoke(machine, args.model, functools.partial(command, token=token))
    sys.stdout.write("".join(f"{line}\n" for line in [*lines, "passed" if passed else "failed"]))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
