"""The calibration spread (SPEC "Calibration"): a series' groups fixed from a spread of its files.

3 of the series' files are picked spread over them (first, middle and last), each planned as convert plans it with no
junk edit, its AVIF pages its units; per group, 40 units shared among the 3 and probed, the fix rule (calibrate.choose)
applied to 20 or more, q80 under 20. The convert stage spreads a series at its first conversion (`due`);
scripts/calibrate_spread.py spreads series in bulk ahead of it.

A picked file that is missing (while the share is mounted), cannot be read, decoded, planned or rendered, gives no unit,
or is the first whose unit an encode tool fails on, is left out and the 3 are picked again over the rest; with fewer
than 3 files left there is no result. A share error raises Unreachable; a second encode tool failure, a scorer error or
an OSError with an errno (the machine's: scratch) raises as it is.
"""

import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future, wait
from dataclasses import dataclass, field
from pathlib import Path

from manga_pipeline import archive, config, db, edit, images, strip, workflow
from manga_pipeline.convert import calibrate, image, pages, plan, tools
from manga_pipeline.junk import canvas

PICKED = 3  # files picked per series
PAGES = 40  # sample pages per group, shared among them
WHY = "spread: "  # the why of every group a spread fixes
NO_EDIT: edit.Edit = edit.empty_edit()
# A file that cannot be read, decoded, planned or rendered: archive.UNREADABLE (plan.NeedsHuman and plan.EditError are
# ValueErrors), or an OSError with no errno (Pillow's for a broken image). An OSError with an errno is the machine's or
# the share's, never the file's (_file_fault): workflow.share_errors makes a share's Unreachable, any other raises.
UNREADABLE = (OSError, *archive.UNREADABLE)

# A series' files: its adopted files and the downloads of its open download chapters at junk or convert that name no
# published file, in number order (a file's numeric ComicInfo number, a chapter's number), unnumbered last, adopted
# files before chapters of 1 number.
FILES = """SELECT path FROM (
        SELECT library_path AS path, 0 AS rank, id,
            CASE WHEN comicinfo_number ~ '^[0-9]+(\\.[0-9]+)?$' THEN comicinfo_number::double precision END AS num
        FROM published_file WHERE series_id = %(series)s AND origin = 'library' AND state = 'confirmed'
        UNION ALL
        SELECT download_path, 1, id, number FROM chapter
        WHERE series_id = %(series)s AND kind = 'download' AND stage IN ('junk', 'convert') AND status <> 'done'
            AND published_file_id IS NULL AND download_path IS NOT NULL
    ) f
    ORDER BY num NULLS LAST, rank, id"""

type Units = dict[str, list[calibrate.Unit]]  # a file's units by group
type Guard = Callable[[db.Connection], None]  # run first in the write's transaction (the stage's claim check)


@dataclass(frozen=True)
class Bad:
    """A file left out, and why."""

    name: str
    why: str


@dataclass
class Result:
    """1 series' spread: {group: (q, why)}, the files picked (none: no result), the files left out."""

    groups: dict[str, tuple[int, str]] = field(default_factory=dict[str, tuple[int, str]])
    picked: list[str] = field(default_factory=list[str])
    left_out: list[Bad] = field(default_factory=list[Bad])


def files(cfg: config.Config, conn: db.Connection, series_id: int) -> list[Path]:
    """Return the series' files (FILES) this machine can open, as local paths."""
    rows = conn.execute(FILES, {"series": series_id}).fetchall()
    return [config.to_local(cfg, r["path"]) for r in rows if not workflow.unusable_here(r["path"])]


def due(stored: Mapping[str, calibrate.Group], n_files: int) -> bool:
    """Return whether a series is spread: no stored group fixed, no stored samples, and at least PICKED files."""
    return n_files >= PICKED and not any(g["fixed"] or g["samples"] for g in stored.values())


def spread(n: int, m: int = PICKED) -> list[int]:
    """Return the indexes of at most m of n items, spread evenly from the first to the last."""
    if n <= m:
        return list(range(n))
    if m == 1:
        return [0]
    return sorted({round(i * (n - 1) / (m - 1)) for i in range(m)})


def share[T](per: Sequence[Sequence[T]], total: int = PAGES) -> list[list[T]]:
    """Share total items among the lists, the shortest first, evenly spaced in each."""
    left, chosen = total, dict[int, list[T]]()
    order = sorted(range(len(per)), key=lambda k: len(per[k]))
    for i, k in enumerate(order):
        chosen[k] = calibrate.spaced(per[k], math.ceil(left / (len(order) - i)))
        left -= len(chosen[k])
    return [chosen[k] for k in range(len(per))]


def results[T](jobs: Sequence[Future[T]]) -> list[T]:
    """Return the jobs' results in order; on an error, cancel the queued ones, wait for the running ones, raise."""
    try:
        return [j.result() for j in jobs]
    except BaseException:
        wait([j for j in jobs if not j.cancel()])  # the running ones (a cancelled one is never waited for)
        raise


# ---------------------------------------------------------------- 1 file, in a page worker


@dataclass(frozen=True)
class _Read:
    """A file once read: its pages extracted into its folder, and measured."""

    files: list[Path]
    measured: list[images.MeasuredPage]


@dataclass(frozen=True)
class _Missing:
    """The picked file is not there: the file's or the share's, which the parent tells (share_present)."""

    error: str


def _file_fault(e: Exception) -> Exception:
    """Return e when it is the file's fault (UNREADABLE's rule); raise it when it is the machine's (an errno)."""
    if isinstance(e, OSError) and e.errno is not None:
        raise e
    return e


def _read(cbz: Path, x_dir: Path) -> _Read | _Missing | Bad:
    """Return the file read (extracted into x_dir and measured, 1 read), _Missing when it is not there, or why not.

    Runs in a page worker: its arguments and result cross a process boundary (no callable). A missing scratch path, or
    another OSError with an errno, raises as it is.
    """
    try:
        with workflow.share_errors():
            got, members, problems = pages.extract_members(cbz, x_dir)
            if problems:
                return Bad(cbz.name, f"cannot be extracted: {'; '.join(problems)}")
            return _Read(got, images.measure_pages(cbz, members=members))
    except FileNotFoundError as e:
        if e.filename is None or Path(os.fsdecode(e.filename)) != cbz:
            raise
        return _Missing(str(e))
    except UNREADABLE as e:
        return Bad(cbz.name, f"cannot be read: {_file_fault(e)}")


def _content_sizes(measured: Sequence[images.MeasuredPage]) -> list[strip.Size]:
    """Return the (w, h) of the file's content pages (strip.content_indexes: not cover-named)."""
    content = strip.content_indexes([p["name"] for p in measured])
    return [(measured[i]["width"], measured[i]["height"]) for i in content]


def _split(read: _Read, layout: plan.SeriesLayout) -> canvas.Split | None:
    """Return how junk would split a page file (canvas.split_of over its content pages), None for a strip file."""
    if layout.kind != "pages":
        return None
    content = strip.content_indexes([p["name"] for p in read.measured])
    return canvas.split_of(
        lambda k: images.open_flat(read.files[content[k]])[0], _content_sizes(read.measured), layout.page_aspect
    )


def _units(cbz: Path, read: _Read, x_dir: Path, layout: plan.SeriesLayout) -> Units | Bad:
    """Return the file's units by group (rendered when its plan renders), or why it has none to give.

    Planned as convert plans it with no junk edit; a page file split as junk would split it (canvas.split_of).
    """
    try:
        with workflow.share_errors():
            split = _split(read, layout)
            if split is None:
                ch_edit: edit.Edit = NO_EDIT
            elif split.kind == "restitched":
                content = strip.content_indexes([p["name"] for p in read.measured])
                cuts = strip.restitch_cuts(
                    [read.files[i] for i in content],
                    [(read.measured[i]["width"], read.measured[i]["height"]) for i in content],
                    [() for _ in content],
                )
                ch_edit = (
                    NO_EDIT
                    if cuts is None
                    else {
                        "version": 1,
                        "ops": [
                            {
                                "op": "divide",
                                "pages": len(cuts) - 1,
                                "cuts": cuts,
                                "cause": {"kind": "cleanup", "reason": "restitched"},
                            }
                        ],
                    }
                )
            else:
                ch_edit = {
                    "version": 1,
                    "ops": [
                        {
                            "op": "divide",
                            "pages": split.pages,
                            "cause": {
                                "kind": "cleanup",
                                "reason": "resliced" if split.kind == "resliced" else "stitched",
                            },
                        }
                    ],
                }
            routed = plan.routes(plan.build(cbz.name, read.measured, read.files, ch_edit, layout))
            rendered = image.render(routed, x_dir, _render_dir(x_dir)) if routed.render else []
            got = calibrate.units(routed, x_dir, rendered)
    except UNREADABLE as e:
        return Bad(cbz.name, f"cannot be planned: {_file_fault(e)}")
    return got if any(got.values()) else Bad(cbz.name, "no AVIF page")


def _render_dir(x_dir: Path) -> Path:
    """Return the folder a file's rendered pages go in, beside its extracted pages."""
    return x_dir.with_name(f"{x_dir.name}-render")


def _probe_dir(x_dir: Path) -> Path:
    """Return the folder a file's probe works in, beside its extracted pages."""
    return x_dir.with_name(f"{x_dir.name}-probe")


# ---------------------------------------------------------------- 1 series


@dataclass
class _Files:
    """The files a spread picks from: those not left out, and what is known of each so far."""

    all: list[Path]
    work: Path
    out: Result
    left: list[Path] = field(default_factory=list[Path])
    read: dict[Path, _Read] = field(default_factory=dict[Path, _Read])
    prepared: dict[Path, Units] = field(default_factory=dict[Path, Units])

    def __post_init__(self) -> None:
        """Start with every file left."""
        self.left = list(self.all)

    def folder(self, f: Path) -> Path:
        """Return the file's work folder: by its index among all the series' files (unique per file)."""
        return self.work / f"f{self.all.index(f)}"

    def leave_out(self, f: Path, bad: Bad) -> None:
        """Leave the file out: named in the result, its folders removed at once."""
        self.out.left_out.append(bad)
        self.left.remove(f)
        self.forget(f)

    def forget(self, f: Path) -> None:
        """Drop what is known of a file and remove its folders (left out, or no longer picked)."""
        self.read.pop(f, None)
        self.prepared.pop(f, None)
        for d in (self.folder(f), _render_dir(self.folder(f)), _probe_dir(self.folder(f))):
            shutil.rmtree(d, ignore_errors=True)


def _read_all(fs: _Files, to_read: Sequence[Path], pool: Executor, share_present: Callable[[], bool]) -> None:
    """Read the files in the page workers: each read kept, or left out (a missing one only while the share is mounted).

    share_present is asked here, in the parent: a callable cannot go to a page worker. Not mounted: Unreachable.
    """
    got_read = results([pool.submit(_read, f, fs.folder(f)) for f in to_read])
    for f, got in zip(to_read, got_read, strict=True):
        if isinstance(got, _Missing):
            with workflow.share_errors():
                present = share_present()
            if not present:
                raise workflow.Unreachable(workflow.SHARE, f"{f}: {got.error}")
            fs.leave_out(f, Bad(f.name, "missing"))
        elif isinstance(got, Bad):
            fs.leave_out(f, got)
        else:
            fs.read[f] = got


def _pick(
    fs: _Files, layout: plan.SeriesLayout | None, pool: Executor, share_present: Callable[[], bool]
) -> tuple[list[Path], plan.SeriesLayout] | None:
    """Return the 3 picked files, each with its units, and the layout; None when fewer than 3 files are left.

    layout: None for a page series with no stored aspect: the aspect is then computed once, from the first 3 picked
    files that read, and kept (the returned layout), so no file is planned under another aspect. share_present: as
    _read_all asks it.
    """
    while len(fs.left) >= PICKED:
        picked = [fs.left[i] for i in spread(len(fs.left))]
        _read_all(fs, [f for f in picked if f not in fs.read], pool, share_present)
        if any(f not in fs.read for f in picked):
            continue
        if layout is None:
            layout = plan.SeriesLayout(
                "pages", strip.page_aspect([_content_sizes(fs.read[f].measured) for f in picked])
            )
        to_plan = [f for f in picked if f not in fs.prepared]
        got_units = results([pool.submit(_units, f, fs.read[f], fs.folder(f), layout) for f in to_plan])
        for f, got in zip(to_plan, got_units, strict=True):
            if isinstance(got, Bad):
                fs.leave_out(f, got)
            else:
                fs.prepared[f] = got
        if all(f in fs.prepared for f in picked):
            return picked, layout
    return None


def _probe(
    encoder: image.Encoder,
    fs: _Files,
    picked: Sequence[Path],
    per_file: Sequence[Sequence[calibrate.Unit]],
    scores: dict[str, calibrate.Scores],
) -> tuple[Path, tools.ToolError] | None:
    """Probe the units of each picked file not probed yet (by sha1), 1 probe per file, into scores.

    1 probe per file: probe names its work files by the unit's stem, which repeats across files; its folder is removed
    when it ends. Returns the file and the error of the first file an encode tool fails on (its scores dropped), else
    None.
    """
    for f, file_units in zip(picked, per_file, strict=True):
        fresh = list({u["sha1"]: u for u in file_units if u["sha1"] not in scores}.values())
        if not fresh:
            continue
        work = _probe_dir(fs.folder(f))
        try:
            scores.update(calibrate.probe(encoder, fresh, work))
        except tools.ToolError as e:
            return f, e
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return None


def _decide(chosen: Sequence[Sequence[calibrate.Unit]], scores: Mapping[str, calibrate.Scores]) -> tuple[int, str]:
    """Return (q, why) of 1 group from its units shared among the picked files: q80 under 20, else the fix rule."""
    n = sum(len(c) for c in chosen)
    if n < calibrate.MIN_SAMPLES:
        return calibrate.CEILING, f"q{calibrate.CEILING}: {n} sample pages < {calibrate.MIN_SAMPLES}"
    samples: list[calibrate.NewSample] = [
        {
            "sha1": u["sha1"],
            "rendered": u["rendered"],
            "bytes_in": u["path"].stat().st_size,
            "scores": scores[u["sha1"]],
        }
        for c in chosen
        for u in c
    ]
    chose = calibrate.choose(samples)
    if chose is None:  # n >= MIN_SAMPLES: choose always decides
        msg = f"calibrate.choose left {n} samples undecided"
        raise AssertionError(msg)
    return chose


def calibrate_series(
    series_files: Sequence[Path],
    layout: plan.SeriesLayout,
    encoder: image.Encoder,
    work: Path,
    share_present: Callable[[], bool],
) -> Result:
    """Return 1 series' spread over its files (local CBZ paths in number order, `files`); writes only below work.

    layout: the series' stored layout (its page aspect None when unset). share_present: whether the share is mounted
    (preflight.share_present), asked when a file is missing. No groups (none picked) with fewer than 3 usable files.
    """
    out = Result()
    fs = _Files(list(series_files), work, out)
    known = layout if layout.kind == "strip" or layout.page_aspect is not None else None
    scores: dict[str, calibrate.Scores] = {}
    tool_failed = False
    while True:
        got = _pick(fs, known, encoder.pool, share_present)
        if got is None:
            return out
        picked, known = got
        chosen = {g: share([fs.prepared[f].get(g, []) for f in picked]) for g in plan.QUALITY_GROUPS}
        probed = [g for g in plan.QUALITY_GROUPS if sum(len(c) for c in chosen[g]) >= calibrate.MIN_SAMPLES]
        per_file = [[u for g in probed for u in chosen[g][k]] for k in range(len(picked))]
        failed = _probe(encoder, fs, picked, per_file, scores)
        if failed is None:
            out.picked = [f.name for f in picked]
            out.groups = {g: _decide(chosen[g], scores) for g in plan.QUALITY_GROUPS}
            return out
        f, e = failed
        if tool_failed:  # a second file an encode tool fails on: the tool's fault, not a file's
            raise e
        tool_failed = True
        fs.leave_out(f, Bad(f.name, f"encode failed: {e}"))


def write(conn: db.Connection, series_id: int, result: Result, guard: Guard) -> list[str]:
    """Write the series' groups (a record's left alone), fixed, why `spread: `, no samples, in 1 transaction.

    guard(conn) runs first in it. Returns a line per group written: its quality, why and the 3 files.
    """
    names = ", ".join(result.picked)
    lines: list[str] = []
    with db.transaction(conn):
        guard(conn)
        stored = calibrate.rows(conn, series_id)
        for group, (q, why) in result.groups.items():
            row = stored.get(group)
            if row is not None and row["origin"] == "record":
                continue
            conn.execute(
                """INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why, samples)
                VALUES (%s, %s, %s, 1, 'computed', %s, '[]')
                ON CONFLICT (series_id, grp) DO UPDATE SET q = excluded.q, fixed = 1, origin = 'computed',
                    why = excluded.why, samples = '[]'""",
                (series_id, group, q, f"{WHY}{why}; files {names}"),
            )
            lines.append(f"calibration: {group} fixed at q{q} by spread: {why}; files {names}")
    return lines
