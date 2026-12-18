"""`rewrite sweep` (SPEC "Retroactive updates"): sweep a series' published files and queue junk edits.

Runs `junk.sweep.open_sweep(..., SweepOptions(require_kavita=True))` to validate the series, its override layout,
and `--file` selection upfront, then streams per-file results lazily and queues each eligible junk-bearing file via:
- `page_removal.queue_from_sweep` (decided junk page drops only, excluding white ends; drops run before bands and
  blanks on files with both so those wait for the next sweep after export settles);
- `strip_cut.queue_from_sweep` (settled strip cut ranges with guaranteed-edge `matched_units` `pending_junk`; a strip
  file's blanks wait for the next sweep the same way);
- `page_crop.run_boxes` (exact `find_band` boxes and badge blanks on page files with no drop, blanks on strip files
  with no cut).

Reuses 1 lazy Kavita file listing (`kavita.series_files`) and 1 lazy `convert.encoder` across the run, caps total
in-flight rewrites (`rewrite.in_flight_count`) at `export.rewrites_open`, writes no new junk decisions, yields every
output line plus the total line, and raises `errors.CommandError` (exit 1) afterwards when any eligible file was
refused, unreadable, or had a kept-content problem.
"""

import contextlib
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from manga_pipeline import errors, page_crop, page_removal, rewrite, strip_cut, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.convert import image
from manga_pipeline.junk import sweep
from manga_pipeline.stages import convert


class _RunResources:
    """Lazy per-sweep Kavita file listing and shared `convert.encoder`."""

    def __init__(self, ctx: workflow.Context, series: sweep.SeriesInfo, kid: int, stack: contextlib.ExitStack) -> None:
        self.layout = series.layout
        self._ctx = ctx
        self._kid = kid
        self._stack = stack
        self._listing: dict[Path, kavita_client.SeriesFile] | str | None = None
        self._encoder: image.Encoder | None = None

    def listing(self) -> dict[Path, kavita_client.SeriesFile] | str:
        """Fetch Kavita's files for this series once; cache `HttpError` as text; propagate `Unreachable`."""
        if self._listing is None:
            try:
                self._listing = {f["path"]: f for f in self._ctx.kavita.series_files(self._kid)}
            except http.HttpError as e:
                self._listing = f"Kavita refused its series {self._kid}: {e}"
        return self._listing

    def encoder(self) -> image.Encoder:
        """Enter `convert.encoder(cfg)` once on first tool-format re-encode; closed when `stack` exits."""
        if self._encoder is None:
            self._encoder = self._stack.enter_context(convert.encoder(self._ctx.cfg))
        return self._encoder


@dataclass
class _Counts:
    queued: int = 0
    capped: int = 0
    refused: int = 0
    unreadable: int = 0
    problems: int = 0


def _queue_entry(
    ctx: workflow.Context,
    entry: sweep.SweepEntry,
    batch: page_removal.SweepBatch,
    layout: str,
) -> str:
    """Queue 1 eligible junk-bearing file via the matching edit module; return the queued status suffix."""
    if entry.drop_pages:
        page_removal.queue_from_sweep(ctx, entry.file.id, entry.drop_pages, batch)
        if entry.band_crops or entry.blanks:
            return "queued page removal (bands and blanks wait for next sweep after export)"
        return "queued"
    if entry.cut_ranges:
        strip_cut.queue_from_sweep(ctx, entry.file.id, entry.cut_ranges, entry.matched_units, batch)
        if entry.blanks:
            return "queued strip cut (blanks wait for next sweep after export)"
        return "queued"
    page_crop.run_boxes(ctx, entry.file.id, page_crop.BoxEdits(dict(entry.band_crops), entry.blanks, layout), batch)
    return "queued"


def _handle_junk_entry(
    ctx: workflow.Context,
    entry: sweep.SweepEntry,
    res: _RunResources,
    cap: int,
    counts: _Counts,
) -> str:
    """Check cap, lazily fetch Kavita listing, and queue 1 eligible junk-bearing file; return its output line."""
    base = sweep.format_entry(entry)
    if base is None:  # pragma: no cover - junk entries always format a non-empty line
        msg = f"file {entry.file.id}: missing formatted sweep line"
        raise RuntimeError(msg)
    if rewrite.in_flight_count(ctx.conn) >= cap:
        counts.capped += 1
        return f"{base} -> not queued: cap"
    listing = res.listing()
    if isinstance(listing, str):
        counts.refused += 1
        return f"{base} -> not queued: {listing}"
    batch = page_removal.SweepBatch(
        swept_row=entry.file.row,
        listing=listing,
        cap=cap,
        get_encoder=res.encoder,
    )
    try:
        suffix = _queue_entry(ctx, entry, batch, res.layout)
    except rewrite.CapReachedError:
        counts.capped += 1
        return f"{base} -> not queued: cap"
    except errors.CommandError as e:
        counts.refused += 1
        return f"{base} -> not queued: {e}"
    counts.queued += 1
    return f"{base} -> {suffix}"


def _process_entry(
    ctx: workflow.Context,
    entry: sweep.SweepEntry,
    res: _RunResources,
    cap: int,
    counts: _Counts,
) -> str | None:
    """Handle 1 `SweepEntry`, updating `counts` and returning its output line or `None` when clean."""
    if entry.unusable or entry.file.busy or entry.file.origin == "library":
        return sweep.format_entry(entry)
    if entry.unreadable is not None:
        counts.unreadable += 1
        return sweep.format_entry(entry)
    if entry.problem is not None:
        counts.problems += 1
        return sweep.format_entry(entry)
    if not (entry.drop_pages or entry.band_crops or entry.cut_ranges or entry.blanks):
        return None
    return _handle_junk_entry(ctx, entry, res, cap, counts)


def _stream(
    ctx: workflow.Context,
    series: sweep.SeriesInfo,
    entries: Generator[sweep.SweepEntry],
) -> Iterator[str]:
    """Stream per-file outcomes and the total line, then raise `CommandError` if any eligible file errored."""
    kid = series.kavita_series_id
    if kid is None:
        entries.close()
        msg = f"series {series.id} ({series.name}) is not in Kavita"
        raise workflow.Refused(msg)
    if not series.files:
        entries.close()
        yield f"files 0, queued 0, capped 0, refused 0, busy 0, adopted 0, unreadable 0, problems 0; {sweep.NOT_SWEPT}"
        return
    cap = ctx.cfg["export"]["rewrites_open"]
    busy = sum(1 for f in series.files if f.busy)
    adopted = sum(1 for f in series.files if f.origin == "library")
    counts = _Counts()
    with contextlib.closing(entries), contextlib.ExitStack() as stack:
        res = _RunResources(ctx, series, kid, stack)
        for entry in entries:
            line = _process_entry(ctx, entry, res, cap, counts)
            if line is not None:
                yield line
    yield (
        f"files {len(series.files)}, queued {counts.queued}, capped {counts.capped}, refused {counts.refused}, "
        f"busy {busy}, adopted {adopted}, unreadable {counts.unreadable}, problems {counts.problems}; {sweep.NOT_SWEPT}"
    )
    failed = counts.refused + counts.unreadable + counts.problems
    if failed > 0:
        msg = (
            f"{failed} file(s) not swept cleanly "
            f"({counts.refused} refused, {counts.unreadable} unreadable, {counts.problems} problem(s))"
        )
        raise errors.CommandError(msg)


def run(
    ctx: workflow.Context,
    series_id: int,
    file_ids: Sequence[int] | None = None,
) -> Iterator[str]:
    """Sweep a series' published files and queue junk edits, yielding each line and the total.

    Raises `workflow.Refused` (exit 2) upfront on `export.retention_days == 0`, invalid series/file selection,
    override-layout mismatch, or a series not in Kavita; raises `errors.CommandError` (exit 1) after yielding every
    line and the total line when any eligible file was refused, unreadable, or had a kept-content problem; propagates
    `errors.Unreachable` immediately, leaving earlier queued files intact.
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a sweep replaces would not be kept"
        raise workflow.Refused(msg)
    series, entries = sweep.open_sweep(ctx.cfg, ctx.conn, series_id, file_ids, sweep.SweepOptions(require_kavita=True))
    return _stream(ctx, series, entries)
