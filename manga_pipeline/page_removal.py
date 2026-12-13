"""`rewrite remove-pages` (SPEC "Retroactive updates", page removal): named pages taken out of a published file.

A person names pages of a pipeline or bulk file of a page-layout series (from 0, the library file's archive order).
The database checks first; then the library file is read (the pages, its ComicInfo.xml) and Kavita's entry for it;
then the copy without those pages is written to staging (`rewrite.copy_replacing`: every other member byte for byte,
its Page entries renumbered, PageCount set) and queued on the file's row in 1 transaction that checks the file again,
as a restore is queued (`restore`). `rewrite.finish` swaps it in and `rewrite._settle` records it as a replace, so
`rewrite restore` puts the pages back. With `--decide`, each named page is judged as the junk stage judges an edge
page (`_judge`) and new series-scoped `page` junk decisions are written under 1 junk act in the queuing transaction.
`--dry-run` (`preview`) writes the named pages and their neighbours as PNG (with `--decide`, also prints judgements).
"""

import contextlib
import json
import logging
import math
import shutil
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple

from manga_pipeline import archive, comicinfo, config, db, errors, images, rewrite, rewrite_covers, strip, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.db import sql
from manga_pipeline.junk import band_cut, cut, frames, page_units, store

log = logging.getLogger(__name__)

ORIGINS = ("pipeline", "bulk")  # an adopted file (origin library) is replaced by its conversion
SOURCE = "rewrite remove-pages"  # junk_decision.source written by --decide
# What a replace or rewrite settled between the command's reads changes (a store-mode rewrite may keep the size)
UNCHANGED = (
    "library_path",
    "size",
    "comicinfo_volume",
    "comicinfo_title",
    "cover_state",
    "unedited",
    "previous",
)

type VerdictKind = Literal["new", "decided", "same_key", "no_key", "refused"]


class PageKeys(NamedTuple):
    """A named library page's keys as the junk stage reads them: index, member name, page key and frame key."""

    page: int
    name: str
    sig: str | None
    frame: str | None


class Verdict(NamedTuple):
    """How `--decide` judges 1 named library page (`_judge`).

    kind: "new" (writes a human page junk row; `retire_ml` names any exact-key own-series ml row to retire),
    "decided" (already decided by own-series non-ml junk row `deciding`), "same_key" (covered by an earlier named
    page's proposed row in the same run), "no_key" (uniform or unsignable), or "refused" (kept by `deciding`).
    deciding: the pre-layering `page_units.page_decision` row on this page, or None.
    """

    page: int
    name: str
    kind: VerdictKind
    key: str | None
    deciding: db.Row | None
    retire_ml: int | None


class _Plan(NamedTuple):
    """What the library file says of a removal: its page names, the removed ones, the new ComicInfo.xml and keys."""

    pages: list[str]
    removed: list[str]
    xml: bytes
    keys: list[PageKeys]


def run(ctx: workflow.Context, file_id: int, pages: Sequence[int], *, decide: bool = False) -> list[str]:
    """Queue the removal of pages from a published file; return the output lines.

    With `decide=True`, judges the named pages as the junk stage judges edge pages (`_judge`), pre-checks before Kavita
    and staging copy, re-judges inside the queuing transaction, and writes new series-scoped `page` junk decisions in 1
    junk act (retiring any exact-key own-series `ml` row). workflow.Refused at export.retention_days 0;
    errors.CommandError with why when not queued; Unreachable from the share or Kavita stops it with nothing queued.
    """
    if ctx.cfg["export"]["retention_days"] == 0:
        msg = "export.retention_days is 0: the version a removal replaces would not be kept"
        raise workflow.Refused(msg)
    cfg, conn = ctx.cfg, ctx.conn
    first = _checked(cfg, conn, file_id)
    series_key = _series_key(first) if decide else ""
    source = config.to_local(cfg, first["library_path"])
    with workflow.share_errors():
        plan = _plan(source, pages, read_keys=decide)
    if decide:
        _check_refused(_judge(store.index(conn), series_key, plan.keys), series_key)
    seen = _listed(ctx, first, source)
    if seen["pages"] != len(plan.pages):
        msg = f"Kavita lists {seen['pages']} pages, the library file holds {len(plan.pages)}: let Kavita read it first"
        raise errors.CommandError(msg)
    staged = config.abs_path(cfg["paths"]["staging"]) / f"remove-{file_id}-{uuid.uuid4().hex}.cbz"
    removed = sorted(pages)
    edges: set[int] = set()
    act: int | None = None
    verdicts: list[Verdict] = []
    written_ids: dict[int, int] = {}
    try:
        with workflow.share_errors():
            size = rewrite.copy_replacing(source, staged, archive.COMICINFO, plan.xml, omit=set(plan.removed))
        with db.transaction(conn):
            now = _rechecked(cfg, conn, first)
            if decide:
                series_key = _series_key(now)
                verdicts = _judge(store.index(conn), series_key, plan.keys)
                _check_refused(verdicts, series_key)
                edges = edge_pages(plan.pages, now)
            decided = sum(1 for v in verdicts if v.kind in ("new", "decided", "same_key") and v.page in edges)
            new_cover = 0 in removed or any(archive.is_cover_name(n) for n in plan.removed)
            read = seen["pages_read"]
            rewrite.queue_pending(
                conn,
                now["id"],
                rewrite.Pending(
                    path=now["library_path"],
                    staged=config.to_stored(cfg, staged),
                    size=size,
                    volume=now["comicinfo_volume"],
                    volume_source=now["volume_source"],
                    cover=None,
                    pages_read=read,
                    old_pages=seen["pages"],
                    new_pages=len(plan.pages) - len(removed),
                    page_shift=-sum(1 for p in removed if p < read),
                    kavita_modified=seen["modified"],
                    carry_cover=new_cover,
                    copy=None,
                    title=now["comicinfo_title"],
                    unedited=None if now["unedited"] is None else json.dumps(now["unedited"]),
                    removed=removed,
                    junk=float(decided) if decided else None,
                ),
            )
            if decide:
                act, written_ids = _write_decisions(conn, series_key, verdicts, _command_text(file_id, pages))
    except BaseException:
        with contextlib.suppress(OSError):  # a share that dropped: the orphan goes at clean_staging's 24 h
            staged.unlink(missing_ok=True)
        raise
    log.info("remove-pages: %s: pages %s queued for removal", first["library_path"], removed)
    lines = [f"file {file_id}: removing {len(removed)} page(s): {', '.join(plan.removed)}"]
    if decide:
        lines.extend(
            _format_verdict(v, series_key, written_id=written_ids.get(v.page), edge=v.page in edges) for v in verdicts
        )
        if act is not None:
            lines.append(f"junk act {act}: undo it with junk undo {act}")
    return lines


def preview(
    cfg: config.Config, conn: db.Connection, file_id: int, pages: Sequence[int], *, decide: bool = False
) -> list[str]:
    """Write each named page and its neighbours as PNG under <paths.scratch>/remove-pages/<file id>/; return the lines.

    1 line per page written: its index, member name and PNG path, a named page marked `*`. With `decide=True`, appends
    1 judgement line per named page, keeps that would refuse it included. Queues nothing and writes no decision.
    """
    file = _checked(cfg, conn, file_id)
    series_key = _series_key(file) if decide else ""
    source = config.to_local(cfg, file["library_path"])
    out = config.abs_path(cfg["paths"]["scratch"]) / "remove-pages" / str(file_id)
    with workflow.share_errors():  # the share's reads; the PNGs go to the local scratch folder
        plan = _plan(source, pages, read_keys=decide)
        shown = sorted({i for p in pages for i in (p - 1, p, p + 1) if 0 <= i < len(plan.pages)})
        with zipfile.ZipFile(source) as z:
            data = {i: z.read(plan.pages[i]) for i in shown}
    shutil.rmtree(out, ignore_errors=True)  # an earlier preview's pages go once these are known good
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i in shown:
        png = out / f"{i:04d}.png"
        images.save_png(images.open_image(data[i])[0], png)
        lines.append(f"{'*' if i in pages else ' '} {i} {plan.pages[i]} {png}")
    if decide:
        edges = edge_pages(plan.pages, file)
        verdicts = _judge(store.index(conn), series_key, plan.keys)
        lines.extend(_format_verdict(v, series_key, edge=v.page in edges) for v in verdicts)
    return lines


def edge_pages(pages: Sequence[str], file: db.Row) -> set[int]:
    """Return archive indexes guaranteed to be edge pages of `file`'s original download.

    Reshaped files have no edge units in `page_units.scan`, and a file without `pages_in` that already has a
    `previous` version may have lost pages to an earlier removal not reflected in `junk`; both return an empty set.
    Otherwise, non-cover pages (`content_indexes`) narrowed by `shift` prior drops (`pages_in - len(content)`, else
    `ceil(junk)` when known): first `END_HEAD - shift` and last `END_TAIL - shift` content pages.
    """
    if file["reshaped"] or (file["pages_in"] is None and file["previous"] is not None):
        return set()
    content = strip.content_indexes(pages)
    n = len(content)
    if file["pages_in"] is not None:
        shift = max(0, file["pages_in"] - n)
    else:
        shift = max(0, math.ceil(file["junk"])) if file["junk"] is not None else 0
    head = max(0, strip.END_HEAD - shift)
    tail = max(0, strip.END_TAIL - shift)
    return {content[i] for i in (*range(min(head, n)), *range(max(0, n - tail), n))}


def page_keys(page: int, name: str, data: bytes) -> PageKeys:
    """Return a library page's whole-page key and frame key as the junk stage reads them."""
    im = images.open_flat(data)[0].convert("RGB")
    sig = images.junk_key(im)
    if sig is None:
        return PageKeys(page, name, None, None)
    f = frames.frame(im)
    return PageKeys(page, name, sig, frames.key_text(f) if frames.has_content(f) else None)


def _decide_unit(decisions: store.Decisions) -> store.DecideUnit:
    """Adapt a series' Decisions to page_units.page_decision's (kind, key text) callback."""

    def decide(kind: str, text: str) -> db.Row | None:
        return decisions.decide(kind, store.parse_key(kind, text))

    return decide


def _proposed_row(series_key: str, key: str, row_id: int) -> store.Keyed:
    """Return a synthetic active human page-junk row for layering in _judge (negative id: never a stored id)."""
    row = db.row(
        id=row_id,
        series_key=series_key,
        kind="page",
        key=key,
        verdict="junk",
        decider="human",
        decided_at=cut.NEW_ADDED,
        source=SOURCE,
        images=None,
        chain=None,
        credit=False,
        bundle=False,
        superseded_by=None,
        retired_by=None,
        written_by=None,
    )
    return row, store.parse_key("page", key)


def _ml_on_key(idx: store.Index, series_key: str, key: str) -> int | None:
    """Return the id of an active own-series `ml` page decision on the exact key text, or None."""
    return next(
        (
            r["id"]
            for r, _ in idx.ordered(series_key)
            if r["kind"] == "page" and r["decider"] == store.ML and r["key"] == key
        ),
        None,
    )


def _judge(idx: store.Index, series_key: str, pages: Sequence[PageKeys]) -> list[Verdict]:
    """Judge each named library page against today's decisions for `series_key` (pure over `idx`).

    Pre-layering `page_units.page_decision` runs first on each page (recorded on Verdict.deciding):
      - uniform or unsignable key -> no_key (removed, no decision)
      - keep (series page/frame, global page/frame, or agreement) -> refused
      - own-series non-`ml` junk -> decided
      - otherwise, checked against earlier named pages' proposed rows layered on `idx`:
        - covered by an earlier proposed row -> same_key (1 decision for both)
        - else -> new (layered for later pages; any active own-series `ml` page row on exact `key` listed to retire)
    """
    base = store.Decisions.of_rows(idx, series_key, [])
    base_decide = _decide_unit(base)
    proposed: list[store.Keyed] = []
    verdicts: list[Verdict] = []
    for p in pages:
        if p.sig is None or store.unsignable("page", p.sig):
            verdicts.append(Verdict(p.page, p.name, "no_key", None, None, None))
            continue
        unit: page_units.EdgeUnit = {"page": p.page, "sig": p.sig, "frame": p.frame}
        hit = page_units.page_decision(unit, base_decide)
        if hit is not None and hit["verdict"] == "keep":
            verdicts.append(Verdict(p.page, p.name, "refused", p.sig, hit, None))
            continue
        if hit is not None and hit["series_key"] == series_key and hit["decider"] not in (store.ML, store.AGREEMENT):
            verdicts.append(Verdict(p.page, p.name, "decided", p.sig, hit, None))
            continue
        if proposed:
            prev_hit = page_units.page_decision(unit, _decide_unit(store.Decisions.of_rows(idx, series_key, proposed)))
            if prev_hit is not None and prev_hit["id"] < 0:
                verdicts.append(Verdict(p.page, p.name, "same_key", p.sig, hit, None))
                continue
        proposed.append(_proposed_row(series_key, p.sig, -1 - len(proposed)))
        verdicts.append(Verdict(p.page, p.name, "new", p.sig, hit, _ml_on_key(idx, series_key, p.sig)))
    return verdicts


def _format_verdict(v: Verdict, series_key: str, *, written_id: int | None = None, edge: bool = True) -> str:
    """Format 1 per-page `--decide` verdict line (for `run`, refusal errors, and `--dry-run --decide`)."""
    prefix = f"page {v.page} ({v.name})"
    note = (
        " (not counted in this file's junk: not a guaranteed download edge page)"
        if not edge and v.kind in ("new", "decided", "same_key")
        else ""
    )
    if v.kind == "no_key":
        return f"{prefix}: uniform or unsignable (no key): removed with no decision"
    if v.kind == "same_key":
        return f"{prefix}: matches an earlier named page's decision in this run: no second decision{note}"
    if v.kind == "decided" and v.deciding is not None:
        return f"{prefix}: already decided by decision {v.deciding['id']} (junk): no new decision{note}"
    if v.kind == "refused" and v.deciding is not None:
        return f"{prefix}: kept: {store.covered_text(v.deciding, series_key)}"
    if written_id is not None:
        retired = f" (retired ml decision {v.retire_ml})" if v.retire_ml is not None else ""
        return f"{prefix}: recorded page junk decision {written_id}{retired}{note}"
    retiring = f" (retiring ml decision {v.retire_ml})" if v.retire_ml is not None else ""
    return f"{prefix}: would record a page junk decision{retiring}{note}"


def _check_refused(verdicts: Sequence[Verdict], series_key: str) -> None:
    """Raise errors.CommandError naming every keep-refused page when any verdict is refused."""
    refused = [v for v in verdicts if v.kind == "refused"]
    if refused:
        msg = "\n".join(_format_verdict(v, series_key) for v in refused)
        raise errors.CommandError(msg)


def _command_text(file_id: int, pages: Sequence[int]) -> str:
    """Return the junk_act.command text for a `rewrite remove-pages --decide` act."""
    return " ".join(["rewrite remove-pages", str(file_id), *map(str, pages), "--decide"])


def _write_decisions(
    conn: db.Connection, series_key: str, verdicts: Sequence[Verdict], command: str
) -> tuple[int | None, dict[int, int]]:
    """Write new page junk decisions and retire exact-key `ml` rows in 1 act; return (act or None, {page: id})."""
    new_verdicts = [v for v in verdicts if v.kind == "new" and v.key is not None]
    if not new_verdicts:
        return None, {}
    at = db.now(conn)
    act = store.new_act(conn, command, at)
    retire_ids = [v.retire_ml for v in new_verdicts if v.retire_ml is not None]
    store.retire(conn, retire_ids, act)
    rows: list[store.Decision] = [
        {
            "series_key": series_key,
            "kind": "page",
            "key": v.key,
            "verdict": "junk",
            "decider": "human",
            "decided_at": at,
            "source": SOURCE,
            "images": None,
        }
        for v in new_verdicts
        if v.key is not None
    ]
    ids = store.write(conn, rows, act)
    return act, {v.page: did for v, did in zip(new_verdicts, ids, strict=True)}


def _series_key(file: db.Row) -> str:
    """Return the file's series key, else raise errors.CommandError."""
    if not file["rules_key"]:
        msg = f"series {file['series_id_']} has no folder yet: it has no series key"
        raise errors.CommandError(msg)
    return store.series_key(db.row(id=file["series_id_"], rules_key=file["rules_key"]))


def _checked(cfg: config.Config, conn: db.Connection, file_id: int) -> db.Row:
    """Return the file's row with its series' fields once the database checks pass, else raise errors.CommandError."""
    file = conn.execute(
        sql.SQL("""SELECT f.*, s.id AS series_id_, s.rules_key, s.status AS series_status,
            s.kavita_series_id AS kid, {scope} AS in_scope, c.layout, {busy} AS busy
        FROM published_file f JOIN series s ON s.id = f.series_id
            LEFT JOIN series_conversion c ON c.series_id = f.series_id
        WHERE f.id = %(file)s""").format(scope=workflow.SCOPE, busy=rewrite.BUSY.format(p=sql.Identifier("f"))),
        {**workflow.scope_params(cfg), "file": file_id},
    ).fetchone()
    if file is None:
        msg = "no such published file"
        raise errors.CommandError(msg)
    why = _why(file)
    if why is not None:
        raise errors.CommandError(why)
    return file


def _rechecked(cfg: config.Config, conn: db.Connection, first: db.Row) -> db.Row:
    """Return the file's row read again inside the queuing transaction, checked as at first and unchanged since.

    A replace settled meanwhile leaves the file busy (its Kavita wait, rewrite.BUSY); the size is a backstop. The idle
    lock keeps series rename and state reset out meanwhile.
    """
    now = _checked(cfg, conn, first["id"])
    if any(now[c] != first[c] for c in UNCHANGED):
        msg = "changed since it was read (a rewrite settled meanwhile): name it again"
        raise errors.CommandError(msg)
    return now


def _why(file: db.Row) -> str | None:
    """Return why the file's pages cannot be removed now, from the database alone; None when they can."""
    return _file_why(file) or _series_why(file)


def _file_why(file: db.Row) -> str | None:
    """Return why the file itself stops a removal now, else None."""
    if file["state"] != "confirmed":
        return "not confirmed yet"
    if file["origin"] not in ORIGINS:
        return f"origin {file['origin']}: an adopted file is replaced by its conversion"
    if file["busy"]:
        return "busy with a change (an open chapter, a rewrite, join or copy, a Kavita wait or a cover refresh)"
    return None


def _series_why(file: db.Row) -> str | None:
    """Return why the file's series stops a removal now, else None."""
    if file["series_status"] != "ok" or not file["in_scope"]:
        return f"its series is {file['series_status']}" if file["in_scope"] else "its series is out of scope"
    if file["kid"] is None:
        return "its series is not in Kavita"
    if file["layout"] != "pages":
        return f"its series' layout is {file['layout']}, not pages: junk cut cuts strips"
    return None


def _plan(source: Path, pages: Sequence[int], *, read_keys: bool = False) -> _Plan:
    """Read the library file: page names, the removed ones, the ComicInfo.xml without them and (when asked) keys."""
    if not errors.exists(source):
        msg = f"its library file {source} is missing"
        raise errors.CommandError(msg)
    try:
        with zipfile.ZipFile(source) as z:
            names = archive.archive_pages(z.namelist())
            old = archive.read_comicinfo_zip(z)
            bad = _bad_pages(names, pages)
            if bad is not None:
                raise errors.CommandError(bad)
            if old is None:
                msg = f"its library file {source} holds no ComicInfo.xml"
                raise errors.CommandError(msg)
            ordered = sorted(pages)
            keys = _read_keys(z, names, ordered) if read_keys else []
    except archive.UNREADABLE as e:
        msg = f"its library file {source} cannot be read: {e}"
        raise errors.CommandError(msg) from e
    gone = set(ordered)
    try:
        fields = comicinfo.valid_fields(old)
        entries = renumbered(comicinfo.read_pages(old), gone)
        xml = comicinfo.build(fields | {"PageCount": str(len(names) - len(gone))}, entries)
    except comicinfo.UNPARSEABLE as e:
        msg = f"its ComicInfo.xml cannot be rebuilt: {e}"
        raise errors.CommandError(msg) from e
    return _Plan(names, [names[i] for i in ordered], xml, keys)


def _read_keys(z: zipfile.ZipFile, names: Sequence[str], ordered: Sequence[int]) -> list[PageKeys]:
    """Decode each named page in `ordered` and return its whole-page and frame keys; errors.CommandError on failure."""
    keys: list[PageKeys] = []
    for i in ordered:
        try:
            keys.append(page_keys(i, names[i], z.read(names[i])))
        except band_cut.DECODE_ERRORS as e:
            if errors.is_share_error(e):
                raise
            msg = f"page {i} ({names[i]}) cannot be decoded: {e}"
            raise errors.CommandError(msg) from e
    return keys


def _bad_pages(names: list[str], pages: Sequence[int]) -> str | None:
    """Return why the named pages cannot be removed from a file holding these page names; None when they can."""
    if not pages:
        return "no page named"
    if len(set(pages)) != len(pages):
        return f"a page named twice: {list(pages)}"
    outside = [p for p in pages if not 0 <= p < len(names)]
    if outside:
        return f"page(s) {outside} outside 0..{len(names) - 1}"
    covers = [p for p in pages if rewrite_covers.is_cover(names[p])]
    if covers:
        named = ", ".join(names[p] for p in covers)
        return f"page(s) {covers} are volume covers ({named}): covers are the cover rewrite's"
    if all(i in pages or rewrite_covers.is_cover(n) for i, n in enumerate(names)):
        return "no content page would remain"
    return None


def renumbered(entries: list[dict[str, str]], gone: set[int]) -> list[dict[str, str]]:
    """Return a file's Page entries without the removed pages' (gone), each later index less those removed before it.

    ValueError for an entry whose Image is not a page index.
    """
    out: list[dict[str, str]] = []
    for e in entries:
        index = int(e["Image"])
        if index in gone:
            continue
        out.append(e | {"Image": str(index - sum(1 for g in gone if g < index))})
    return out


def _listed(ctx: workflow.Context, file: db.Row, source: Path) -> kavita_client.SeriesFile:
    """Return Kavita's entry of the file, else raise errors.CommandError. Unreachable stops the command."""
    try:
        listing = ctx.kavita.series_files(file["kid"])
    except http.HttpError as e:
        msg = f"Kavita refused its series {file['kid']}: {e}"
        raise errors.CommandError(msg) from e
    seen = next((f for f in listing if f["path"] == source), None)
    if seen is None:
        msg = "Kavita does not list it"
        raise errors.CommandError(msg)
    return seen
