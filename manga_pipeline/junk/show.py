"""`junk show` (SPEC "Junk decisions", review): what a reviewer needs to decide 1 open question, as lines.

Its unit kind, series, reasons and OCR text; where its opening occurrence sits and the removed ranges its context shows;
the decisions its reason cites; the chapters waiting on it (with the rows of matching units where available); the
chapters it was seen in; its image paths. Read at call time: no state of its own. A list longer than 2 SHOWN items is
cut to its first and last SHOWN, with its total.
"""

from collections.abc import Sequence

from manga_pipeline import config, db
from manga_pipeline.junk import decision_store, question_store, scan_store

SHOWN = 5  # a list's first and last items shown
_ROW_PAIR_LEN = 2


def lines(
    cfg: config.Config,
    conn: db.Connection,
    row: question_store.QuestionRow,
    *,
    seen_removed: dict[tuple[int, tuple[str, ...]], int] | None = None,
) -> list[str]:
    """Return the lines `junk show` prints for open question `row`."""
    dest = question_store.folder(cfg, row.folder)
    raw_info = question_store.read_info(dest)
    if "unit_kind" not in raw_info:
        msg = f"{dest / 'info.json'}: expected QuestionInfo, got DecidedInfo"
        raise ValueError(msg)
    info = raw_info
    reasons = "; ".join(row.reasons) or "; ".join(info["reasons"]) or "-"
    rem = removed_lines(info)
    if seen_removed is not None and rem:
        rem_key = (int(info["position"]["chapter"]), tuple(rem))
        if (first_id := seen_removed.get(rem_key)) is not None:
            rem = [f"removed: same as question {first_id}"]
        else:
            seen_removed[rem_key] = row.id
    return [
        f"question {row.id}: {row.meta.unit_kind} of series {row.series_key}",
        f"why: {reasons}",
        f"text: {info['text'] or '-'}",
        position_line(info),
        *rem,
        *cited_lines(cfg, conn, info),
        waiting_line(conn, row),
        seen_line(conn, row),
        f"unit: {dest / 'unit.png'}",
        f"context: {dest / 'context.png'}",
    ]


def position_line(info: question_store.QuestionInfo) -> str:
    """Format where the opening occurrence sits (chapter, page, rows, optional box)."""
    pos = info["position"]
    parts = [f"chapter {pos['chapter']}", f"page {pos['page']}"]
    if pos["box"] is not None:
        parts.append("box " + ",".join(map(str, pos["box"])))
    if len(pos["rows"]) == _ROW_PAIR_LEN:
        parts.append(f"rows {pos['rows'][0]}:{pos['rows'][1]}")
    return "position: " + " ".join(parts)


def removed_lines(info: question_store.QuestionInfo) -> list[str]:
    """Return the removed ranges its context shows, labelled as its context labels them."""
    return [r["label"] for r in info["removed"]]


def cited_lines(cfg: config.Config, conn: db.Connection, info: question_store.QuestionInfo) -> list[str]:
    """Return each decision its reason cites: id, series, nature, determiner, kept images, and status."""
    out: list[str] = []
    for decision_id in info["cited"]:
        d = decision_store.get(conn, decision_id)
        if d is None:
            out.append(f"cited decision {decision_id}: not found")
            continue
        kept = question_store.kept_images(cfg, d.images)
        status = (
            f"retired by act {d.retired_by}; "
            if d.retired_by is not None
            else f"superseded by decision {d.superseded_by}; "
            if d.superseded_by is not None
            else ""
        )
        subj = f" ({d.subject})" if d.subject else ""
        out.append(
            f"cited decision {d.id} ({d.series_key}): {d.nature}{subj} by {d.determiner}; {status}images: {kept}"
        )
    return out


def waiting_line(conn: db.Connection, row: question_store.QuestionRow) -> str:
    """Return the open junk chapters waiting on `row` by id."""
    ids = question_store.waiting_chapters(conn, [row.id]).get(row.id, [])
    listed = shown(ids)
    items = [str(c) for c in listed]
    return f"waiting chapters {len(ids)}: {joined(items, len(ids))}"


def seen_line(conn: db.Connection, row: question_store.QuestionRow) -> str:
    """Return how many chapters of the series showed a matching unit in `sighting`, with their ids."""
    idx = scan_store.SightingIndex.from_db(conn, row.series_key)
    identities = idx.identities(row.key_kind, row.key_value)
    if not identities:
        return "seen in 0 chapters: none"
    held = dict(
        conn.execute(
            """SELECT ch.identity, max(ch.id) FROM chapter ch JOIN series s ON s.id = ch.series_id
            WHERE s.rules_key = %s AND ch.identity = ANY(%s) AND ch.download_path IS NOT NULL
            AND ch.content_digest IS NOT NULL GROUP BY ch.identity""",
            (row.series_key, sorted(identities)),
        ).fetchall()
    )
    ids = sorted(int(held[i]) for i in identities if i in held)
    none = len(identities) - len(ids)
    return f"seen in {len(identities)} chapters: {joined([str(i) for i in shown(ids)], len(ids))}" + (
        f"; {none} with no chapter" if none else ""
    )


def shown(items: Sequence[int]) -> list[int]:
    """Return all items, or its first and last SHOWN when it has more than 2 SHOWN."""
    return list(items) if len(items) <= 2 * SHOWN else [*items[:SHOWN], *items[-SHOWN:]]


def joined(items: Sequence[str], total: int) -> str:
    """Return a list's shown items joined, showing how many of `total` are left out between first and last."""
    if not items:
        return "none"
    if total == len(items):
        return ", ".join(items)
    return ", ".join([*items[:SHOWN], f"... {total - len(items)} more ...", *items[SHOWN:]])
