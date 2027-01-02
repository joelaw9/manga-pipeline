"""Legacy `info.json` constants for `decided/` folders (SPEC "Junk decisions").

Shared by `scripts/train_junk_ml.py` and `scripts/human_review/score.py`:
- `ZONES`: `position.where` word -> `(zone, page_end)`.
- `KIND_MAP`: legacy `kind` -> v3 `unit_kind` (omits `"probe"`, which training keeps ineligible and UI maps to `block`).
- `REWRITE_SOURCES`: `decision.command` values written by rewrite actions.
"""

ZONES: dict[str, tuple[str, str | None]] = {  # word -> zone, page_end
    "first": ("first", None),
    "head": ("first", None),
    "last": ("last", None),
    "tail": ("last", None),
    "top": ("body", "top"),
    "bottom": ("body", "bottom"),
    "body": ("body", None),
}

KIND_MAP: dict[str, str] = {
    "block": "block",
    "piece": "block",
    "page": "leaf",
    "band": "page_end",
}

REWRITE_SOURCES: tuple[str, ...] = ("rewrite crop-page", "rewrite remove-pages", "rewrite cut-strip")
