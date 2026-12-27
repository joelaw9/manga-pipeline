"""The zone words of a legacy `info.json` in the `decided/` folders (SPEC "Junk decisions"): its `position.where`."""

ZONES: dict[str, tuple[str, str | None]] = {  # word -> zone, page_end
    "first": ("first", None),
    "head": ("first", None),
    "last": ("last", None),
    "tail": ("last", None),
    "top": ("body", "top"),
    "bottom": ("body", "bottom"),
    "body": ("body", None),
}
