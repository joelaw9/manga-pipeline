"""Deterministic cross-series OCR-anchored stamp inpainting (SPEC "Junk decisions").

Matches 39 scanlator/aggregator stamp profiles from 2D `PP-OCRv6` boxes projected to native page coordinates,
building filled-pill masks, per-site shapes (`StampShape`), or sparse per-line dilated masks, ready for LaMa ONNX
inpainting.

Pill profiles scale padding, or their shape's outline and clearance, from anchor character width
(`cw = (ax1 - ax0) / max(1, len(norm))`) with an 8 px minimum LaMa clearance floor; `asura` turns its shape to the
logo's side, read from the native page, and takes a tighter one for its purple bar. An anchor touching an existing
overlay is painted already and skipped. A profile's banner lines join the address when they stand above it within
`BANNER_V_GAP`; a banner read whole has the wider caps `outcome.EXACT_MAX_W_FRAC` and `BANNER_MAX_AREA_FRAC`, one read
in part is refused.
`lua_text` has those caps too, and is refused when no companion line is read with it (`require_companion`); its mask
holds the letters alone (`dark_letters`), so the art between them stays. `shojoscans` sets `require_companion` too.
`thunder_opaque`, `manhuafast`, and `ezmanga` set `companion_identifies`: their bare addresses also appear on other
site marks (`convert/site_marks.py` for `thunder_opaque`, full-width banners/footers for `manhuafast` and `ezmanga`),
so an unpaired address is ignored rather than refused or listed in `lines`. `kaiscans_arrow` sets `companion_identifies`
ahead of `kaiscans` on the same anchor: when a bare, unused `READ AT` stands beside the address on the same page
(`_is_companion`) it claims the double-arrow shape, and otherwise it falls through to `kaiscans`.
All-or-nothing refusal per unit: refuses the entire unit if any other anchor splits across pages (including
<20% slivers via `canvas.box_to_pages(..., min_share=0.0)`), any padded or shaped stamp crosses onto a neighboring page
(the top of an anchor line whose profile sets `seam_rows` excepted), any non-stamp OCR line hits a junk keyword
(`ocr.text_hits(residual, 0, words)`), pure-junk domain, unsuppressed promo phrase, or residual stamp-site name
(`_RESIDUAL_STAMP_SITE`), any stamp overlaps a non-stamp
OCR box within `STORY_OCR_MARGIN` px, exceeds its profile's size/area cap, fails `outcome.infill_safety_for_size`, or
has drawn ink crossing its mask's edge on plain ground (`_ink_crosses_edge`).
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import auto_rules, canvas, ocr, outcome, propose, segment

DEDUP_IOU_MIN = 0.5
LINE_DILATE_PX = 8
MIN_PAD_PX = 8
STORY_OCR_MARGIN = 4
COMPANION_H_GAP = 0.5
COMPANION_V_GAP = 1.2
BANNER_V_GAP = 3.0
_COMPANION_CW_FACTOR = 2.0
_ASURA_ZONE_INNER_CW = 1.6
_ASURA_ZONE_OUTER_CW = 5.0
_ASURA_BAND_PAD_CW = 0.8
_ASURA_GRAD_THRESHOLD = 60.0
_ASURA_SIDE_RATIO = 2.5
_ASURA_MIN_ZONE_PX = 4
# The bar shows above and below the letters between these distances from the address's middle row, in character widths.
_ASURA_BAR_ROWS_CW = (1.15, 1.4)
_ASURA_BAR_SHARE_MIN = 0.35
# The bar's logo stands between these distances from the address's end.
_ASURA_BAR_LOGO_CW = (0.9, 3.0)
_ASURA_LOGO_SHARE_MIN = 0.1
# How far red and blue both stand above green in a purple pixel.
_ASURA_PURPLE = 20
MAX_STAMP_W_FRAC = 0.55
MAX_STAMP_H_FRAC = 0.25
MAX_STAMP_AREA_FRAC = 0.10
BANNER_MAX_AREA_FRAC = 0.18
_SEAM_PLAIN_MIN = 0.95
_LETTER_LUMA_MAX = 130
_LETTER_RIM_CW = 0.3  # a letter's light rim and its soft edge, in character widths
_LETTER_RIM_MIN_PX = 7
_LETTER_SLICES = 5
_LETTER_SHARE_MIN = 0.10  # of each slice of a text box: dark letters fill 0.15 or more
_YCR_COMPANION = re.compile(r"^[\W_]*you\s*can\s*read\s*the\s*chapter\s*on[\W_i1l!]*$", re.IGNORECASE)
_RESIDUAL_STAMP_SITE = re.compile(
    r"reset[\s-]?scan|[uj]toon|hivetoon|ezmanga|magustoon|magusmanga|manhuafast|zinmanga|nightsup"
    r"|scythescans|scythe\s*team|qimanga|qiscans|kaiscans|akaicomic|drakecomic",
    re.IGNORECASE,
)
_KAISCANS_ANCHOR = re.compile(
    r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>kaiscans)[.,:]?com[\W_]*$",
    re.IGNORECASE,
)


class StampShape(NamedTuple):
    """A site mark's outline in character widths: x from the site name's left end, y from the address box's middle row.

    `line_h` is the height of a level address box, `clear` the clearance around the outline, and `outline` the polygons
    painted together. `chars`: the address length the outline is drawn for, when the site has addresses of several
    lengths: the outline's points past its middle move with the address's end.
    """

    line_h: float
    clear: float
    outline: tuple[tuple[tuple[float, float], ...], ...]
    chars: int | None = None


def _ring(cx: float, cy: float, r: float) -> tuple[tuple[float, float], ...]:
    """Return a round logo as a polygon of 24 points."""
    return tuple((cx + r * math.cos(t * math.pi / 12), cy + r * math.sin(t * math.pi / 12)) for t in range(24))


@dataclass(frozen=True)
class StampProfile:
    """1 full-line-anchored OCR stamp profile and its native mask padding rules.

    `seam_rows` (line mode): below a page seam, on art the anchor's mask starts at this row of its page or lower so the
    infill has the page's own art above the stamp to join; when its clearance reaches into rows `0..seam_rows - 1` on
    plain ground (`_first_painted_row`), it is not held to `seam_rows` and starts at `max(0, ly0 - LINE_DILATE_PX)`.
    None refuses an anchor whose clearance crosses the seam.
    `shape` (pill mode): the site mark's own outline, painted instead of the padded box; `anchor` then names the group
    `site`, the site's name in the address.
    `asura_bar`: the logo stands at either end of the address, so the shape is drawn as it is, mirrored about the
    address from the site's name on, or both ways when the page does not tell. This one is drawn for a plate that is
    clearly the purple bar (`_asura_bar_side`), `shape` for any other (`_detect_asura_side`).
    `banner`: the other lines of the site's banner, their middle above the address's box. All of them are painted with
    it, or nothing is.
    `require_companion`: an address read without a companion line is refused: an unread line would stay on the page with
    its unit counted as clean.
    `companion_identifies`: the address alone is shared with another site mark or fallback profile (such as
    `convert/site_marks.py` or `kaiscans`); a box is treated as an anchor of this profile only when a companion line is
    also present (same-page `_is_companion` in `find_stamps`, another line in `might_contain_stamp`). An unpaired
    address falls through to later matching profiles in `PROFILES` and is ignored rather than refused or listed in
    `lines` only when no matching profile claims it.
    `dark_letters` (line mode): the letters are dark with a light rim, and only they are painted (`_letter_mask`).
    """

    name: str
    anchor: re.Pattern[str]
    companions: tuple[re.Pattern[str], ...]
    mode: Literal["pill", "lines"]
    pad_l: float = 0.0
    pad_r: float = 0.0
    pad_t: float = 0.0
    pad_b: float = 0.0
    shape: StampShape | None = None
    asura_bar: StampShape | None = None
    seam_rows: int | None = None
    banner: tuple[re.Pattern[str], ...] = ()
    require_companion: bool = False
    companion_identifies: bool = False
    dark_letters: bool = False
    companion_v_gap: float = COMPANION_V_GAP
    max_w_frac: float = MAX_STAMP_W_FRAC
    max_h_frac: float = MAX_STAMP_H_FRAC
    max_area_frac: float = MAX_STAMP_AREA_FRAC

    def __post_init__(self) -> None:
        """Reject profiles that set both `require_companion` and `companion_identifies`."""
        if self.require_companion and self.companion_identifies:
            msg = f"{self.name}: require_companion and companion_identifies are mutually exclusive"
            raise ValueError(msg)


PROFILES: tuple[StampProfile, ...] = (
    StampProfile(
        name="asura",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>asura)(?:(?:scans|comic)\.(?:com|net|gg|org)|\.gg)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="pill",
        # Holds both plates in use: a purple bar with a small logo, and a taller grey arrow with a large one.
        shape=StampShape(
            line_h=2.6,
            clear=0.5,
            chars=14,
            outline=(
                ((-4.9, 0), (-2.35, -2.4), (0.2, 0), (-2.35, 2.4)),
                ((-2.35, -1.95), (13.4, -1.95), (15, -1.5), (15.6, 0), (15, 1.5), (13.4, 1.95), (-2.35, 1.95)),
            ),
        ),
        asura_bar=StampShape(
            line_h=2.6,
            clear=0.5,
            chars=14,
            outline=(
                ((-3.4, 0), (-1.85, -1.7), (-0.3, 0), (-1.85, 1.7)),
                ((-1.85, -1.55), (14.9, -1.55), (14.9, 1.55), (-1.85, 1.55)),
            ),
        ),
    ),
    StampProfile(
        name="lua",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>luacomic)\.(?:net|com|org)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        shape=StampShape(
            line_h=3.2,
            clear=0.5,
            outline=(
                ((-5.1, 0), (-2.5, -2.5), (0.1, 0), (-2.5, 2.5)),
                ((-2.5, -1.9), (13, -1.9), (14.9, 0), (13, 1.8), (-2.5, 1.8)),
            ),
        ),
    ),
    StampProfile(
        name="luascans",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>luascans)\.(?:net|com|org)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        shape=StampShape(
            line_h=2.65,
            clear=0.5,
            outline=(
                _ring(-1.6, 0, 1.8),
                ((-1.6, -1.4), (11.5, -1.4), (13.8, 0), (11.5, 1.35), (-1.6, 1.35)),
            ),
        ),
    ),
    StampProfile(
        name="violet",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:w{3,4}\.)?(?P<site>violetscans)[.,:]?(?:org|com)[\W_]*$",
            re.IGNORECASE,
        ),
        # OCR reads the colon as a letter.
        companions=(re.compile(r"^read\s+(?:this\s+series\s+)?(?:only\s+)?at[:!.il1]?$", re.IGNORECASE),),
        mode="pill",
        shape=StampShape(
            line_h=1.9,
            clear=0.5,
            outline=(
                _ring(-4.3, -0.65, 3.4),
                ((-4, -2.75), (17, -2.75), (19.5, -0.6), (17, 1.55), (-4, 1.55)),
            ),
        ),
    ),
    StampProfile(
        name="madara",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>madarascans)\.com[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^read\s+(?:only\s+)?at:?$", re.IGNORECASE),),
        mode="pill",
        # Holds both plates in use, whose round logos stand 1 character width apart.
        shape=StampShape(
            line_h=1.5,
            clear=0.5,
            outline=(
                _ring(-4.15, -0.7, 4.1),
                _ring(-5.2, -0.45, 4.2),
                ((-4.15, -3.25), (15.3, -3.25), (17.2, -1.8), (17.2, 0.3), (15.3, 1.8), (-4.15, 1.8)),
            ),
        ),
    ),
    StampProfile(
        name="drake",
        anchor=re.compile(
            r"^[\W_]*(?:(?:read\s+at|at|website)\s*)?(?:https?://)?(?:www\.)?(?P<site>drakescans)[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(
            re.compile(r"^read\s+at:?$", re.IGNORECASE),
            re.compile(r"^to\s+support\s+us!?$", re.IGNORECASE),
        ),
        mode="pill",
        shape=StampShape(
            line_h=2.2,
            clear=0.3,
            outline=(
                (
                    (-3.7, -0.5),
                    (-2.1, -1.85),
                    (8.1, -1.85),
                    (8.7, -2.3),
                    (14.7, -2.3),
                    (14.7, 1),
                    (13.9, 1.7),
                    (-3.7, 1.7),
                ),
            ),
        ),
    ),
    StampProfile(
        name="likemanga",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?l[ij]kemanga[.,:\s]?(?:io|jo|ink)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="lines",
        seam_rows=4,
    ),
    StampProfile(
        name="mangastic",
        # OCR misreads or loses the dot.
        anchor=re.compile(
            r"^[\W_]*(?:read\s+at\s+)?(?:https?://)?(?:www\.)?mangastic9?[.,:]?(?:com|me|cc)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="lines",
    ),
    StampProfile(
        name="mangayy",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?mangayy[.,:]?(?:org|com)[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="lines",
    ),
    StampProfile(
        name="1stkissmanga",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?1stkissmanga[.,:]?(?:io|me|com)[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="lines",
    ),
    StampProfile(
        name="manhuaplus",
        anchor=re.compile(
            r"^[\W_]*(?:read\s+(?:first\s+)?at\s+)?(?:https?://)?(?:www\.)?manhuaplus[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+(?:first\s+)?at:?$", re.IGNORECASE),),
        mode="lines",
        # OCR loses spaces and adds marks between the words.
        banner=(
            re.compile(
                r"^[\W_]*if\W*you\W*enjoyed\W*this\W*series\W*and\W*want\W*a[\W_]*$",
                re.IGNORECASE,
            ),
            re.compile(r"^[\W_]*faster\W*release\W*please\W*read\W*on[\W_]*$", re.IGNORECASE),
        ),
    ),
    StampProfile(
        name="manhuaga",
        anchor=re.compile(
            r"^[\W_]*(?:read\s+at\s+)?(?:https?://)?(?:www\.)?manhuaga[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="lines",
    ),
    StampProfile(
        name="mgread",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?mgread[.,:]?(?:io|com)[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="lines",
    ),
    StampProfile(
        name="acloudmerge",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?acloudmerge[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(
            re.compile(r"^colamanga(?:\s*[.,]?\s*com?)?$", re.IGNORECASE),
            re.compile(r"^[.,]?\s?com$", re.IGNORECASE),
        ),
        mode="lines",
    ),
    StampProfile(
        name="artlapsa",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>artlapsa)[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=2.2,
            clear=0.3,
            outline=(_ring(-2, 0.12, 2.1), ((0, -1), (11.8, -1), (11.8, 0.9), (0, 0.9))),
        ),
    ),
    StampProfile(
        name="rinkocomics",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>rinkocomics)[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=3.35,
            clear=1.0,
            outline=(
                _ring(-3.8, 0.05, 2.95),
                ((-3.8, -2.9), (-1, -4.2), (-0.5, -4), (-0.5, 0), (-3, 0)),
                ((-3.8, -2.35), (15, -2.35), (16.3, -1.2), (16.3, 0.9), (15, 2.1), (-3.8, 2.1)),
            ),
        ),
    ),
    StampProfile(
        name="asmotoon",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?asmotoon[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        pad_l=2.2,
        pad_r=2.2,
        pad_t=1.6,
        pad_b=1.2,
    ),
    StampProfile(
        name="nightscans",
        anchor=re.compile(
            r"^[\W_]*(?:(?:read\s+at|from)[:\s]+)?(?:https?://)?(?:www\.)?"
            r"(?P<site>night(?:-?scans[.,:]?(?:org|com|net)|sup[.,:\s]?net))[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^read\s+at:?$", re.IGNORECASE),),
        mode="pill",
        # Holds every plate in use: arrows, pills, and a bar with `READ AT` above the address.
        shape=StampShape(
            line_h=2.4,
            clear=0.5,
            chars=14,
            outline=(
                _ring(-3.2, 0, 2.7),
                (
                    (-3.2, -2.6),
                    (-1.5, -2.6),
                    (0, -2.3),
                    (14.6, -2.3),
                    (16.5, -1.5),
                    (17.7, 0),
                    (16.5, 1.5),
                    (14.6, 1.75),
                    (-3.2, 1.75),
                ),
            ),
        ),
    ),
    StampProfile(
        name="bibimanga",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?bibimanga[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(re.compile(r"^bibimanga$", re.IGNORECASE),),
        mode="pill",
        pad_l=15.0,
        pad_r=1.8,
        pad_t=15.0,
        pad_b=6.5,
        companion_v_gap=1.8,
    ),
    StampProfile(
        name="valir",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?valirscans[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        pad_l=6.6,
        pad_r=4.3,
        pad_t=1.6,
        pad_b=1.8,
    ),
    StampProfile(
        name="vortex",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?vortexscans[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        pad_l=7.6,
        pad_r=4.2,
        pad_t=2.0,
        pad_b=1.7,
    ),
    StampProfile(
        name="sirenscans",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>sirenscans)[.,:\s]?(?:com|org)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=4.0,
            clear=0.5,
            outline=(
                _ring(-2.8, 0.0, 3.2),
                ((-2.8, -2.25), (13.6, -2.25), (15.5, 0.0), (13.6, 2.3), (-2.8, 2.3)),
            ),
        ),
    ),
    StampProfile(
        name="utoon",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?[uj]toon[.,:\s]?net[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        pad_l=4.5,
        pad_r=2.6,
        pad_t=1.3,
        pad_b=1.3,
    ),
    StampProfile(
        name="reset_scan",
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?reset[\s-]?scan[.,:\s]?(?:co|org)[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        pad_l=3.3,
        pad_r=1.0,
        pad_t=1.3,
        pad_b=1.3,
    ),
    StampProfile(
        name="hivetoon",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>hivetoon)[.,:\s]?(?:com|org|net)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=2.8,
            clear=0.5,
            outline=(
                _ring(-3.2, 0.0, 2.9),
                ((-3.2, -1.8), (13.0, -1.8), (15.6, 0.0), (13.0, 1.8), (-3.2, 1.8)),
            ),
        ),
    ),
    StampProfile(
        name="magustoon",
        # Pills never display `www.`; omitting it excludes yellow `WWW.` promo cards.
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?P<site>magustoon)[.,:\s]?(?:com|org)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=2.7,
            clear=0.45,
            outline=(
                _ring(-2.7, -0.1, 2.8),
                ((-2.7, -2.2), (13.6, -2.2), (15.0, -0.1), (13.6, 2.5), (-2.7, 2.5)),
            ),
        ),
    ),
    StampProfile(
        name="magusmanga",
        # Pills never display `www.`; omitting it excludes yellow `WWW.` promo cards.
        # Kept apart from `magustoon` because the 14-char address has narrower `cw`, scaling its hexagon wider.
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?P<site>magusmanga)[.,:]?com[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=2.75,
            clear=0.5,
            outline=(
                ((-6.5, 0), (-4.8, -2.9), (-1.6, -2.9), (-0.2, 0), (-1.6, 2.9), (-4.8, 2.9)),
                ((-1.6, -1.7), (14.1, -1.7), (15.8, 0), (14.1, 1.7), (-1.6, 1.7)),
            ),
        ),
    ),
    StampProfile(
        name="scythescans",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>scythescans)[.,:\s]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=2.4,
            clear=0.45,
            outline=(
                (
                    (-5.9, 2.6),
                    (-5.1, -2.3),
                    (-3.7, -3.2),
                    (-1.3, -2.6),
                    (-0.3, -1.5),
                    (-1.2, -1.2),
                    (-3.4, -1.6),
                    (-4.3, 2.6),
                ),
                ((-4.9, -1.55), (15.0, -1.55), (16.1, 0.0), (15.0, 1.55), (-4.9, 1.55)),
            ),
        ),
    ),
    StampProfile(
        name="manhuafast",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?manhuafast[.,:\s]?(?:net|com)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^[\W_]*read\s*first\s*at[\W_i1l!]*$", re.IGNORECASE),),
        mode="lines",
        companion_identifies=True,
    ),
    StampProfile(
        name="ezmanga",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>ezmanga)[.,:\s]?org[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(re.compile(r"^[\W_]*visit\s*our\s*website[\W_i1l!]*$", re.IGNORECASE),),
        mode="pill",
        companion_identifies=True,
        shape=StampShape(
            line_h=2.2,
            clear=0.4,
            outline=(
                ((-5.1, -0.7), (-2.6, -3.2), (-0.1, -0.7), (-2.6, 1.8)),
                ((-0.2, -1.1), (11.2, -1.1), (11.2, 1.1), (-0.2, 1.1)),
            ),
        ),
    ),
    StampProfile(
        name="zinmanga",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?zinmanga[.,:\s]?(?:net|com)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(),
        mode="pill",
        pad_l=0.9,
        pad_r=0.9,
        pad_t=0.5,
        pad_b=0.5,
    ),
    StampProfile(
        name="qi",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>qi(?:manga[.,:]?com|scans[.,:]?org))[\W_]*$",
            re.IGNORECASE,
        ),
        # OCR drops spaces or reads the colon as a letter.
        companions=(re.compile(r"^discover\s*more\s*chapters\s*on[:!.il1]?$", re.IGNORECASE),),
        mode="pill",
        shape=StampShape(
            line_h=3.0,
            clear=0.5,
            outline=(((-5.1, -1.8), (12.7, -1.8), (12.7, 1.8), (-5.1, 1.8)),),
        ),
    ),
    # Precedes `kaiscans`, so `READ AT` claims the double-arrow plate first.
    StampProfile(
        name="kaiscans_arrow",
        anchor=_KAISCANS_ANCHOR,
        # OCR drops spaces or reads the colon as a letter.
        companions=(re.compile(r"^read\s*at[:!.il1]?$", re.IGNORECASE),),
        mode="pill",
        companion_identifies=True,
        shape=StampShape(
            line_h=2.25,
            clear=0.5,
            outline=(
                ((-0.9, -1.4), (12.4, -1.4), (14.4, 0), (12.4, 1.4), (-0.9, 1.4)),
                ((-0.9, -3.1), (6.0, -3.1), (7.6, -2.2), (6.0, -1.4), (-0.9, -1.4)),
            ),
        ),
    ),
    StampProfile(
        name="kaiscans",
        anchor=_KAISCANS_ANCHOR,
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=1.95,
            clear=0.5,
            outline=(((-3.7, -1.7), (12.3, -1.7), (12.8, 1.4), (-3.7, 1.4)),),
        ),
    ),
    StampProfile(
        name="akaicomic",
        # Omits `http://` and `www.` because the outline's left end assumes `read on ` directly precedes the site name.
        anchor=re.compile(r"^[\W_]*read\s+on\s+(?P<site>akaicomic)[.,:]?org[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=6.1,
            clear=0.6,
            outline=(((-14.0, 0), (-9.8, -2.5), (15.4, -2.5), (18.8, 0), (15.4, 2.5), (-9.8, 2.5)),),
        ),
    ),
    StampProfile(
        name="drakecomic",
        # Omits a `website` prefix so translucent `WEBSITE DRAKECOMIC.ORG` blocks stay untouched.
        anchor=re.compile(r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>drakecomic)[.,:]?org[\W_]*$", re.IGNORECASE),
        companions=(),
        mode="pill",
        shape=StampShape(
            line_h=3.25,
            clear=0.5,
            outline=(
                _ring(-3.15, -0.1, 2.55),
                ((-1.5, -1.8), (14.3, -1.8), (15.1, -1.1), (15.3, -0.1), (15.1, 0.9), (14.3, 1.6), (-1.5, 1.6)),
            ),
        ),
    ),
    StampProfile(
        name="lua_text",
        anchor=re.compile(
            r"^[\W_]*read\s*at[\s:-]*(?:https?://)?(?:www\.)?(?:luacomic|luascans)[.,:\s]?(?:net|com|org)[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(
            re.compile(r"^[\W_]*to\s*support\s*us[\W_]*$", re.IGNORECASE),
            re.compile(r"^[\W_]*for\s*the\s*fastest\s*releases?[\W_]*$", re.IGNORECASE),
        ),
        mode="lines",
        require_companion=True,
        dark_letters=True,
        max_w_frac=outcome.EXACT_MAX_W_FRAC,
        max_area_frac=BANNER_MAX_AREA_FRAC,
    ),
    StampProfile(
        name="shojoscans",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>shojoscans)[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(_YCR_COMPANION,),
        mode="pill",
        require_companion=True,
        shape=StampShape(
            line_h=1.9,
            clear=0.5,
            outline=(
                _ring(-3.3, -0.9, 3.0),
                ((-3.3, -2.4), (14.4, -2.4), (16.3, -0.7), (14.4, 1.05), (-3.3, 1.05)),
            ),
        ),
    ),
    StampProfile(
        name="thunder_opaque",
        anchor=re.compile(
            r"^[\W_]*(?:https?://)?(?:www\.)?(?P<site>en-thunderscans)[.,:]?com[\W_]*$",
            re.IGNORECASE,
        ),
        companions=(_YCR_COMPANION,),
        mode="pill",
        companion_identifies=True,
        shape=StampShape(
            line_h=1.85,
            clear=0.5,
            outline=(
                _ring(-4.6, -1.2, 3.9),
                ((-4.6, -3.2), (19.8, -3.2), (22.3, -0.8), (19.8, 1.5), (-4.6, 1.5)),
            ),
        ),
    ),
)


class StampContext(NamedTuple):
    """Word lists, exclusion ranges, and optional native page cache for `find_stamps`."""

    words: ocr.WordLists
    domains: Sequence[str]
    taken_ranges: Sequence[tuple[int, int]] = ()
    existing_overlays: Mapping[int, Sequence[images.Box]] | None = None
    native_cache: dict[str, Image.Image] | None = None


class _PageBounds(NamedTuple):
    w: int
    h: int
    has_prev_page: bool
    has_next_page: bool


class StampMatch(NamedTuple):
    """1 verified stamp infill ready for `edit.InfillOp` and `infill_audit`."""

    profile: str
    page: int
    box: images.Box
    mask: str
    rows: tuple[int, int]


class StampResult(NamedTuple):
    """Outcome of `find_stamps` for 1 unit; `lines`: the canvas rows of each address not painted before."""

    matches: tuple[StampMatch, ...]
    refused: str | None = None
    lines: tuple[tuple[int, int], ...] = ()


class _NativeBox(NamedTuple):
    idx: int
    pos: int
    page: int
    box: images.Box
    text: str
    norm: str


class _StampBuildCtx(NamedTuple):
    cv: canvas.Canvas
    page_items: Sequence[_NativeBox]
    native_cache: dict[str, Image.Image] | None = None


def might_contain_stamp(text: str) -> bool:
    """Return whether the OCR text holds a profiled stamp anchor (and a companion when `companion_identifies`)."""
    norms = [ocr.normalize(line) for line in text.splitlines()]
    for i, norm in enumerate(norms):
        for prof in _match_profiles(norm):
            if not prof.companion_identifies:
                return True
            if any(rx.match(other) for j, other in enumerate(norms) if j != i for rx in prof.companions):
                return True
    return False


def _iou(a: images.Box, b: images.Box) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _boxes_overlap(a: images.Box, b: images.Box, margin: int = 0) -> bool:
    return (a[0] - margin) < b[2] and (b[0] - margin) < a[2] and (a[1] - margin) < b[3] and (b[1] - margin) < a[3]


def _box_area(box: images.Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _dedup_boxes(boxes: Sequence[ocr.TextBox]) -> list[tuple[images.Box, str, str]]:
    kept: list[tuple[int, images.Box, str, str]] = []
    for orig_idx, (box, text) in sorted(enumerate(boxes), key=lambda item: -_box_area(item[1][0])):
        norm = ocr.normalize(text)
        if not norm:
            continue
        if any(kn == norm and _iou(kb, box) > DEDUP_IOU_MIN for _, kb, _, kn in kept):
            continue
        kept.append((orig_idx, box, text, norm))
    kept.sort(key=lambda item: item[0])
    return [(box, text, norm) for _, box, text, norm in kept]


def _row_overlaps(y0: int, y1: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(y0 < r1 and r0 < y1 for r0, r1 in ranges)


class _ProjectedBox(NamedTuple):
    idx: int
    cbox: images.Box
    raw_text: str
    norm: str
    spans: tuple[canvas.PageBox, ...]
    bare: tuple[canvas.PageBox, ...]


def _has_same_page_companion(
    proj: _ProjectedBox,
    spans: Sequence[canvas.PageBox],
    candidates: Sequence[_NativeBox],
    profile: StampProfile,
) -> bool:
    return any(
        cand.idx != proj.idx
        and _is_companion(_NativeBox(proj.idx, sp.pos, sp.page, sp.box, proj.raw_text, proj.norm), cand, profile)
        for sp in spans
        for cand in candidates
    )


def _native_boxes(projected: Sequence[_ProjectedBox], *, bare: bool) -> list[_NativeBox]:
    return [
        _NativeBox(q.idx, sp.pos, sp.page, sp.box, q.raw_text, q.norm)
        for q in projected
        for sp in (q.bare if bare else q.spans)
    ]


def _classify_anchor(
    p: _ProjectedBox,
    prof: StampProfile,
    projected: Sequence[_ProjectedBox],
    cache: dict[bool, list[_NativeBox]],
) -> Literal["skip", "anchor", "other"]:
    """Return whether `p` is an already-painted anchor (`skip`), an active anchor (`anchor`), or ordinary text."""
    overlaid = len(p.bare) < len(p.spans)
    if not prof.companion_identifies:
        return "skip" if overlaid else "anchor"
    bare = not overlaid
    if bare not in cache:
        cache[bare] = _native_boxes(projected, bare=bare)
    cands = cache[bare]
    spans = p.bare if bare else p.spans
    if _has_same_page_companion(p, spans, cands, prof):
        return "skip" if overlaid else "anchor"
    return "other"


def _project_unit_boxes(
    cv: canvas.Canvas,
    top: int,
    ocr_boxes: Sequence[ocr.TextBox],
    taken_ranges: Sequence[tuple[int, int]],
    existing_overlays: Mapping[int, Sequence[images.Box]],
) -> tuple[list[_NativeBox], tuple[tuple[int, int], ...], str | None]:
    projected: list[_ProjectedBox] = []
    for idx, (local_box, raw_text, norm) in enumerate(_dedup_boxes(ocr_boxes)):
        lx0, ly0, lx1, ly1 = local_box
        cbox: images.Box = (lx0, ly0 + top, lx1, ly1 + top)
        if _row_overlaps(cbox[1], cbox[3], taken_ranges):
            continue
        spans = tuple(canvas.box_to_pages(cv, cbox, min_share=0.0))
        if not spans:
            continue
        bare = tuple(
            sp for sp in spans if not any(_boxes_overlap(sp.box, ob) for ob in existing_overlays.get(sp.page, ()))
        )
        projected.append(_ProjectedBox(idx, cbox, raw_text, norm, spans, bare))

    cache: dict[bool, list[_NativeBox]] = {}
    items: list[_NativeBox] = []
    lines: list[tuple[int, int]] = []
    split = False
    for p in projected:
        role: Literal["skip", "anchor", "other"] = "other"
        for prof in _match_profiles(p.norm):
            role = _classify_anchor(p, prof, projected, cache)
            if role != "other":
                break
        if role == "skip":
            continue  # painted already; OCR may read its line a few rows over a page seam
        if role == "anchor":
            lines.append((p.cbox[1], p.cbox[3]))
            if len(p.spans) > 1:
                split = True
        items.extend(_NativeBox(p.idx, sp.pos, sp.page, sp.box, p.raw_text, p.norm) for sp in p.bare)
    return items, tuple(lines), "stamp anchor spans multiple pages" if split else None


def _match_profiles(norm: str) -> tuple[StampProfile, ...]:
    return tuple(profile for profile in PROFILES if profile.anchor.match(norm))


def _char_width(anchor: _NativeBox) -> float:
    return max(1.0, (anchor.box[2] - anchor.box[0]) / max(1, len(anchor.norm)))


def _is_companion(anchor: _NativeBox, cand: _NativeBox, profile: StampProfile) -> bool:
    in_banner = any(rx.match(cand.norm) for rx in profile.banner)
    if cand.pos != anchor.pos or not (in_banner or any(rx.match(cand.norm) for rx in profile.companions)):
        return False
    ax0, ay0, ax1, ay1 = anchor.box
    cx0, cy0, cx1, cy1 = cand.box
    scale = max(float(max(1, ay1 - ay0)), _COMPANION_CW_FACTOR * _char_width(anchor))
    h_gap = max(cx0 - ax1, ax0 - cx1)
    if h_gap > COMPANION_H_GAP * scale:
        return False
    v_gap = max(ay0 - cy1, cy0 - ay1)
    if in_banner:
        return cy0 + cy1 < 2 * ay0 and v_gap <= BANNER_V_GAP * scale
    return v_gap <= profile.companion_v_gap * scale


def _grad_density(gray: NDArray[np.float32], x0: int, x1: int) -> float:
    """Strong Sobel edge pixels normalized by band height only, favouring the unclipped side near a page edge."""
    if x1 - x0 < _ASURA_MIN_ZONE_PX or gray.shape[0] < _ASURA_MIN_ZONE_PX:
        return 0.0
    patch = gray[:, x0:x1]
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    return float((np.hypot(gx, gy) > _ASURA_GRAD_THRESHOLD).sum()) / float(patch.shape[0])


def _native_page(lp: canvas.CanvasPage, native_cache: dict[str, Image.Image] | None) -> Image.Image:
    return strip.cached_page(native_cache, lp["path"])


def _detect_asura_side(im: Image.Image, box: images.Box, cw: float) -> Literal["left", "right", "both"]:
    ax0, ay0, ax1, ay1 = box
    by0 = max(0, math.floor(ay0 - _ASURA_BAND_PAD_CW * cw))
    by1 = min(im.height, math.ceil(ay1 + _ASURA_BAND_PAD_CW * cw))
    if by1 - by0 < _ASURA_MIN_ZONE_PX:
        return "both"
    band_rgb = np.ascontiguousarray(np.asarray(im.crop((0, by0, im.width, by1)).convert("RGB")))
    gray = np.asarray(cv2.cvtColor(band_rgb, cv2.COLOR_RGB2GRAY), dtype=np.float32)
    w = im.width
    ls = _grad_density(
        gray, max(0, round(ax0 - _ASURA_ZONE_OUTER_CW * cw)), max(0, round(ax0 - _ASURA_ZONE_INNER_CW * cw))
    )
    rs = _grad_density(
        gray, min(w, round(ax1 + _ASURA_ZONE_INNER_CW * cw)), min(w, round(ax1 + _ASURA_ZONE_OUTER_CW * cw))
    )
    if rs > 0.0 and rs >= _ASURA_SIDE_RATIO * ls:
        return "right"
    if ls > 0.0 and ls >= _ASURA_SIDE_RATIO * rs:
        return "left"
    return "both"


def _purple_share(page: Image.Image, x0: float, y0: float, x1: float, y1: float) -> float:
    """Return the purple share of the part of a rectangle that lies on the page; 0 when none does."""
    left, top = max(0, round(x0)), max(0, round(y0))
    right, bottom = min(page.width, round(x1)), min(page.height, round(y1))
    if right <= left or bottom <= top:
        return 0.0
    rgb = np.asarray(page.crop((left, top, right, bottom)).convert("RGB"), dtype=np.int16)
    return float((np.minimum(rgb[..., 0], rgb[..., 2]) - rgb[..., 1] > _ASURA_PURPLE).mean())


def _asura_bar_side(page: Image.Image, box: images.Box, cw: float) -> Literal["left", "right", "both"] | None:
    """Return the side of the purple bar's logo, or None for another plate.

    The bar is purple both above and below the letters, where the other plate is grey, and so is its logo past the
    plate's end; `both` when both ends are purple, or neither: art, or the plate's own end, can be purple too.
    """
    x0, y0, x1, y1 = box
    middle = (y0 + y1) / 2
    near, far = (d * cw for d in _ASURA_BAR_ROWS_CW)
    above = _purple_share(page, x0, middle - far, x1, middle - near)
    below = _purple_share(page, x0, middle + near, x1, middle + far)
    if min(above, below) < _ASURA_BAR_SHARE_MIN:
        return None
    inner, outer = (d * cw for d in _ASURA_BAR_LOGO_CW)
    left = _purple_share(page, x0 - outer, middle - near, x0 - inner, middle + near)
    right = _purple_share(page, x1 + inner, middle - near, x1 + outer, middle + near)
    at_left, at_right = left >= _ASURA_LOGO_SHARE_MIN, right >= _ASURA_LOGO_SHARE_MIN
    if at_left == at_right:
        return "both"
    return "left" if at_left else "right"


def _anchor_pad(anchor: _NativeBox, profile: StampProfile) -> tuple[float, float, float, float]:
    cw, floor = _char_width(anchor), float(MIN_PAD_PX)
    return (
        max(floor, profile.pad_l * cw),
        max(floor, profile.pad_r * cw),
        max(floor, profile.pad_t * cw),
        max(floor, profile.pad_b * cw),
    )


def _plain_share_of(page: Image.Image, box: images.Box) -> float:
    crop = page.crop(box)
    rows = np.asarray(crop.convert("RGB"), dtype=np.int16).reshape(-1, 3)
    return outcome.plain_share(outcome.median_distance(rows))


def _first_painted_row(anchor: _NativeBox, seam_rows: int, ctx: _StampBuildCtx) -> int:
    """Return the first row to paint below a page seam: 0 on plain ground, else `seam_rows`.

    Plain ground needs no rows above the stamp to join; art does. Rows `0..seam_rows - 1` across the dilated line width
    pass outright at `_SEAM_PLAIN_MIN`; in `[outcome.EDGE_PLAIN_MIN, _SEAM_PLAIN_MIN)` (where the stamp's own tops
    can occupy those rows), the previous page's bottom `seam_rows` over the same span must also reach
    `_SEAM_PLAIN_MIN` so continuing art across the seam stays bridged.
    """
    x0, _, x1, _ = anchor.box
    page = _native_page(ctx.cv.pages[anchor.pos], ctx.native_cache)
    bx0, bx1 = max(0, x0 - LINE_DILATE_PX), min(page.width, x1 + LINE_DILATE_PX)
    curr_plain = _plain_share_of(page, (bx0, 0, bx1, min(page.height, seam_rows)))
    if curr_plain >= _SEAM_PLAIN_MIN:
        return 0
    if curr_plain < outcome.EDGE_PLAIN_MIN:
        return seam_rows
    prev = _native_page(ctx.cv.pages[anchor.pos - 1], ctx.native_cache)
    px0 = min(prev.width - 1, max(0, round(bx0 * prev.width / page.width)))
    px1 = min(prev.width, max(px0 + 1, round(bx1 * prev.width / page.width)))
    prev_plain = _plain_share_of(prev, (px0, max(0, prev.height - seam_rows), px1, prev.height))
    return 0 if prev_plain >= _SEAM_PLAIN_MIN else seam_rows


def _grown(box: images.Box, px: int) -> images.Box:
    return box[0] - px, box[1] - px, box[2] + px, box[3] + px


def _draw_shape(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    shape: StampShape,
    side: Literal["left", "right", "both"],
) -> tuple[images.Box, NDArray[np.bool_]]:
    """Return the mark's box in page coordinates, which may reach past the page, and its mask over that box.

    An address box taller than a level one is a tilted stamp: its outline grows up and down by the difference.
    `side` is the logo's: an outline is drawn with its logo at the left, and for the right mirrored about the
    address from the site's name on.
    """
    site = profile.anchor.match(anchor.norm)
    if site is None:
        msg = f"{anchor.norm!r} is no {profile.name} address"
        raise ValueError(msg)
    ax0, ay0, ax1, ay1 = anchor.box
    cw = _char_width(anchor)
    x, y = ax0 + site.start("site") * cw, (ay0 + ay1) / 2
    clear = round(max(MIN_PAD_PX, shape.clear * cw))
    tilt = max(0, round(ay1 - ay0 - shape.line_h * cw))
    chars = len(anchor.norm) - site.start("site")
    drawn_for = shape.chars or chars
    outline = [
        [(x + (px + chars - drawn_for if 2 * px > drawn_for else px) * cw, y + py * cw) for px, py in poly]
        for poly in shape.outline
    ]
    turned = [[(x + ax1 - px, py) for px, py in poly] for poly in outline]
    drawn_sides = {"left": outline, "right": turned, "both": outline + turned}[side]
    polygons = [np.rint(poly).astype(np.int32) for poly in drawn_sides]
    boxes = [_grown(anchor.box, clear), *(_grown(comp.box, LINE_DILATE_PX) for comp in companions)]
    points = np.vstack(polygons)
    left, top = (int(v) for v in points.min(axis=0))
    right, bottom = (int(v) for v in points.max(axis=0))
    mx0 = min(left - clear, *(b[0] for b in boxes))
    my0 = min(top - clear - tilt, *(b[1] for b in boxes))
    mx1 = max(right + clear + 1, *(b[2] for b in boxes))
    my1 = max(bottom + clear + tilt + 1, *(b[3] for b in boxes))
    drawn = np.zeros((my1 - my0, mx1 - mx0), dtype=np.uint8)
    for poly in polygons:
        cv2.fillPoly(drawn, [poly - (mx0, my0)], 1)
    drawn = cv2.dilate(drawn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * clear + 1, 2 * clear + 1)))
    drawn = cv2.dilate(drawn, np.ones((2 * tilt + 1, 1), dtype=np.uint8))
    mask = drawn > 0
    for bx0, by0, bx1, by1 in boxes:
        mask[by0 - my0 : by1 - my0, bx0 - mx0 : bx1 - mx0] = True
    return (mx0, my0, mx1, my1), mask


def _cut_to_page(
    name: str, box: images.Box, mask: NDArray[np.bool_], bounds: _PageBounds
) -> tuple[images.Box, str] | str:
    """Return the part of a drawn shape on its page, its box cut to the mask, or why the shape is refused."""
    x0, y0, _, y1 = box
    if (y0 < 0 and bounds.has_prev_page) or (y1 > bounds.h and bounds.has_next_page):
        return f"{name} shape crosses page boundary"
    px0, py0 = max(0, x0), max(0, y0)
    on_page = mask[py0 - y0 : max(0, bounds.h - y0), px0 - x0 : max(0, bounds.w - x0)]
    if not on_page.any():
        return f"{name} shape lies outside its page"
    rows, cols = np.flatnonzero(on_page.any(axis=1)), np.flatnonzero(on_page.any(axis=0))
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return (px0 + c0, py0 + r0, px0 + c1, py0 + r1), images.mask_text(on_page[r0:r1, c0:c1])


def _build_pill_geometry(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    bounds: _PageBounds,
    ctx: _StampBuildCtx,
) -> tuple[images.Box, str] | str:
    page_w, page_h, has_prev_page, has_next_page = bounds
    ax0, ay0, ax1, ay1 = anchor.box
    if (ax1 - ax0) < (ay1 - ay0):
        return f"{profile.name} anchor is rotated vertically"
    if profile.shape is not None:
        shape, side = profile.shape, "left"
        if profile.asura_bar is not None:
            page, cw = _native_page(ctx.cv.pages[anchor.pos], ctx.native_cache), _char_width(anchor)
            bar_side = _asura_bar_side(page, anchor.box, cw)
            if bar_side is not None:
                shape, side = profile.asura_bar, bar_side
            else:
                side = _detect_asura_side(page, anchor.box, cw)
        return _cut_to_page(profile.name, *_draw_shape(anchor, companions, profile, shape, side), bounds)
    pad_l, pad_r, pad_t, pad_b = _anchor_pad(anchor, profile)
    raw_y0 = ay0 - pad_t
    raw_y1 = ay1 + pad_b
    if (raw_y0 < 0 and has_prev_page) or (raw_y1 > page_h and has_next_page):
        return f"{profile.name} padded pill crosses page boundary"
    rects = [
        (
            max(0, math.floor(ax0 - pad_l)),
            max(0, math.floor(raw_y0)),
            min(page_w, math.ceil(ax1 + pad_r)),
            min(page_h, math.ceil(raw_y1)),
        )
    ]
    for comp in companions:
        cx0, cy0, cx1, cy1 = comp.box
        ry0, ry1 = cy0 - LINE_DILATE_PX, cy1 + LINE_DILATE_PX
        if (ry0 < 0 and has_prev_page) or (ry1 > page_h and has_next_page):
            return f"{profile.name} companion crosses page boundary"
        rects.append(
            (
                max(0, cx0 - LINE_DILATE_PX),
                max(0, ry0),
                min(page_w, cx1 + LINE_DILATE_PX),
                min(page_h, ry1),
            )
        )
    ux0 = min(r[0] for r in rects)
    uy0 = min(r[1] for r in rects)
    ux1 = max(r[2] for r in rects)
    uy1 = max(r[3] for r in rects)
    mask = np.ones((uy1 - uy0, ux1 - ux0), dtype=bool)
    return (ux0, uy0, ux1, uy1), images.mask_text(mask)


def _build_stamp_geometry(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    bounds: _PageBounds,
    ctx: _StampBuildCtx,
) -> tuple[images.Box, str] | str:
    if profile.mode == "pill":
        return _build_pill_geometry(anchor, companions, profile, bounds, ctx)
    page_w, page_h, has_prev_page, has_next_page = bounds
    rects: list[images.Box] = []
    for line_item in (anchor, *companions):
        lx0, ly0, lx1, ly1 = line_item.box
        ry0, ry1 = ly0 - LINE_DILATE_PX, ly1 + LINE_DILATE_PX
        if line_item is anchor and has_prev_page and profile.seam_rows is not None and ry0 < profile.seam_rows:
            ry0 = max(ry0, _first_painted_row(anchor, profile.seam_rows, ctx))
        if (ry0 < 0 and has_prev_page) or (ry1 > page_h and has_next_page) or min(page_h, ry1) <= ry0:
            return f"{profile.name} line box crosses page boundary"
        rects.append(
            (
                max(0, lx0 - LINE_DILATE_PX),
                max(0, ry0),
                min(page_w, lx1 + LINE_DILATE_PX),
                min(page_h, ry1),
            )
        )
    ux0 = min(r[0] for r in rects)
    uy0 = min(r[1] for r in rects)
    ux1 = max(r[2] for r in rects)
    uy1 = max(r[3] for r in rects)
    mask = np.zeros((uy1 - uy0, ux1 - ux0), dtype=bool)
    for rx0, ry0, rx1, ry1 in rects:
        mask[ry0 - uy0 : ry1 - uy0, rx0 - ux0 : rx1 - ux0] = True
    return (ux0, uy0, ux1, uy1), images.mask_text(mask)


def _check_residual(
    items: Sequence[_NativeBox],
    used_indices: set[int],
    words: ocr.WordLists,
    domains: Sequence[str],
) -> str | None:
    residual_lines = list(dict.fromkeys(it.text for it in items if it.idx not in used_indices))
    if not residual_lines:
        return None
    residual_text = "\n".join(residual_lines)
    hits = ocr.text_hits(residual_text, 0, words)
    if hits:
        return f"residual junk keyword: {hits[0]}"
    dom_rule = auto_rules.domain_or_qr_junk(residual_text, (), words, domains=domains)
    if dom_rule is not None:
        return f"residual junk domain: {dom_rule}"
    if not ocr.is_suppressed(residual_text, words) and propose.has_promo_phrase(propose.join_split_tlds(residual_text)):
        return "residual junk promo phrase"
    if (site_hit := _RESIDUAL_STAMP_SITE.search(residual_text)) is not None:
        return f"residual stamp site: {site_hit.group(0).lower()}"
    return None


def _stamp_cap_error(profile: StampProfile, lp: canvas.CanvasPage, box: images.Box, mask_px: int) -> str | None:
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw > profile.max_w_frac * lp["w"]:
        return f"{profile.name} stamp width {bw}px exceeds cap"
    if bh > profile.max_h_frac * lp["w"]:
        return f"{profile.name} stamp height {bh}px exceeds cap"
    if mask_px > profile.max_area_frac * min(lp["w"] * lp["w"], lp["w"] * lp["h"]):
        return f"{profile.name} stamp area {mask_px}px exceeds cap"
    return None


def _placement_error(
    profile: StampProfile, lp: canvas.CanvasPage, built: tuple[images.Box, str], others: Sequence[images.Box]
) -> str | None:
    """Return why a built stamp (box and mask) is refused by its size, by the page's other text boxes or for infill."""
    box, mask_str = built
    cap_err = _stamp_cap_error(profile, lp, box, int(images.mask_of(mask_str, box).sum()))
    if cap_err is not None:
        return cap_err
    if any(_boxes_overlap(box, other, STORY_OCR_MARGIN) for other in others):
        return f"{profile.name} stamp overlaps non-stamp OCR text"
    ok, why = outcome.infill_safety_for_size(
        lp["w"], lp["h"], box, mask_str, exact=profile.max_w_frac > outcome.INFILL_MAX_W_FRAC
    )
    return None if ok else why or "infill safety check failed"


def _ink_crosses_edge(page: Image.Image, box: images.Box, mask: str) -> bool:
    """Return whether drawn ink crosses the paint mask's edge on plain ground (delegates to `outcome.mask_edge_ink`)."""
    x0, y0, x1, y1 = box
    pad = outcome.EDGE_RING_PX
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(page.width, x1 + pad), min(page.height, y1 + pad)
    crop = np.asarray(page.crop((cx0, cy0, cx1, cy1)).convert("RGB"), dtype=np.uint8)
    shifted = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)
    return outcome.mask_edge_ink(crop, shifted, mask)


def _letter_mask(page: Image.Image, box: images.Box, mask: str, lines: Sequence[_NativeBox]) -> str | None:
    """Return the part of the line mask on dark letters and their light rim, or None when a line's letters are not dark.

    Each of `_LETTER_SLICES` equal slices along a line must hold dark pixels, so dark art or dark words at 1 end do not
    pass light letters at the other.

    `lines` starts with the address line, whose character width scales the rim. Dark art inside the mask is painted
    with the letters: on a dark page the whole line mask stays.
    """
    dark = np.asarray(page.crop(box).convert("L"), dtype=np.uint8) < _LETTER_LUMA_MAX
    for line in lines:
        x0, y0, x1, y1 = line.box
        on_line = dark[max(0, y0 - box[1]) : y1 - box[1], max(0, x0 - box[0]) : x1 - box[0]]
        if min(part.mean() for part in np.array_split(on_line, _LETTER_SLICES, axis=1)) < _LETTER_SHARE_MIN:
            return None
    rim = max(_LETTER_RIM_MIN_PX, round(_LETTER_RIM_CW * _char_width(lines[0])))
    line_mask = images.mask_of(mask, box)
    seed = (dark & line_mask).astype(np.uint8)
    grown = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1)))
    return images.mask_text((grown > 0) & line_mask)


def _with_banner_caps(profile: StampProfile, companions: Sequence[_NativeBox]) -> StampProfile | str:
    """Return the profile with the wider caps when its whole banner was read, or why a banner is refused."""
    lines = sum(any(rx.match(comp.norm) for comp in companions) for rx in profile.banner)
    if lines == 0:
        return profile
    if lines < len(profile.banner):
        return f"{profile.name} banner is read in part"
    return replace(profile, max_w_frac=outcome.EXACT_MAX_W_FRAC, max_area_frac=BANNER_MAX_AREA_FRAC)


def _build_one_stamp(
    anchor: _NativeBox,
    companions: Sequence[_NativeBox],
    profile: StampProfile,
    used_indices: set[int],
    ctx: _StampBuildCtx,
) -> StampMatch | str:
    lp = ctx.cv.pages[anchor.pos]
    stitched = ctx.cv.layout == "strip" or ctx.cv.split is not None
    bounds = _PageBounds(lp["w"], lp["h"], stitched and anchor.pos > 0, stitched and anchor.pos + 1 < len(ctx.cv.pages))
    built = _build_stamp_geometry(anchor, companions, profile, bounds, ctx)
    if isinstance(built, str):
        return built
    box, mask_str = built
    others = [o.box for o in ctx.page_items if o.pos == anchor.pos and o.idx not in used_indices]
    misplaced = _placement_error(profile, lp, built, others)
    if misplaced is not None:
        return misplaced
    page = _native_page(lp, ctx.native_cache)
    if _ink_crosses_edge(page, box, mask_str):
        return f"{profile.name} stamp edge crosses ink on plain ground"
    if profile.dark_letters:
        letters = _letter_mask(page, box, mask_str, (anchor, *companions))
        if letters is None:
            return f"{profile.name} letters are not dark"
        mask_str = letters
    sy = lp["th"] / lp["h"]
    c0 = lp["top"] + math.floor(box[1] * sy)
    c1 = lp["top"] + min(lp["th"], math.ceil(box[3] * sy))
    return StampMatch(profile.name, anchor.page, box, mask_str, (c0, max(c0 + 1, c1)))


def _cluster_anchors(
    items: Sequence[_NativeBox],
) -> tuple[list[tuple[_NativeBox, StampProfile, list[_NativeBox]]], set[int]]:
    used_indices: set[int] = set()
    clusters: list[tuple[_NativeBox, StampProfile, list[_NativeBox]]] = []
    for anchor in items:
        if anchor.idx in used_indices:
            continue
        for prof in _match_profiles(anchor.norm):
            comps = [
                cand
                for cand in items
                if cand.idx != anchor.idx and cand.idx not in used_indices and _is_companion(anchor, cand, prof)
            ]
            if prof.companion_identifies and not comps:
                continue
            used_indices.add(anchor.idx)
            used_indices.update(cand.idx for cand in comps)
            clusters.append((anchor, prof, comps))
            break
    return clusters, used_indices


def residual_clean(
    cv: canvas.Canvas,
    unit: segment.Unit,
    ocr_boxes: Sequence[ocr.TextBox],
    ctx: StampContext,
) -> bool:
    """Return whether `unit`'s non-taken, non-overlaid OCR boxes hold no junk word, domain, promo, or stamp site."""
    items, _, proj_err = _project_unit_boxes(
        cv,
        unit["rows"][0],
        ocr_boxes,
        ctx.taken_ranges,
        ctx.existing_overlays or {},
    )
    return proj_err is None and _check_residual(items, set(), ctx.words, ctx.domains) is None


def find_stamps(
    cv: canvas.Canvas,
    unit: segment.Unit,
    ocr_boxes: Sequence[ocr.TextBox],
    ctx: StampContext,
) -> StampResult:
    """Detect and validate all OCR-anchored stamps inside `unit`; refuses all-or-nothing on any hazard."""
    items, lines, proj_err = _project_unit_boxes(
        cv,
        unit["rows"][0],
        ocr_boxes,
        ctx.taken_ranges,
        ctx.existing_overlays or {},
    )
    if proj_err is not None:
        return StampResult((), proj_err, lines)
    clusters, used_indices = _cluster_anchors(items)
    if not clusters:
        return StampResult(())
    residual_err = _check_residual(items, used_indices, ctx.words, ctx.domains)
    if residual_err is not None:
        return StampResult((), residual_err, lines)

    build_ctx = _StampBuildCtx(cv, items, ctx.native_cache)
    matches: list[StampMatch] = []
    for anchor, prof, comps in clusters:
        if prof.require_companion and not comps:
            return StampResult((), f"{prof.name} companion line not read", lines)
        capped = _with_banner_caps(prof, comps)
        built = capped if isinstance(capped, str) else _build_one_stamp(anchor, comps, capped, used_indices, build_ctx)
        if isinstance(built, str):
            return StampResult((), built, lines)
        matches.append(built)
    return StampResult(tuple(matches), None, lines)
