# manga_pipeline spec — Junk decisions

Part of the spec; the index is [`SPEC.md`](../../SPEC.md). Update this file in the same change as the behaviour it describes.

## Junk decisions

Junk is what a scanlation group, an uploader or an aggregator added to a chapter, and promotion that is not part of it; each of these is junk as a whole unit, its own official art, logos and text included: credits; recruitment, donation and Discord notices; uploader notes and filler images (a handwritten scribble, a meme or movie still, an added or reused page whose bubbles are rewritten as a joke, art labelled as fan art, or a glossy render unlike the series' art set beside a scanlator's or aggregator's item, with no official mark or credit on it); a scanlator credit page decorated with art (an illustration, a reused story panel, cover art), even when it credits the artist's social account; an added or reused panel (not a real story panel) whose bubbles carry only the group's own promotion in place of story dialogue; a scanlator card mostly covering an official credit line; what is left of an official credit block whose head a scanlator card covers (its staff, contact, copyright or anti-piracy lines and publisher logo), when the card sits directly above or over it, its main credits (writer, artist, adaptation, original work) appear nowhere in the strip around it and the covering shows (a scanlator card a decision removed still counts, the other 2 conditions still holding; when the rows directly above its surviving lines are its own main credits a decision removed, those count as appearing and the rest stays; unsure when another chapter shows the same lines under an intact head; the covering does not show when the block's own logo, series title or reader-etiquette cards stand between the card and the credits, an anti-piracy or reader-etiquette line among them still junk); what is left of a scanlator's, uploader's or aggregator's junk item whose other rows a decision already removes, when it shows only that item's own text or recognisable art (never official credits: staff lines, studio, publisher or platform names, artist handles and "to be continued" are content whatever the pipeline's joins removed around them); site promos, aggregator watermark lines on a plain background and comment-section screenshots; scanlator translator's notes; next-chapter previews, official or not; ads, official ones too (platform and publisher banners and ads, series banners with a URL, preorder, "on sale" and spinoff cards, covers or banners of other series, goods-shop ads, a platform's notices about itself (its app, coins or events) and its reader or supporter rankings); a ripper's header banner at a chapter's top (official art, not a story panel, with the official platform's URL across it); an anti-piracy, copyright-warning or reader-etiquette (no reposting, no spoilers) card or band holding nothing but the notice and a platform or publisher logo or URL, not part of an official end card; a line forbidding copying, reposting or sharing is such a notice even when it opens by stating the work's copyright, and its opening lines (published under contract with the copyright holder, protected by copyright law) are junk with it even in a unit of their own, while a plain © line (1 line naming the holder, not part of such a notice) forbids nothing and stays. A scanlation group's or an aggregator site's logo badge stamped on a page is junk too: it is blanked, not dropped, unless it is part of the art or blanking it loses anything else.

Official content stays: story panels, chapter title cards, end cards, official covers, volume and chapter cover art and bonus illustrations of the series (a site watermark or group badge stamped on one does not make it junk; a scanlator credit page or banner built on cover art or carrying the series title stays junk), official extras (lore or world-guide pages, maps, character introductions, contents pages, back-cover blurbs), the publisher's or platform's own announcement about this series (a season's start or end, a hiatus, its conclusion), publisher, copyright, localization and staff credits, publisher marks, logos and watermarks, author notes and social links, content warnings, and a unit holding no text, logo or drawing that can be told to be a junk item's own (blank rows, a plain fill, a gradient, a border or rule line, an ornament, the edge or a fragment of art not recognisably the item's), wherever it lies; such a unit is never unsure for being featureless. An illustration after the chapter's end that cannot be tied to the series' own art or to a scanlator's or aggregator's item is unsure. A publisher's or platform's own mark, logo or watermark that belongs to no junk item and is obtrusive or covers the art makes its unit unsure (a mark on a cut-off panel edge beside junk excepted); a unit whose only content beside a junk item is a cut-off edge of a panel whose body lies outside the unit (a strip a few dozen rows tall at most, with no dialogue and no figure; never a whole panel) is junk whole; otherwise a unit holding content that belongs to no junk item is kept (an official end card that carries an anti-piracy, copyright-warning or reader-etiquette notice; a promo, watermark, TL note, or a group's promo or other note drawn over a story panel's figures, bubbles or sound effects, and a group's mascot, promo bubble or badge pasted into a panel).

Every unit receives 1 of 3 natures: `content`, `junk`, or `contains junk`. The junk stage (`process`) segments a chapter's non-cover pages on a common canvas, proposes undecided units, determines them through stored decisions, cross-series agreement, deterministic rules, and local ML, opens `question` rows for what remains undecided (Claude decides those in `junk review`), resolves decided units into edit operations (`outcome`), cleans up gaps/merges/divides (`cleanup`), and stores a `dossier` with its `judged_unit` and `infill_audit` rows.

### Units

A chapter's layout is its series' (`strip` or `pages`, SPEC "State"). Cover-named pages are never junk-checked or reshaped.

- **Canvas (`junk/canvas.py`):** non-cover pages stacked at their modal width (`1000 px` normalized scale for thresholds) with reversible native-to-canvas and canvas-to-native coordinate maps.
- **Segment (`junk/segment.py`):** builds the chapter's unit tree across `strip` and `pages` layouts (`leaf`, `block`, `page_end`, `spot`). `strip` units sit inside the edge zones (`head`, `tail`) separated by gutters (`>= 12` blank rows at 1000 px wide) and seams; `pages` units cover edge pages (first 2 and last 3 real pages, plus reserve real pages up to 5 while fewer than 3 stand), page-end blocks (`page_end`), and bands on pages taller than the series' page shape. Person-named `offer` rows add `page` or native `rows` units anywhere in either layout.
- **Marks & search templates (`junk/marks.py`, `junk/badges.py`):**
  - Automatic logo spots (`spot`): compact coloured marks on `gray-mark` pages (`images.classify`) whose 10 px ring around the padded box is at least 95 % within 10 levels of the median fill. Logos are grouped into variants and decided as a whole by representative templates.
  - Remembered search templates (`found_by = 'search'`), stored on `decision` with `geometry`:
    - `cut` (`{"kind": "cut", "pad_top": ..., "pad_bottom": ...}`): 2-part `<base64_la_png>|<width>` anchor (`CUT_DELTA_MAX = 18`, `CUT_CORR_MIN = 0.80`) that removes matching rows across `strip` and `pages` layouts when outside-mask rows are blank.
    - `paint` (`{"kind": "paint", "fill": ..., "shape": ..., "infill": ...}`): box or traced polygon template (`junk blank`) that blanks flat with its fill under the mask, or infills on art ground when `infill = true` and `infill_safety` passes. Matches on art with no `infill` (or failing `infill_safety`) are skipped (`kept`).
- **Keys (`junk/keys.py`, `images.py`):**
  - `signature`: 1 64-bit pHash per roughly square tile plus aspect. Matches when tile count matches, every tile is within Hamming 6, and aspects are within 3 %. Unsignable signatures (every tile within Hamming 6 of a uniform image) match no decision and are never written or offered.
  - `wording`: normalized OCR text key (never used on `contains junk`, never used for `content` agreement or `ml` decisions).
  - `template`: logo spot template (aspect within 10 %, mask IoU >= 0.7, mean channel difference <= 40) or 2-part search template key (`cut` or `paint`).

### Decisions

Decisions live in `decision` with their keys in `decision_key` (multiple distinct `signature` keys and at most 1 `wording` key per `decision_id`) and full audit history in `act` / `act_row`. Decisions are never deleted; an active decision satisfies `superseded_by IS NULL AND retired_by IS NULL`. Every decision is series-scoped (keyed by the series' rules key, SPEC "Series identification").

- **Natures:** `content`, `junk`, `contains junk` (`contains-junk` CLI alias).
- **Determiners:** `human`, `claude`, `import`, `ml`.
- **Optional labels:** `subject` (12 junk subjects, 9 content subjects) and `origin` (`scanlator`, `aggregator`, `uploader`, `publisher`, `platform`). Disagreements between `nature` and `subject` are flagged rather than refused.
- **Tags:** `no-train` (excludes named images from ML training and the `embedding` bank), `reviewed` (set in place by the review tool), and feedback tags (`bad-segment`, `bad-text`, `bad-geometry`, `hard`). `reviewed` carries across same-nature supersedes and is cleared on nature flips or `redecide`; `no-train` carries across replacements.
- **Lookup precedence (`junk/decision_store.py`):**
  1. Local first: own series beats cross-series agreement.
  2. Nature: `content` > `contains junk` > `junk`.
  3. Determiner: non-`ml` (`human`, `claude`, `import`) before `ml`.
  4. Newest `decided_at`, then largest `id`.
- **Cross-series agreement:** active non-`ml` other-series decisions only; never `contains junk`, never `spot`, never wording `content`. Must be unanimous across all matching other-series rows and suppressed by any own-series non-`ml` match or open unsure question on any key of the unit. Thresholds: `leaf` `junk` >= 1 other series at Hamming <= 6; `page_end` `block` `junk` >= 1 other series at Hamming 0 or >= 2 at Hamming <= 6; general `block` `junk` and `content` >= 2 other series at Hamming <= 6; `wording` `junk` >= 2 other series (`within_height = true`, length >= 16).
- **ML decisions (`determiner = 'ml'`):** series-scoped only, signature keys only (never wording), written under an `act` so `junk undo` reverts them cleanly, excluded from cross-series agreement, near matching, and the `embedding` bank, and never allowed to run `infill`.

### Questions & proposals

A chapter's ready junk stage runs in 2 passes using the `scan` table (`junk/scan_store.py`):

- Every ready junk-stage chapter of a series is scanned before any is decided, so cross-chapter recurrence is seen first. A chapter's `scan` row stays while its series, content digest, layout, active search templates, and `clip_sha` match; it is deleted when the chapter leaves `junk` (or preserved with `scan.questions` while waiting or held `needs_human`).
- **Propose (`junk/propose.py`, `junk/propose_lookup.py`):** proposes undecided units that match near an approved signature (Hamming 8 own-series, 6 other-series, 4 probe), carry an OCR keyword hit (`junk.keywords`, `junk.weak` <= 800 px, `junk.paired`, cancelled by `junk.suppress`; RapidOCR `PP-OCRv6` medium primary from `<paths.ml_models>/ocr/PP-OCRv6_det_medium.onnx` and `<paths.ml_models>/ocr/PP-OCRv6_rec_medium.onnx`, skipping strips `< 15 px` tall at `WIDTH`, with vendored Korean `korean_PP-OCRv5_rec_mobile.onnx` fallback on `PP-OCRv6` small detection when `< 2` Kana and no 3 ASCII letters, rescaling thin strips `< 128 px` tall at `WIDTH` to `LINE_WIDTH` 1500 px), recur across >= 3 chapter identities (counting `scan` and historical `sighting` rows), sit beside removed junk, are a person's `offer`, or trigger semantic CLIP matching (`junk.ml_model` set, `clip_sha` matches, `embedding` bank >= 1000 rows: candidate trigger only, never direct auto-junk). On `pages` re-rounds, previously removed `block` spans (`masked_taken`) stay masked on their parent `leaf` (without self-masking an already-removed `junk` leaf), and `_page_end_scope` subtracts those taken intervals when computing remaining leaf height.
- **Determine (`junk/determine.py`):** runs inside the outer `propose -> determine -> outcome -> resegment` loop (`MAX_ROUNDS = 10` in `junk/runner.py`, with `propose.py`'s wording re-lookup convergence capped at `MAX_CONVERGE_ROUNDS = 6`) on undecided proposed units only:
  - Rule 1 (`rule:domain-junk`, QR merged): small unjoined edge/page-end block (<= 800 px) with pure-junk domain or `discord.gg/` QR URL and no `suppress` hit.
  - Rule 2 (`rule:band-ocr-junk`): `page_end` block in a `pages` chapter with a strong keyword hit, `plain_frac >= 0.75`, and no recursive `block` descendant judged `content` or `contains junk`.
  - Determiner 2 (local ML, v3 `FEATURE_VERSION = 3`, `HEAD_DIM = 48`): scores eligible undecided proposals (`leaf`, `page_end`, and `block` <= 1600 px) using CLIP-ViT-B/32 int8 ONNX, LightGBM ONNX head, TF-IDF text model, train-bank pHash distances, and leak-free cosine kNN against `embedding`. `leaf` and `page_end` are always both scorable and auto-junk eligible; `block` is scorable <= 1600 px and auto-junk eligible only <= 800 px (`800–1600 px` block junk hits and `semantic_only` picks are recorded `held` for Claude). When `junk.ml_auto_junk` is true, eligible hits `>= junk_threshold` write `ml` decisions under an `act` (after commit, staging `decided/` images); when false, they log `shadow`. Auto-KEEP hits `<= keep_threshold` (non-recurring, non-`own_semantic`) suppress proposals. Audit sampling leaves 1/10 keeps and 1/20 junk hits undecided. Every scored unit writes 1 `ml_prediction` row (`acted`, `audit`, `shadow`, `held`).
- **Questions (`junk/question_store.py`):** undecided proposals open or join `question` rows (`meta` JSON holding `unit_kind`, `found_by`, `extra_keys`, `spot_reps`, merged monotonically on join). Question folders under `paths.candidates` hold `unit.png`, `context.png`, and an open-time `info.json` snapshot. Cleanup (run by `junk review` and `state reset`) marks closed questions, deletes closed rows after 1 h and orphan folders after 24 h, and always spares `RESERVED_DIRS` (`decided/` and `infill-audit/`). Under D18, a whole-page `offer` matching an older `content` decision (`decided_at < offered_at`) opens an `offered = TRUE, unsure = TRUE` question and holds the chapter `needs_human` until a newer human decision resolves it.

### Review

`junk review` runs on the LXC only, once in the whole fleet at a time under `junk-review` + `idle` shared (SPEC "Run lock"), started every 10 minutes with `--scheduled`.

- Lists open reviewable questions (neither `offered`, `unsure`, nor at `junk.review_limit`) a series at a time up to `junk.review_batch`, starting when at least `junk.review_min` wait or the oldest has waited `junk.review_max_wait_minutes`; otherwise exits 0 recording `ok: nothing to review` or `ok: N question(s) waiting, under junk.review_min M`.
- Pre-injects the listing and `show` details into Claude's prompt (`claude -p` with `--strict-mcp-config`, `--setting-sources ""`, `--no-session-persistence`, and `--model` when `junk.claude_model` is set). Environment holds `CLAUDE_CODE_OAUTH_TOKEN` and `MANGA_JUNK_REVIEW_ID`, no `MANGA_PIPELINE_` variables, and a secret-scrubbed copy of `config.yaml`.
- Allowed commands inside a review: `Read` in `paths.candidates`, `junk list`, `junk show`, `junk decide`, and `junk inspect` (no `--all`, no `--unsure`, and only questions/series that review listed).
- Transcripts go to `<logging.dir>/junk-review.transcript.log` with base64 images omitted and the Claude token replaced by `[REDACTED]`.
- Clean runs and `permission_denials` increment `reviews`; infrastructure errors clear `review_open` without incrementing. Reaching `junk.review_limit` sets `unsure = TRUE` and holds waiting chapters `needs_human`.
- `junk review` syncs the `embedding` bank best-effort after cleanup and Claude sessions (over active non-`ml` `decision` rows with active `signature` keys and `nature IN ('content', 'junk')`, excluding active `no-train` images).
- `status` reports junk refill metrics, open questions, Claude decisions per day, `needs_human` junk chapters, per-phase dossier counts (`units`, `proposals`, `resolutions`, `rounds`, `kept` notes), open worklist count, open `reach` count, and open `infill_audit` count.

### Outcome, cleanup & dossier

- **Outcome (`junk/outcome.py`):** resolves decided units into edit operations and `judged_unit` rows (`removed`, `blanked`, `infilled`, `subtracted`, `kept`):
  - `ground == "own"` (`block`, `leaf`, passing remembered `cut` placement): `removed` (`remove_rows`).
  - `ground == "plain"` (paint template or spot overlay): `blanked` (filled flat with fill under the mask). Adaptive `badges.find` masks are exempt from `paint_mask_covers_search`; stored/resolver paint masks must pass it.
  - `ground == "art"` (paint template): `infilled` when `infill = true`, `determiner != 'ml'`, paint mask covers search mask, exterior contour `ring_frac >= INFILL_PLAIN_MIN` (0.70), and `art_crossings <= INFILL_CROSSINGS_MAX` (2); else `kept`. Each surviving `infilled` overlay emits an `infill_audit` row (`before.png` and `after.png` under `<paths.candidates>/infill-audit/`, cropped to the match box padded by 160 px on each side clamped to page bounds).
  - `contains junk` units stay `kept` with a chapter note (`junk: kept <desc>: <reason>`) unless a remembered-geometry placement resolving their `decision_id` resolves inside the unit's page and rows.
  - `subtract` is deferred.
- **Cleanup (`junk/cleanup.py`):** runs once after convergence in strict order: `gap_trim`, `blank_end`, `inter_taken` (never overlapping `content`/`blanked`/`infilled`/`kept`), canvas-to-page projection + `edit.normalize_ops` + blank-surviving-page promotion, `pages`-only `merge` (`halved` before `slice`), `pages`-only `divide` (`stitched` or `resliced`), and final `kept_problem` refusal (`MIN_STRIP_KEPT = 1500` on strips, >= 1 surviving page on `pages`). Reworks pass `CleanupOptions(rework=True)` to skip merge and divide.
- **Dossier (`junk/dossier_store.py`):** stores 1 `dossier` row per completed junk run with `judged_unit` and `infill_audit` rows and `document["edit"]` (`edit.Edit`). `published_file.junk_dossier` is the authoritative owner of a file's current dossier; `export.clean_dossiers` deletes unnamed dossiers (keeping current, `previous_values`, `pending_copy`, and open-chapter dossiers) and removes their `infill-audit/` folders.

### Reach & rework

- Decision changes (`junk redecide`, `junk undo`), new remembered geometry (`junk cut`, `junk blank`), and `bad` infill audits insert affected confirmed published files into `reach` (`junk/reach.py`): matching sightings (including inactive/retired decisions' `decision_key` rows and joined-file parts) purely from the database, or geometry-search matched files. `junk undo` clears stale `reach` rows for undone act decision IDs before writing reverted rows.
- `export.drain_reach` drains open `reach` entries right after `rewrite.compare` under dual caps (`export.rewrites_open` counted separately for rebuilds and reworks; SPEC "Retroactive updates"). Files with an on-disk `original` queue as rebuilds (falling back to rework on lasting unrebuildable refusals); files without one queue as reworks (`rework.py`). Drained `reach` rows delete in the same transaction as queuing.
- `junk reach [--series SERIES_ID]` lists open `reach` entries (read only).
- `junk audit [--answer DOSSIER UNIT ok|bad]` lists open `infill_audit` rows on current dossiers, or records an answer. Answering `bad` disables infill on the decision (when still active) via an undoable act, records affected files with retained on-disk originals in `reach`, and cleans audit PNGs after commit.

### The resolver

`junk resolve` runs Claude over `kept` worklist items (`resolver_store.worklist`) whose current dossier (`published_file.junk_dossier`) has `judged_unit.resolution = 'kept'`, without ever sending a chapter to `needs_human`.

- **Lock & schedule:** runs on the LXC only under `junk-resolve` + `idle` shared (`--scheduled` timer `OnCalendar=*:04/10`, `TimeoutStartSec=4h`, `SuccessExitStatus=3`). Idle runs ("0 items") write `meta["junk-resolve.last_success"]` so `watch` does not alert. Failing runs queue a `junk-resolve.log` incident.
- **Worklist & attempts (`junk/resolver_store.py`):** groups near keys in Python (`images.matches`, `keys.wording_matches`, `marks.same_variant`) and matches `resolver_attempt` rows at `METHOD_VERSION = 1` in Python (never exact `md5` SQL joins). Joined files (`junk_dossier IS NULL`) are excluded automatically. `junk worklist [--series ID] [--all]` inspects the worklist read only; `junk resolve --retry SERIES_ID [KEY]` clears attempts at the current `METHOD_VERSION`.
- **Environment & tool limits (`junk/resolve_run.py`):** sets `MANGA_JUNK_RESOLVE_ID` and `MANGA_JUNK_RESOLVE_DIR` (`<paths.scratch>/junk-resolve/<resolve_id>/`, deleted in `finally`), writing `scope.json` before launch. Each session selects at most `min(junk.review_batch, 5)` unattempted worklist items a series at a time. Manifest entries include `target:` hints read from `decided/<name>/info.json` (marking cross-chapter `QuestionInfo` positions as origin-chapter approximations). Allowed tools are strictly `Read(<resolve_dir>/**)`, `Read(<candidates>/decided/**)`, `junk cut`, `junk blank`, `junk inspect`, and `junk resolve-record` (no `junk decide`, no `junk show`, no `junk list`).
- **Guards:** under `MANGA_JUNK_RESOLVE_ID`, `cut`, `blank`, and `inspect` scope to `scope.json`, fall back to `published_file.library_path` via `--file` when a download/original is gone or `chapter_id IS NULL`, route `inspect` and cut/blank sheets into `MANGA_JUNK_RESOLVE_DIR`, refuse manual `--record DIGEST`, inherit `determiner` from `--resolves`, refuse `--infill` on `ml` decisions, and enforce `staff_credits.runs_over` and Stage 2 kept-check gates. When the opened archive's digest matches the target's current `junk_dossier`, `cut --seams` washes already-removed `remove_page`/`remove_rows` ranges grey (before paste, keeping ruler/label lanes untinted) and lists them (or prints a mismatch note and skips the overlay when digests differ); `cut` refuses cuts whose rows or anchor are already covered by the matching dossier when `--resolves` is set or inside `junk resolve`, before the 2-stage check. Unrecorded items on clean exit automatically record `resolver_attempt(result='failed')`.

### Import

The bulk converter's decisions and sightings were imported once and stay in the database as knowledge; nothing imports them again, so a newly built database starts without them.

### Decision & inspection commands

- `junk list [--all | --unsure]` — lists open questions (`--all` includes offered/unsure/stuck; `--unsure` lists only open unsure questions and held chapters).
- `junk show ID…` — prints open questions' details, OCR text, reasons, cited decisions, waiting chapters, and image paths.
- `junk decide ID… content|junk|contains-junk|unsure [--subject S] [--origin O] [--keep-rest]` and `junk decide --batch ID:NATURE[:SUBJECT[:ORIGIN]]…` — writes multi-key decisions atomically from `question.meta` (`unsure` forbids labels and sets `question.unsure = TRUE`; `--keep-rest` applies labels only to named `junk` IDs).
- `junk rows [SERIES]` / `junk row ROW… [--where [--series SERIES…]]` — lists decision history, tags, images, and sighted units decided now.
- `junk redecide ROW… [content|junk|contains-junk] [--retire]` — re-decides or retires active non-search decisions in 1 act (strips wording keys on `contains junk`; refuses `found_by = 'search'`).
- `junk no-train ROW… [--clear]` — sets or clears `no-train` in 1 undoable act (preserving `determiner`).
- `junk undo ACT` — reverses an act in 1 new act, clearing stale `reach` rows for undone decisions.
- `junk cut --seams QUESTION_ID|ID|ID PAGE|START:END|head|tail` — renders void, gutter, junction, interior seam, and `staff_credits.runs_over` sheets (supports `--file`).
- `junk cut [--file] ID[:PAGE] START:END [--box X0,Y0,X1,Y1] [--resolves ID] [--record DIGEST | --apply-if-clean]` — proposes and records unified `strip`/`pages` remembered cuts (`found_by = 'search'`, `geometry.kind = 'cut'`), checking overlap strictly against active `cut` templates, verifying `cut_rows_blank_outside_mask`, running a 2-stage pre-store check across open chapters and confirmed published files, blocking `--apply-if-clean` on `staff_credits.runs_over` or kept-check violations, writing `decided/` snapshots, and recording matched published files in `reach`.
- `junk blank [--file] ID[:PAGE] (X0,Y0,X1,Y1 | --shape X,Y…) [--fill R,G,B] [--infill] [--resolves ID] [--record DIGEST | --apply-if-clean]` — proposes and records paint templates (`found_by = 'search'`, `geometry.kind = 'paint'`), gating `--infill` with `infill_safety`, checking overlap strictly against active `paint` templates, writing `decided/` snapshots, and recording matched published files in `reach`.
- `junk inspect [--file] ID [PAGE]` — draws edge pages (or `PAGE` with neighbours) read only from a chapter or confirmed published file.
- `junk offer [--file] ID PAGE [START:END] [--withdraw] [--dry-run]` — records or withdraws a person's `offer` (`{"kind": "page"}` or native `{"kind": "rows", "start": s, "end": e}`) in either layout. With `--file`, routes through `rework.offer_file` (refusing if a usable retained `original` exists, attaching to an open junk rework, or inserting offer + queuing rework in 1 transaction).
- `junk check CHAPTER…` — read-only prediction of open junk-stage chapters.
- `junk sweep SERIES_ID [--file ID…]` — read-only sweep of a series' confirmed published files through the redesigned pipeline (`canvas` -> `segment` -> `propose_lookup` -> `runner.run_chapter(..., write_nothing=True)`) with zero OCR, zero ML, and zero DB writes.
- `junk reach [--series SERIES_ID]`, `junk audit [--answer DOSSIER UNIT ok|bad]`, `junk worklist [--series SERIES_ID] [--all]`, `junk resolve [--retry SERIES_ID [KEY]]`, `junk resolve-record ITEM_ID resolved|no_safe_geometry|failed` — see Reach & rework and The resolver above.
- `junk backup DIR` / `junk restore DIR` — exports and restores junk knowledge (`act`, `decision`, `decision_key`, `act_row`, `sighting`, `repeating_key`), ids kept; `embedding` is derived and rebuilt by `scripts/backfill_junk_embeddings.py` or `junk review`.

### Human review UI

`scripts/human_review/` provides the browser review tool (`Focus` and `Gallery` Decisions views, plus `Queue`, `Worklist`, `Audit`, and `Status` tabs):

- Stages Queue decisions (`content`, `junk`, `contains junk`, optional `subject`, `origin`, and feedback tags), Decisions acts (`retire`, `flip`, `labels`, feedback `tags`, `no_train`), and unit marks (`ok`, `later`, `clear` + `note`) in browser `localStorage` keyed by `review_staged_v1:<database_id>` until the user clicks **Apply (N)** (`POST /api/apply`: HTTP 400 on malformed/empty/over-`APPLY_MAX`, HTTP 503 on fleet/schema mismatch, HTTP 200 with per-item results). `Undo` (`POST /api/undo`) and `Ready` (`POST /api/queue/ready`) run immediately.
- **Worklist tab** (`/api/worklist`): shows `kept` worklist items with a **Retry with resolver** action (`resolver_store.clear_attempt`).
- **Audit tab** (`/api/audit`, `/api/audit/answer`): lists open `infill_audit` rows joined via `published_file.junk_dossier` and records `ok` / `bad` answers (`reach.answer_infill_audit`).
- **Status tab** (`/api/reach`): shows open `reach` count and entries alongside dossier and worklist counts.
- **Decisions tab**: shows per-decision `judged_unit` resolution counts alongside nature, determiner, labels, tags, and images.

### The chapter edit

Each decided chapter's edit is stored at `dossier.document["edit"]` as 1 canonical JSON object validated by `manga_pipeline/edit.py`:

```json
{"version": 1, "ops": [...]}
```

All coordinates are in native page pixels `[0, w] x [0, h]`, naming pages by download index (cover-named pages never appear). Each operation carries a `cause` (`{"kind": "unit", "unit": int, "decision": int | null, "rule": str | null}` or `{"kind": "cleanup", "reason": "gap_trim" | "blank_end" | "inter_taken" | "slice" | "halved" | "stitched" | "resliced"}`):

| `op` | Layout | Holds |
|---|---|---|
| `remove_page` | both | `page` (int), `cause` |
| `remove_rows` | both | `page` (int), `rows` (`[y0, y1]`, `y1` exclusive), `cause` |
| `blank` | both | `page` (int), `box` (`[x0, y0, x1, y1]`), `fill` (`[r, g, b]`), optional `mask` (base64 1-bit PNG), `cause` |
| `infill` | both | `page` (int), `box` (`[x0, y0, x1, y1]`), `mask` (base64 1-bit PNG), `cause` |
| `merge` | pages | `page` (int), `sliver` (int), `cause` (`slice` or `halved`) |
| `divide` | pages | `pages` (`int >= 2` for `resliced`, `null` for `stitched`), `cause` (`stitched` or `resliced`) |

Convert (`convert/plan.py:_edits_from_ops`) and rework (`rework.convert_run`) consume `edit.Edit` directly; an invalid or missing edit is `needs_human`.
