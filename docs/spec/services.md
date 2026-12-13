# manga_pipeline spec — Services

Part of the spec; the index is [`SPEC.md`](../../SPEC.md). Update this file in the same change as the behaviour it describes.

## Services

The pipeline talks to Suwayomi (GraphQL) and Kavita (REST) through 1 HTTP layer, which every later service (the metadata sources) uses too. A run has 1 client of each service, so what a client learns (Kavita's token, a service found unreachable) holds for the whole run, and each `Service` keeps 1 pooled HTTP connection manager (`urllib3.PoolManager`) for the run to reuse TCP/TLS connections across requests.

- A request that ends in a network error, a timeout, HTTP 429 or a status of 500 or above is sent again, up to 4 times, after 2, 4, 8 and 16 seconds, or after the seconds its `Retry-After` header names. Suwayomi's own requests are sent again up to 5 times, after 10, 20, 60, 180 and 300 seconds: its library update starves its database pool for minutes at a time, and it then answers late or not at all. Its calls that reach a download source keep the 4 waits above, and a manga's thumbnail, and the ping that tells a hung source from Suwayomi, are sent once more after a network error, a timeout, HTTP 429 or a status of 500 or above: at once, or after the seconds a `Retry-After` names; a thumbnail's timeout is not sent again (a keep-alive socket Suwayomi closed fails the 1st send; a source's missing image answers the same on every try).
- A service is unreachable (SPEC "Parts") when a request still ends, after those retries, in a network error, a timeout or HTTP 429, 502, 503 or 504, or as soon as it answers with a `Retry-After` above 60 seconds. A run that found a service unreachable does not ask it again.
- Any other status of 400 or above is a failure of the request: one of 500 or above (HTTP 500 included) after its retries (on service-wide calls — Suwayomi GraphQL, Kavita auth, library listing and library scan, and the Discord webhook — this also marks the service unreachable for the rest of the run when any retry actually waited (> 0 s), while per-item and source-proxied calls fail only their own call), one below 500 at once.
- A service can have a minimum gap between 2 requests; Suwayomi and Kavita have none.
- Requests carry a browser User-Agent, except MangaDex's, which name the client (`manga-pipeline`): MangaDex answers a browser one with a bot check, and Discord's (below).
- A reply read as JSON that is not JSON (a bot check's HTML page, say) is a failure of the request, naming the service, the status and the content type.
- Every request is logged at DEBUG. No log line or error message carries a secret: the value of a query parameter whose name contains `key`, `token`, `secret`, `pass`, `auth` or `sig`, in any case, is replaced. A service whose URL is a secret whole shows it under a fixed name instead.

`smoke` checks both services with reads only: it prints the size of Suwayomi's library, its source count and 1 manga's chapters, then Kavita's libraries, the series count of `kavita.library_id` and 1 series' files after path mapping, with whether each mapped path exists; a mapped path that does not exist fails the check. It tries both services whatever the first one answers, and exits 1 when either check fails. `smoke --all` also searches MangaBaka, MangaUpdates, MangaDex and AniList once each and runs `claude --version` (skipped where `junk.claude_path` is not installed); any failure fails the check.

### Suwayomi

- The API takes no credentials.
- A GraphQL reply that carries `errors` is a failure, though its HTTP status is 200.
- 4 calls make Suwayomi reach a download source: searching a source, fetching a manga's chapter list, fetching a chapter's page list, and fetching a page. In the 3 GraphQL ones, an error raised while the query ran means the source is unavailable, not that the call failed: it carries a `path`, or the reply carries non-null `data` (Suwayomi reports the source's own answers without a `path`: `HTTP error 404` for a manga the site no longer has, `No chapters found`); an error without a `path` in a reply with no or null `data` (the query itself is wrong) is a failure. A page that Suwayomi answers with HTTP 500 after its retries means the source is unavailable. A timeout of those 4 is not retried: Suwayomi is asked a query that reads its database (the library's size), and when it answers, the source is unavailable; when it does not answer, or answers with an error, Suwayomi is unreachable.
- The reader API serves a chapter's pages with no download (SPEC "Source review"): `fetchChapterPages` gives the chapter's page URLs, relative to Suwayomi's base URL, and a GET of each gives the page's bytes, which Suwayomi fetches from the source as its reader does. Nothing is queued or written to the downloads folder; the source serves what it serves now, which can differ from what a download gave.
- A manga is put in or taken out of Suwayomi's library with `updateManga` (`patch: {inLibrary}`); only `source switch`, `source new`, `source retire` and `source migrate` do so.
- The library is read 50 manga at a time, in id order, each query starting after the last id read (a manga added or removed meanwhile shifts nothing), and chapters per manga; the whole library is never asked for in 1 query.
- A manga Suwayomi does not hold is reported as absent, not as an error.
- Taking chapters off the download queue reads the queue first and sends only the chapters in it, and nothing when none is: Suwayomi waits for each chapter it is sent to leave the queue, and times out on one not in it now (a finished download has left it).
- A download lies at `<source display name>/<manga title>/<chapter>.cbz`, where `<chapter>` is `<scanlator>_<chapter name>`, or the chapter name alone when the chapter has no scanlator. Each of the 3 parts is made a valid file name the way Suwayomi does it: leading and trailing dots and spaces are removed (nothing left gives `(invalid)`); control characters, DEL and `" * / : < > ? \ |` become `_`; the result is cut to 240 UTF-16 units and 240 UTF-8 bytes, never inside a character.

### Discord

- `export` and `watch` post the queued reports (SPEC "Needs human") to the webhook `notify.discord_webhook`, a secret whole (its token is part of its path): every log line and error message names it `discord webhook`.
- A post is JSON `content` with `allowed_mentions` parsing nothing and the suppress-embeds flag; any 2xx answers it. It waits at most 10 seconds and is retried once, so a silent Discord holds `export` briefly; posts are at least 1 second apart. The User-Agent is `manga_pipeline`.

### Kavita

- The API key is exchanged for a token, kept for the run. A call answered 401 gets 1 new token and 1 more try; a second 401 makes Kavita unreachable, with 1 warning. A 401 from authenticate, or a second 401, is Kavita refusing the API key: an incident (SPEC "Needs human").
- A series Kavita answers with 404 or an empty reply is gone.
- Kavita reports file paths in its own mount. `paths.kavita_path_map` (Kavita path prefix to local path prefix) turns each into a local path: the longest prefix that ends on a path boundary wins, case counts, and a path under no prefix is an error. A prefix counts without its trailing `/`; 2 entries giving the same prefix are refused (SPEC "Preflight"). Every path from Kavita goes through it.
- A series' folder is the single folder that holds its files, never the folder Kavita records for the series (for a series under a shared top folder that is the top folder). A series whose files lie in no folder, in 2 or more, or directly in one of a library's own folders has no usable folder.
- A library scan is requested, never awaited: Kavita runs them later, so a file just published is not indexed when the request returns.
- A library's series are listed in name order.
