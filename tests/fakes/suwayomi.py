"""FakeSuwayomi: the Suwayomi client with its narrow calls answered from memory and a temp downloads folder.

It models what the pipeline must cope with (local library `suwayomi/suwayomi-downloads.md`): a CBZ appears under its
final name before the chapter is flagged downloaded; the flag changes only through the API, so a file removed from the
folder directly stays flagged; enqueueing a flagged chapter whose file is gone downloads it again; a finished
download leaves the queue, a failed one stays in it as ERROR; a chapter new on the source is listed only once the
manga's chapter list is fetched.
"""

import copy
import io
import zipfile
import zlib
from pathlib import Path

from PIL import Image

from manga_pipeline.clients import suwayomi

from tests.fakes.http import NoNetwork


def page(number, seed=""):
    """Return a small real page image (PNG bytes, 16 x 24) of vertical bars, set by its number and seed.

    Every row has high contrast (never treated as blank by Cleanup), distinct (number, seed) gives distinct pHash and
    bytes, and row 0 equals row 23 so consecutive pages of a chapter match cleanly in strip tests.
    """
    h = zlib.crc32(f"{number} {seed}".encode())
    shade = 40 + (h % 80)
    dark = (shade, shade, 255 - shade)
    light = (min(255, shade + 120), min(255, shade + 120), max(0, 120 - shade))
    # 16-column pattern: force alternating edges + seeded bits so every row is high-contrast and pHash varies by seed.
    cols = [bool((h >> x) & 1) for x in range(16)]
    if sum(cols) < 5 or sum(cols) > 11:
        cols = [((x + h) % 2 == 0) for x in range(16)]
    im = Image.new("RGB", (16, 24), dark)
    px = im.load()
    assert px is not None
    for x, is_light in enumerate(cols):
        if is_light:
            for y in range(24):
                px[x, y] = light
    # Subtle seeded top-to-bottom variation only in 2 interior rows? No: keep uniform vertically for smooth joins.
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


def cbz(pages=3, comicinfo=None):
    """Return the bytes of a small CBZ: `pages` small page images (page) and, when given, a ComicInfo.xml."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for number in range(1, pages + 1):
            archive.writestr(f"{number:03}.png", page(number))
        if comicinfo is not None:
            archive.writestr("ComicInfo.xml", comicinfo)
    return data.getvalue()


class FakeSuwayomi(suwayomi.Suwayomi):
    def __init__(self, mangas_root):
        """mangas_root: the folder that holds the source folders (Suwayomi's <downloads>/mangas)."""
        super().__init__("http://suwayomi.invalid", NoNetwork("suwayomi"))
        self.mangas_root = Path(mangas_root)
        self.source_rows, self.manga_rows, self.chapter_rows = {}, {}, {}
        self.unlisted = {}  # chapter rows the source has and Suwayomi has not listed yet
        self.queue = []  # [{state, tries, progress, chapter id}], in queue order
        self.downloader = "STOPPED"
        self.unavailable = set()  # ids of the sources whose site is down
        self.writes = []  # every write call, in order
        self._next_id = 100
        self.thumbnails = {}  # manga id: image bytes (none: Suwayomi cannot serve it)
        self.page_bytes = {}  # chapter id: [page bytes] its reader serves (set_pages)

    # --- building state

    def add_source(self, name, lang="en"):
        source_id = str(self._new_id())
        display = f"{name} ({lang.upper()})"
        self.source_rows[source_id] = {"id": source_id, "name": name, "lang": lang, "displayName": display}
        return source_id

    def add_manga(self, title, source_id, *, in_library=True, status="ONGOING", description=None):
        manga_id = self._new_id()
        self.manga_rows[manga_id] = {
            "id": manga_id,
            "title": title,
            "status": status,
            "url": f"/manga/{manga_id}",
            "description": description,
            "inLibrary": in_library,
            "sourceId": source_id,
            "trackRecords": {"nodes": []},
        }
        return manga_id

    def add_tracker(self, manga_id, tracker_id, remote_id):
        """Add a tracker record of a manga (Suwayomi's tracker ids: AniList 2, MangaUpdates 7)."""
        self.manga_rows[manga_id]["trackRecords"]["nodes"].append({"trackerId": tracker_id, "remoteId": remote_id})

    def add_chapter(self, manga_id, name, scanlator=None, number=None, *, listed=True):
        """Add a chapter of the manga, not downloaded.

        number defaults to its place in the manga. listed=False: the source has it, and Suwayomi lists it only after
        fetch_manga_and_chapters.
        """
        chapter_id = self._new_id()
        rows = [*self.chapter_rows.values(), *self.unlisted.values()]
        order = 1 + sum(c["mangaId"] == manga_id for c in rows)
        (self.chapter_rows if listed else self.unlisted)[chapter_id] = {
            "id": chapter_id,
            "mangaId": manga_id,
            "name": name,
            "scanlator": scanlator,
            "chapterNumber": float(order if number is None else number),
            "sourceOrder": order,
            "isDownloaded": False,
            "pageCount": -1,
            "uploadDate": "1700000000000",
            "url": f"/chapter/{chapter_id}",
            "realUrl": f"https://source.invalid/chapter/{chapter_id}",
        }
        return chapter_id

    def set_pages(self, chapter_id, pages):
        """Set the pages the source serves for a chapter through the reader API: [image bytes], in reading order."""
        self.page_bytes[chapter_id] = list(pages)

    def path(self, chapter_id):
        """Where Suwayomi writes the chapter's CBZ: built by the client's own 3 name helpers."""
        chapter = self.chapter_rows[chapter_id]
        manga = self.manga_rows[chapter["mangaId"]]
        return (
            self.mangas_root
            / suwayomi.source_folder(self.source_rows[manga["sourceId"]]["displayName"])
            / suwayomi.manga_folder(manga["title"])
            / suwayomi.chapter_file(chapter["scanlator"], chapter["name"])
        )

    # --- what Suwayomi's downloader does between 2 runs of the pipeline

    def begin_download(self, chapter_id, data=b"PK half-written"):
        """Start writing the chapter as the downloader does.

        The CBZ is visible, incomplete, and the chapter is not flagged.
        """
        self._entry(chapter_id)["state"] = "DOWNLOADING"
        self._write(chapter_id, data)

    def finish_downloads(self, data=None):
        """Every queued or downloading chapter is written (data, or a small CBZ), flagged and leaves the queue."""
        for entry in [e for e in self.queue if e["state"] in ("QUEUED", "DOWNLOADING")]:
            self._write(entry["chapter"], cbz() if data is None else data)
            self.chapter_rows[entry["chapter"]]["isDownloaded"] = True
            self.queue.remove(entry)

    def fail_download(self, chapter_id, tries=3):
        """Fail the download: it stays in the queue as ERROR and nothing is flagged."""
        self._entry(chapter_id).update(state="ERROR", tries=tries)

    # --- the client's calls

    def ping(self):
        pass

    def library_size(self):
        return sum(m["inLibrary"] for m in self.manga_rows.values())

    def library_manga(self):
        for manga_id in sorted(self.manga_rows):
            if self.manga_rows[manga_id]["inLibrary"]:
                yield self._manga(manga_id)

    def manga(self, manga_id):
        _int_id(manga_id)
        return self._manga(manga_id) if manga_id in self.manga_rows else None

    def chapters(self, manga_id):
        _int_id(manga_id)
        rows = [c for c in self.chapter_rows.values() if c["mangaId"] == manga_id]
        return copy.deepcopy(sorted(rows, key=lambda c: c["sourceOrder"]))

    def chapter(self, chapter_id):
        _int_id(chapter_id)
        row = self.chapter_rows.get(chapter_id)
        return copy.deepcopy(row)

    def thumbnail(self, manga_id):
        _int_id(manga_id)
        return self.thumbnails.get(manga_id)

    def download_queue(self):
        queue = [
            {
                "state": e["state"],
                "tries": e["tries"],
                "progress": e["progress"],
                "position": position,
                "chapter": {"id": e["chapter"], "mangaId": self.chapter_rows[e["chapter"]]["mangaId"]},
            }
            for position, e in enumerate(self.queue)
        ]
        return {"state": self.downloader, "queue": queue}

    def sources(self):
        return copy.deepcopy(list(self.source_rows.values()))

    def enqueue(self, chapter_ids):
        """Queue the chapters as Suwayomi does.

        A chapter already queued is skipped; so is one flagged with its file in place; one flagged whose file is gone is
        queued again.
        """
        ids = [_int_id(i) for i in chapter_ids]
        self.writes.append(("enqueue", ids))
        for chapter_id in ids:
            queued = any(e["chapter"] == chapter_id for e in self.queue)
            in_place = self.chapter_rows[chapter_id]["isDownloaded"] and self.path(chapter_id).exists()
            if not queued and not in_place:
                self.queue.append({"state": "QUEUED", "tries": 0, "progress": 0.0, "chapter": chapter_id})

    def delete_downloaded(self, chapter_ids):
        """As Suwayomi: the file goes (a missing one is no error), emptied folders go, the flag is cleared."""
        ids = [_int_id(i) for i in chapter_ids]
        self.writes.append(("delete_downloaded", ids))
        for chapter_id in ids:
            path = self.path(chapter_id)
            path.unlink(missing_ok=True)
            for folder in (path.parent, path.parent.parent):
                if folder.is_dir() and not any(folder.iterdir()):
                    folder.rmdir()
            self.chapter_rows[chapter_id]["isDownloaded"] = False

    def dequeue(self, chapter_ids):
        """As Suwayomi: the chapters leave the queue; one not queued is no error."""
        ids = [_int_id(i) for i in chapter_ids]
        self.writes.append(("dequeue", ids))
        self.queue = [e for e in self.queue if e["chapter"] not in ids]

    def start_downloader(self):
        self.writes.append(("start_downloader",))
        self.downloader = "STARTED"

    def search_source(self, source_id, title):
        """Return the source's manga whose title contains `title`, whatever the case."""
        if not isinstance(source_id, str):
            msg = f"search_source: source_id must be str, got {type(source_id).__name__}"
            raise TypeError(msg)
        self.writes.append(("search_source", source_id, title))
        self._check_source(source_id)
        rows = self.manga_rows.values()
        hits = [m["id"] for m in rows if m["sourceId"] == source_id and title.casefold() in m["title"].casefold()]
        return [self._manga(manga_id) for manga_id in sorted(hits)]

    def fetch_manga_and_chapters(self, manga_id):
        _int_id(manga_id)
        self.writes.append(("fetch_manga_and_chapters", manga_id))
        self._check_source(self.manga_rows[manga_id]["sourceId"])
        for chapter_id in [i for i, c in self.unlisted.items() if c["mangaId"] == manga_id]:
            self.chapter_rows[chapter_id] = self.unlisted.pop(chapter_id)
        return {"manga": self._manga(manga_id), "chapters": self.chapters(manga_id)}

    def set_in_library(self, manga_id, *, in_library):
        self.writes.append(("set_in_library", manga_id, in_library))
        _int_id(manga_id)
        self.manga_rows[manga_id]["inLibrary"] = in_library

    def chapter_pages(self, chapter_id):
        """As Suwayomi's reader: the page URLs of a chapter whose pages were set; nothing is downloaded."""
        _int_id(chapter_id)
        self.writes.append(("chapter_pages", chapter_id))
        chapter = self.chapter_rows[chapter_id]
        self._check_source(self.manga_rows[chapter["mangaId"]]["sourceId"])
        base = f"/api/v1/manga/{chapter['mangaId']}/chapter/{chapter['sourceOrder']}/page"
        return [f"{base}/{n}" for n in range(len(self.page_bytes[chapter_id]))]

    def page(self, url):
        """Return the bytes of a page URL chapter_pages gave."""
        if not url.startswith("/api/v1/"):
            msg = f"FakeSuwayomi.page: URL must start with '/api/v1/', got {url!r}"
            raise ValueError(msg)
        _, manga_id, _, order, _, n = url.removeprefix("/api/v1/").split("/")
        self._check_source(self.manga_rows[int(manga_id)]["sourceId"])
        (chapter_id,) = [
            i for i, c in self.chapter_rows.items() if c["mangaId"] == int(manga_id) and c["sourceOrder"] == int(order)
        ]
        return self.page_bytes[chapter_id][int(n)]

    # --- internals

    def _new_id(self):
        self._next_id += 1
        return self._next_id

    def _manga(self, manga_id):
        row = self.manga_rows[manga_id]
        return copy.deepcopy({**row, "source": self.source_rows.get(row["sourceId"])})

    def _check_source(self, source_id):
        if source_id in self.unavailable:
            msg = f"No route to host (source {source_id})"
            raise suwayomi.SourceUnavailableError(msg)

    def _entry(self, chapter_id):
        for entry in self.queue:
            if entry["chapter"] == chapter_id:
                return entry
        msg = f"FakeSuwayomi: chapter {chapter_id} is not in the download queue"
        raise AssertionError(msg)

    def _write(self, chapter_id, data):
        path = self.path(chapter_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def _int_id(value):
    """As Suwayomi: an id variable is Int!, so a missing or non-int one is a GraphQL error, not an empty answer."""
    if type(value) is not int:
        raise suwayomi.GraphQLError([{"message": f"Variable '$id' has an invalid value: {value!r}"}])
    return value
