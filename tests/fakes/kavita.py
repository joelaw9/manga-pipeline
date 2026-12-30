"""FakeKavita: the Kavita client with its narrow calls answered from memory, and scans that index a temp library.

It models what the pipeline must cope with (local library `kavita-scanning.md`):
- a scan matches a file to a series by the file's ComicInfo Series (or LocalizedSeries) against the series' names,
  with Kavita's own normalising; a file that matches none of a series' names is not indexed into it, it becomes or
  joins another series;
- a series left with no file is deleted, so a series whose files all carry another name comes back under a new id;
- a scan is only requested: nothing changes until Kavita runs it (here: until the test calls run_scans());
- lowestFolderPath is the common parent of the series' files (the library root for a series spanning 2 top folders);
  folderPath is the top folder under the library root, shared by every series below it;
- with `stale_sizes` set, a scan keeps the old size of a file replaced under the same name; a file whose modified time
  is the one it last indexed is not re-read and keeps its old size (kavita-scanning.md);
- a file replaced under the same name keeps its chapter, file id and reading progress only while its ComicInfo Volume
  is unchanged; a changed volume, like a new name, gets a new chapter with no progress; every file a scan re-reads
  (new, or modified since) gets a later chapter lastModifiedUtc (kavita-scanning.md);
- reading progress is written for the API key's user: save_progress, mark_read;
- a series DTO tells only whether the series has a cover (hasCoverImage); the cover reply names its file in its
  Content-Disposition header: series<id>.<ext> for an upload, a chapter's or volume's file for a scan's (set_cover);
- refresh_covers is recorded in writes (it changes no cover);
- with `refuse_key` set, every call is refused as the real client refuses a 401 from authenticate (`refused` set), and
  recorded in `refused_calls`.

Simpler than Kavita: every file is its own chapter in 1 volume per series, and a file with no ComicInfo Series takes
its folder's name (Kavita parses the file name first).
"""

import copy
import os
import posixpath
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

from manga_pipeline.clients import http, kavita

from tests.fakes.http import NoNetwork, reply

IMAGES = (".jpg", ".jpeg", ".png", ".webp", ".avif", ".gif")
_NORMALIZE_KEEP = frozenset("0123456789+!\uff0a\uff01\uff0b")


def _normalize(text: str) -> str:
    """Independent test oracle for Kavita's series-name normalization (BMP Unicode L* + 0-9, +, !, fullwidth)."""
    return "".join(
        c for c in text if ord(c) <= 0xFFFF and (unicodedata.category(c).startswith("L") or c in _NORMALIZE_KEEP)
    ).lower()


def _series_names(row: dict) -> list[str]:
    """Independent test oracle for a Kavita series DTO's searchable names."""
    return [row[k] for k in ("name", "localizedName", "originalName") if row.get(k)]


def _is_comicinfo(member: str) -> bool:
    """Independent test oracle for Kavita's ComicInfo.xml archive entry filter."""
    if not member or member.endswith("/"):
        return False
    parts = member.replace("\\", "/").split("/")
    if parts[0] == "__MACOSX" or any(p.startswith(".") for p in parts):
        return False
    return parts[-1].lower() == "comicinfo.xml"


class FakeKavita(kavita.Kavita):
    def __init__(self, libraries, path_map):
        """Store the libraries and the path map, with no series yet.

        libraries: {library id: its folder as Kavita sees it}; path_map: Kavita prefix to local prefix, so each library
        folder is a real (temp) folder.
        """
        super().__init__("http://kavita.invalid", "fake-key", path_map, NoNetwork("kavita"))
        self.library_folders = {library_id: folder.rstrip("/") for library_id, folder in libraries.items()}
        self.series_rows = {}  # series id: DTO
        self.metadata_rows = {}  # series id: series metadata (webLinks, ...)
        self.covers = {}  # series id: the cover image Kavita serves
        self.cover_files = {}  # series id: that image's file name
        self.files = {}  # Kavita file path: {series, id, chapter, bytes, pages, pagesRead}
        self.stale_sizes = False
        self.writes = []  # every write call (scan requests, metadata, series, cover), in order
        self.pending = []  # scan requests Kavita has not run yet
        self.next_id = 1000  # the last series id handed out; the next series gets 1 more
        self._clock = 0  # Kavita's own clock: lastModifiedUtc values
        self.refuse_key = False
        self.refused_calls = []  # the calls refused while refuse_key was set

    # --- building state

    def add_series(self, name, folder, library_id=None, localized="", original=None):
        """Add a series Kavita already holds, with every CBZ now in <library folder>/<folder> indexed into it.

        Indexed whatever the files say. folder may be nested ("Local/Name"). Returns the series id.
        """
        library_id = next(iter(self.library_folders)) if library_id is None else library_id
        series_id = self._add(library_id, name, f"{self.library_folders[library_id]}/{folder}", localized, original)
        for path in self._cbz_in(self.series_rows[series_id]["lowestFolderPath"]):
            self._index(series_id, path, {})
        return series_id

    def set_cover(self, series_id, file_name, image):
        """Give a series a cover: its file is series<id>.<ext> for an upload, v<volume>_c<chapter>.<ext> for a scan."""
        self.series_rows[series_id]["hasCoverImage"] = True
        self.covers[series_id], self.cover_files[series_id] = image, file_name

    # --- the client's calls

    def libraries(self):
        self._asked("libraries")
        return [{"id": i, "name": f"Library {i}", "folders": [f]} for i, f in self.library_folders.items()]

    def series_in_library(self, library_id):
        self._asked("series_in_library")
        return copy.deepcopy([s for s in self.series_rows.values() if s["libraryId"] == library_id])

    def series(self, series_id):
        self._asked("series")
        return copy.deepcopy(self.series_rows.get(series_id))

    def metadata(self, series_id):
        self._asked("metadata")
        return copy.deepcopy(self.metadata_rows.setdefault(series_id, {"seriesId": series_id, "webLinks": ""}))

    def update_metadata(self, metadata):
        """As Kavita: the whole metadata replaced; >1 changed list field fails; a list entry's id 0 gets an id."""
        self._asked("update_metadata")
        metadata = copy.deepcopy(metadata)
        stored = self.metadata_rows.get(metadata["seriesId"], {})
        list_keys = {
            k for k in (*stored, *metadata) if isinstance(stored.get(k), list) or isinstance(metadata.get(k), list)
        }
        changed_lists = [k for k in sorted(list_keys) if (stored.get(k) or []) != (metadata.get(k) or [])]
        if len(changed_lists) > 1:
            msg = f"Could not update metadata: changed {len(changed_lists)} lists ({', '.join(changed_lists)})"
            raise http.HttpError(500, "http://kavita.invalid/api/Series/metadata", msg.encode())
        for value in metadata.values():
            for entry in value if isinstance(value, list) else []:
                if isinstance(entry, dict) and entry.get("id") == 0:
                    entry["id"] = self._new_id()
        self.writes.append(("metadata", metadata["seriesId"]))
        self.metadata_rows[metadata["seriesId"]] = metadata

    def update_series(self, series, **changes):
        """As Kavita: the series as sent, after Kavita's guard against orphaned files.

        A change of the name, then of the localized name, is refused (HTTP 400) when the name it drops names a folder
        of the series' files and the series' other stored names (name or localized, and original) do not hold it.
        """
        self._asked("update_series")
        missing = [f for f in kavita.UPDATE_SERIES_FIELDS if f not in series]
        if missing:
            msg = f"series reply lacks required field(s): {', '.join(missing)}"
            raise kavita.ReplyError(msg)
        row = self.series_rows[series["id"]]
        for field, other, text in (
            (
                "name",
                "localizedName",
                b'"Changing this name would split files that are currently merged into this series"',
            ),
            (
                "localizedName",
                "name",
                b'"Changing this localized name would split files that are currently merged into this series"',
            ),
        ):
            if field in changes and self._orphans(series["id"], row.get(field), changes[field], row.get(other), row):
                raise http.HttpError(400, "https://kavita.test/api/Series/update", text)
            if field == "name" and "name" in changes:
                row = {**row, "name": changes["name"]}  # the localized name's check sees the name as changed
        self.writes.append(("series", series["id"], dict(changes)))
        self.series_rows[series["id"]].update(changes)

    def _orphans(self, series_id, dropped, proposed, other, row):
        dropped = _normalize(dropped or "")
        if not dropped or dropped == _normalize(proposed or ""):
            return False
        if dropped in (_normalize(other or ""), _normalize(row.get("originalName") or "")):
            return False
        segments = {s for path, f in self.files.items() if f["series"] == series_id for s in path.split("/")[:-1]}
        return any(_normalize(s) == dropped for s in segments)

    def upload_cover(self, series_id, image):
        self._asked("upload_cover")
        self.writes.append(("cover", series_id))
        self.set_cover(series_id, f"series{series_id}.png", image)
        super().upload_cover(series_id, image)

    def series_cover(self, series_id):
        """As the client, on `_call`'s reply; nothing is cached, as each run has a client of its own."""
        self._asked("series_cover")
        self._cover_cache.clear()
        return super().series_cover(series_id)

    def _call(self, method, path, json=None, *, mark_down_on_5xx=False):
        """Answer the 2 cover requests as Kavita does; any other request means the fake misses an override."""
        if (method, path) == ("POST", "/api/Upload/series"):
            return reply({})
        if method == "GET" and path.startswith("/api/Image/series-cover?seriesId="):
            series_id = int(path.partition("=")[2])
            if series_id not in self.covers:
                raise http.HttpError(404, f"http://kavita.invalid{path}", b"")
            name = self.cover_files[series_id]
            disposition = f"attachment; filename={name}; filename*=UTF-8''{name}"
            return reply(self.covers[series_id], {"Content-Disposition": disposition})
        return super()._call(method, path, json, mark_down_on_5xx=mark_down_on_5xx)

    def volumes(self, series_id):
        self._asked("volumes")
        files = {path: f for path, f in sorted(self.files.items()) if f["series"] == series_id}
        if not files:
            return []
        volume_id = series_id * 10
        chapters = [
            {
                "id": f["chapter"],
                "volumeId": volume_id,
                "pages": f["pages"],
                "pagesRead": f["pagesRead"],
                "lastModifiedUtc": f["modified"],
                "files": [{"id": f["id"], "filePath": path, "bytes": f["bytes"], "pages": f["pages"]}],
            }
            for path, f in files.items()
        ]
        return [{"id": volume_id, "chapters": chapters}]

    def scan_library(self, library_id):
        self._asked("scan_library")
        self.writes.append(("scan_library", library_id))
        self.pending.append(library_id)

    def save_progress(self, series_id, volume_id, chapter_id, page):
        self._asked("save_progress")
        if series_id not in self.series_rows or volume_id != series_id * 10:
            msg = f"FakeKavita.save_progress: invalid series_id={series_id!r} / volume_id={volume_id!r}"
            raise ValueError(msg)
        file = next((f for f in self.files.values() if f["chapter"] == chapter_id and f["series"] == series_id), None)
        if file is None:
            msg = f"FakeKavita.save_progress: chapter {chapter_id!r} not in series {series_id!r}"
            raise ValueError(msg)
        self.writes.append(("progress", chapter_id, page))
        file["pagesRead"] = min(page, file["pages"])

    def mark_read(self, series_id, chapter_ids):
        self._asked("mark_read")
        if series_id not in self.series_rows:
            msg = f"FakeKavita.mark_read: unknown series_id={series_id!r}"
            raise ValueError(msg)
        ids = tuple(chapter_ids)
        self.writes.append(("read", ids))
        for file in self.files.values():
            if file["series"] == series_id and file["chapter"] in ids:
                file["pagesRead"] = file["pages"]

    def refresh_covers(self, library_id, series_id):
        self._asked("refresh_covers")
        self.writes.append(("refresh_covers", library_id, series_id))

    def _asked(self, call):
        if self.refuse_key:
            self.refused_calls.append(call)
            msg = "HTTP 401 from authenticate: the API key was refused"
            raise self._refused(msg)

    # --- the scan model

    def run_scans(self):
        """Kavita runs the library scans requested so far, in order. Until then a request has changed nothing."""
        requests, self.pending = self.pending, []
        for library_id in requests:
            self._scan(library_id)

    def _scan(self, library_id):
        """Index again every CBZ in the library, each into the series its name matches.

        Then delete every series of the library left with no file, and move the others' folders to where their files
        are.
        """
        top = self.library_folders[library_id]
        on_disk = [self._kavita_path(folder) for folder, _, _ in os.walk(self.local_path(top))]
        indexed = [p.rpartition("/")[0] for p in self.files if p.startswith(top + "/")]
        # a folder renamed only in case: its files are the new folder's (a case-insensitive disk still opens the old)
        by_case = {d.lower(): d for d in on_disk}
        recased = {f: by_case[f.lower()] for f in indexed if f not in on_disk and f.lower() in by_case}
        for folder in sorted({*on_disk, *indexed} - set(recased)):
            before = {path: self.files.pop(path) for path in [*self.files] if path.rpartition("/")[0] == folder}
            before.update(
                {
                    folder + "/" + path.rpartition("/")[2]: self.files.pop(path)
                    for path in [*self.files]
                    if recased.get(path.rpartition("/")[0]) == folder
                }
            )
            for path in self._cbz_in(folder):
                name, localized = _names_in(self.local_path(path), folder.rpartition("/")[2])
                series_id = self._series_named(library_id, name, localized)
                if series_id is None:
                    series_id = self._add(library_id, name, folder, localized or "", None)
                self._index(series_id, path, before)
        folders = {}
        for path, file in self.files.items():
            folders.setdefault(file["series"], set()).add(path.rpartition("/")[0])
        for series_id in [i for i, s in self.series_rows.items() if s["libraryId"] == library_id]:
            if series_id not in folders:
                del self.series_rows[series_id]
            else:
                lowest = posixpath.commonpath(sorted(folders[series_id]))
                self.series_rows[series_id].update(self._folder_fields(library_id, lowest))

    def _series_named(self, library_id, name, localized):
        wanted = {_normalize(n) for n in (name, localized) if n}
        for series_id, row in self.series_rows.items():
            if row["libraryId"] == library_id and wanted & {_normalize(n) for n in _series_names(row)}:
                return series_id
        return None

    def _index(self, series_id, path, before):
        """Index 1 file into a series.

        A file the series held before the scan under the same volume keeps its ids and reading progress, and with
        stale_sizes, or when not re-read (its modified time is the one indexed), its old size; a re-read file's chapter
        gets a later lastModifiedUtc.
        """
        local = self.local_path(path)
        try:
            with zipfile.ZipFile(local) as archive:
                pages = sum(name.lower().endswith(IMAGES) for name in archive.namelist())
        except zipfile.BadZipFile:
            return  # Kavita lists it as a media error and indexes nothing
        old = before.get(path)
        volume = _volume_in(local)
        kept = old if old is not None and old["series"] == series_id and old["volume"] == volume else None
        mtime = local.stat().st_mtime_ns
        reread = kept is None or kept["mtime"] != mtime
        self._clock += reread
        self.files[path] = {
            "series": series_id,
            "id": kept["id"] if kept is not None else self._new_id(),
            "chapter": kept["chapter"] if kept is not None else self._new_id(),
            "bytes": kept["bytes"] if kept is not None and (self.stale_sizes or not reread) else local.stat().st_size,
            "pages": pages,
            "pagesRead": kept["pagesRead"] if kept is not None else 0,
            "volume": volume,
            "mtime": mtime,
            "modified": self._stamp() if reread or kept is None else kept["modified"],
        }

    def _add(self, library_id, name, folder, localized, original):
        series_id = self._new_id()
        self.series_rows[series_id] = {
            "id": series_id,
            "name": name,
            "nameLocked": False,
            "localizedName": localized,
            "localizedNameLocked": False,
            "originalName": original or name,
            "sortName": name,
            "sortNameLocked": False,
            "hasCoverImage": False,
            "coverImageLocked": False,
            "aniListId": 0,
            "malId": 0,
            "mangaBakaId": 0,
            "cbrId": 0,
            "comicVineId": 0,
            "hardcoverId": 0,
            "metronId": 0,
            "metadataProviderOverride": 0,
            "libraryId": library_id,
            **self._folder_fields(library_id, folder),
        }
        return series_id

    def _folder_fields(self, library_id, lowest):
        """Return folderPath and lowestFolderPath of a series whose files' common parent is `lowest`."""
        root = self.library_folders[library_id]
        top = lowest[len(root) + 1 :].split("/")[0]
        return {"folderPath": f"{root}/{top}" if top else root, "lowestFolderPath": lowest}

    def _cbz_in(self, folder):
        """Kavita paths of the CBZ files directly in a Kavita folder, sorted; none when the folder is missing."""
        local_dir = self.local_path(folder)
        if not local_dir.is_dir():
            return []
        return sorted(f"{folder}/{e.name}" for e in os.scandir(local_dir) if e.is_file() and e.name.endswith(".cbz"))

    def _kavita_path(self, local):
        """Return a local folder as Kavita sees it (the reverse of local_path, for folders under a library root)."""
        for root in self.library_folders.values():
            local_root = self.local_path(root)
            if os.path.commonpath([local_root, local]) == str(local_root):
                rest = os.path.relpath(local, local_root).replace(os.sep, "/")
                return root if rest == "." else f"{root}/{rest}"
        msg = f"FakeKavita: {local} is under no library folder"
        raise AssertionError(msg)

    def _stamp(self):
        """Kavita's lastModifiedUtc now: 7 fractional digits, as Kavita writes it; 1 second a re-read."""
        c = self._clock
        return f"2026-01-01T{c // 3600:02d}:{c // 60 % 60:02d}:{c % 60:02d}.0000000"

    def _new_id(self):
        self.next_id += 1
        return self.next_id


def _first_comicinfo(z: zipfile.ZipFile) -> bytes | None:
    """Return the first ComicInfo.xml member in archive entry order (matching Kavita's FirstOrDefault scan)."""
    member = next((n for n in z.namelist() if _is_comicinfo(n)), None)
    return None if member is None else z.read(member)


def _volume_in(local):
    """Return the ComicInfo Volume a scan reads from a CBZ, or None."""
    try:
        with zipfile.ZipFile(local) as archive:
            raw = _first_comicinfo(archive)
            if raw is None:
                return None
            return (ET.fromstring(raw).findtext("Volume") or "").strip() or None  # noqa: S314  # test data: a ComicInfo.xml a test or the program under test wrote
    except (KeyError, zipfile.BadZipFile, ET.ParseError):
        return None


def _names_in(local, folder_name):
    """Return (Series, LocalizedSeries) a scan reads from a CBZ.

    Its ComicInfo.xml values, the folder's name for Series when the file has none.
    """
    try:
        with zipfile.ZipFile(local) as archive:
            raw = _first_comicinfo(archive)
            if raw is None:
                return folder_name, None
            root = ET.fromstring(raw)  # noqa: S314  # test data: a ComicInfo.xml a test or the program under test wrote
    except (KeyError, zipfile.BadZipFile, ET.ParseError):
        return folder_name, None
    return (root.findtext("Series") or "").strip() or folder_name, (root.findtext("LocalizedSeries") or "").strip()
