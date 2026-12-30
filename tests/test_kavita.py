"""clients.kavita: the token and the 401 rule, the reads, the scan requests, path mapping and a series' folder.

SPEC "Services".
"""

import logging
import os
from pathlib import Path

import pytest

from manga_pipeline.clients import http, kavita
from manga_pipeline.errors import Unreachable

from tests import base_cfg
from tests.builders import kavita_series
from tests.fakes.http import CannedService, Clock, Each, Reply, Transport, http_error, reply
from tests.timing import budget

AUTH = "/api/Plugin/authenticate"
ROOT = "/kavita/library"  # the library folder, as Kavita sees it
LIBRARIES = [{"id": 4, "name": "Manga", "folders": [ROOT]}, {"id": 5, "name": "Books", "folders": ["/books/"]}]


def failure(status, body=b""):
    return http.HttpError(status, "http://kavita.invalid/x", body)


def client(answers=None, path_map=None):
    """Return a client whose requests are answered from `answers`.

    authenticate answers a token unless `answers` says more.
    """
    service = CannedService(
        "kavita", {**(answers or {}), **({} if AUTH in (answers or {}) else {AUTH: {"token": "t1"}})}
    )
    return kavita.Kavita(
        "http://kavita.invalid/", "secret-key", path_map or {"/kavita": "/mnt/share"}, service
    ), service


def cover(file_name, image=b"img"):
    """Return a series-cover reply as Kavita 0.9.2 sends it: the image, its stored file's name in the header."""
    return reply(
        image, {"Content-Disposition": f"attachment; filename={file_name}; filename*=UTF-8''{file_name}"}, "kavita"
    )


def volumes(*paths, read=0):
    """Return a volumes reply: 1 volume, 1 chapter per file path."""
    chapters = [
        {
            "id": 100 + i,
            "volumeId": 7,
            "pages": 10,
            "pagesRead": read,
            "lastModifiedUtc": f"2026-11-15T21:24:02.{i:07d}",
            "files": [{"id": 200 + i, "filePath": p, "bytes": 1000 + i, "pages": 10}],
        }
        for i, p in enumerate(paths)
    ]
    return [{"id": 7, "chapters": chapters}]


# --- token


@budget(load="pure")
def test_first_call_authenticates_as_the_plugin_and_sends_the_token():
    k, service = client({"/api/Library/libraries": LIBRARIES})
    assert k.libraries() == LIBRARIES
    assert service.sent == [
        ("POST", f"{AUTH}?apiKey=secret-key&pluginName=manga-pipeline", None),
        ("GET", "/api/Library/libraries", None),
    ]
    assert service.headers == {"Authorization": "Bearer t1"}


@budget(load="pure")
def test_token_is_kept_for_the_run():
    k, service = client({"/api/Library/libraries": LIBRARIES})
    k.libraries()
    k.libraries()
    assert [path for _, path, _ in service.sent].count("/api/Library/libraries") == 2
    assert len(service.sent) == 3, "SPEC 'Services': the token is kept for the run"


@budget(load="pure")
def test_a_401_gets_1_new_token_and_1_more_try():
    k, service = client(
        {AUTH: Each([{"token": "old"}, {"token": "new"}]), "/api/Library/libraries": Each([failure(401), LIBRARIES])}
    )
    assert k.libraries() == LIBRARIES
    assert [method for method, _, _ in service.sent] == ["POST", "GET", "POST", "GET"]
    assert service.headers == {"Authorization": "Bearer new"}


@budget(load="pure")
def test_a_second_401_makes_kavita_unreachable_with_1_warning(caplog):
    k, service = client({"/api/Library/libraries": Each([failure(401), failure(401)]), "/api/Series/5": {"id": 5}})
    with caplog.at_level(logging.WARNING, logger="manga_pipeline"), pytest.raises(Unreachable) as e:
        k.libraries()
    assert (e.value.service, e.value.reason) == ("kavita", "HTTP 401 after re-authentication")
    sent = len(service.sent)
    with pytest.raises(Unreachable):
        k.series(5)
    assert len(service.sent) == sent, "SPEC 'Services': Kavita is not asked again in the run"
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1, "SPEC 'Services': 1 warning"
    assert "secret-key" not in caplog.text


@budget(load="pure")
def test_a_refused_api_key_makes_kavita_unreachable():
    k, service = client({AUTH: failure(401)})
    with pytest.raises(Unreachable, match="API key was refused"):
        k.libraries()
    assert len(service.sent) == 1


@budget(load="pure")
def test_a_refused_key_is_kept_by_the_client():
    refused_at_authenticate, _ = client({AUTH: failure(401)})
    refused_again, _ = client({"/api/Library/libraries": Each([failure(401), failure(401)])})
    down, _ = client({"/api/Library/libraries": Unreachable("kavita", "HTTP 503")})
    for k in (refused_at_authenticate, refused_again, down):
        with pytest.raises(Unreachable):
            k.libraries()
    assert refused_at_authenticate.refused == "HTTP 401 from authenticate: the API key was refused", (
        "SPEC 'Services': a 401 from authenticate is Kavita refusing the key, kept for its incident"
    )
    assert refused_again.refused == "HTTP 401 after re-authentication", "a second 401 is a refusal too"
    assert down.refused is None, "an unreachable Kavita is not a refused key"


@budget(load="pure")
def test_other_failures_pass_through():
    k, _ = client({"/api/Library/libraries": failure(500, b"boom")})
    with pytest.raises(http.HttpError) as e:
        k.libraries()
    assert e.value.status == 500


@budget(load="pure")
def test_an_unreachable_kavita_is_passed_on():
    k, _ = client({"/api/Library/libraries": Unreachable("kavita", "HTTP 503")})
    with pytest.raises(Unreachable, match="HTTP 503"):
        k.libraries()


# --- reads


@budget(load="pure")
def test_series_in_library_follows_pages(monkeypatch):
    monkeypatch.setattr(kavita, "PAGE_SIZE", 2)
    pages = Each([[{"id": 1}, {"id": 2}], [{"id": 3}]])
    k, service = client({"/api/Series/all-v2": pages})
    assert k.series_in_library(4) == [{"id": 1}, {"id": 2}, {"id": 3}]
    body = {
        "statements": [{"comparison": 0, "field": 19, "value": "4"}],
        "combination": 1,
        "limitTo": 0,
        "sortOptions": {"sortField": 1, "isAscending": True},
    }
    assert service.sent[1:] == [
        ("POST", "/api/Series/all-v2?PageNumber=1&PageSize=2", body),
        ("POST", "/api/Series/all-v2?PageNumber=2&PageSize=2", body),
    ]


@budget(load="pure")
def test_series_in_library_stops_after_an_empty_page(monkeypatch):
    monkeypatch.setattr(kavita, "PAGE_SIZE", 2)
    k, _service = client({"/api/Series/all-v2": Each([[{"id": 1}, {"id": 2}], []])})
    assert k.series_in_library(4) == [{"id": 1}, {"id": 2}]


@budget(load="pure")
def test_series_is_its_dto():
    k, service = client({"/api/Series/12": {"id": 12, "name": "S"}})
    assert k.series(12) == {"id": 12, "name": "S"}
    assert service.sent[-1] == ("GET", "/api/Series/12", None)


@budget(load="pure")
@pytest.mark.parametrize("answer", [failure(404), b"", reply(b"  ")], ids=["404", "empty", "blank"])
def test_series_kavita_no_longer_holds_is_none(answer):
    k, _ = client({"/api/Series/12": answer})
    assert k.series(12) is None, "SPEC 'Services': a 404 or an empty reply means the series is gone"


@budget(load="pure")
def test_series_passes_other_failures_on():
    k, _ = client({"/api/Series/12": failure(500)})
    with pytest.raises(http.HttpError):
        k.series(12)


@budget(load="pure")
def test_a_file_reply_without_its_size_is_an_error_not_a_file_of_unknown_size():
    reply_without_bytes = volumes(f"{ROOT}/S/Ch.1.cbz")
    del reply_without_bytes[0]["chapters"][0]["files"][0]["bytes"]
    k, _ = client({"/api/Series/volumes": reply_without_bytes})
    with pytest.raises(KeyError, match="bytes"):
        k.series_files(12)


@budget(load="pure")
def test_series_files_carry_local_paths_sizes_and_ids():
    k, service = client({"/api/Series/volumes": volumes(f"{ROOT}/S/Ch.1.cbz", f"{ROOT}/S/Ch.2.cbz", read=3)})
    assert k.series_files(12) == [
        {
            "path": Path("/mnt/share/library/S/Ch.1.cbz"),
            "bytes": 1000,
            "pages": 10,
            "file_id": 200,
            "chapter_id": 100,
            "volume_id": 7,
            "pages_read": 3,
            "modified": "2026-11-15T21:24:02.0000000",
        },
        {
            "path": Path("/mnt/share/library/S/Ch.2.cbz"),
            "bytes": 1001,
            "pages": 10,
            "file_id": 201,
            "chapter_id": 101,
            "volume_id": 7,
            "pages_read": 3,
            "modified": "2026-11-15T21:24:02.0000001",
        },
    ]
    assert service.sent[-1] == ("GET", "/api/Series/volumes?seriesId=12", None)


# --- path mapping


@budget(load="pure")
@pytest.mark.parametrize(
    ("path_map", "path", "want"),
    [
        ({"/kavita": "/mnt/share"}, "/kavita/library/S/c1.cbz", "/mnt/share/library/S/c1.cbz"),
        ({"/kavita": "/mnt/share"}, "/kavita", "/mnt/share"),
        ({"/kavita/": "/mnt/share"}, "/kavita/a", "/mnt/share/a"),
        ({"/kavita": "/mnt/a", "/kavita/library": "/mnt/b"}, "/kavita/library/S", "/mnt/b/S"),
        ({"/kavita/library": "/mnt/b", "/kavita": "/mnt/a"}, "/kavita/other/S", "/mnt/a/other/S"),
        ({"/shared/manga": "/shared/manga"}, "/shared/manga/x", "/shared/manga/x"),
    ],
    ids=["prefix", "the-prefix-itself", "trailing-slash", "longest-wins", "shorter-for-the-rest", "identity"],
)
def test_local_path_maps_the_longest_prefix(path_map, path, want):
    k, _ = client(path_map=path_map)
    assert k.local_path(path) == Path(want)


@budget(load="pure")
@pytest.mark.parametrize(
    "path", ["/kavita2/S/c1.cbz", "/Kavita/S/c1.cbz", "/other/S"], ids=["boundary", "case", "none"]
)
def test_path_under_no_prefix_is_an_error(path):
    k, _ = client(path_map={"/kavita": "/mnt/share"})
    with pytest.raises(ValueError, match="under no prefix"):
        k.local_path(path)


# --- series folder


@budget(load="pure")
def test_series_folder_is_the_folder_of_its_files_not_folder_path():
    k, service = client(
        {
            "/api/Series/volumes": volumes(f"{ROOT}/Local/S/c1.cbz", f"{ROOT}/Local/S/c2.cbz"),
            "/api/Library/libraries": LIBRARIES,
        }
    )
    assert k.series_folder(12) == Path("/mnt/share/library/Local/S")
    assert ("GET", "/api/Series/12", None) not in service.sent, "the series DTO (folderPath) is never asked"


@budget(load="pure")
@pytest.mark.parametrize(
    ("paths", "problem"),
    [
        ([], "0 folders"),
        ([f"{ROOT}/A/c1.cbz", f"{ROOT}/B/c2.cbz"], "2 folders"),
        ([f"{ROOT}/c1.cbz"], "directly in the library folder"),
        (["/books/c1.cbz"], "directly in the library folder"),
    ],
    ids=["no-files", "2-folders", "library-root", "another-library-root"],
)
def test_series_without_a_single_folder_below_a_library_has_no_usable_folder(paths, problem):
    k, _ = client({"/api/Series/volumes": volumes(*paths), "/api/Library/libraries": LIBRARIES}, {"/": "/mnt"})
    with pytest.raises(kavita.FolderError, match=problem):
        k.series_folder(12)


@budget(load="pure")
def test_library_folders_are_read_once_per_client():
    k, service = client({"/api/Series/volumes": volumes(f"{ROOT}/S/c1.cbz"), "/api/Library/libraries": LIBRARIES})
    k.series_folder(1)
    k.series_folder(2)
    assert [path for _, path, _ in service.sent].count("/api/Library/libraries") == 1


# --- scans


@budget(load="pure")
def test_scan_library_posts_an_unforced_library_scan():
    k, service = client({"/api/Library/scan": b""})
    k.scan_library(4)
    assert service.sent[-1] == ("POST", "/api/Library/scan?libraryId=4&force=false", None)


@budget(load="pure")
def test_from_config_reads_the_kavita_keys():
    cfg = base_cfg()
    k = kavita.from_config(cfg)
    assert k.base == "http://kavita.invalid"
    assert k.local_path("/kavita/library") == Path(cfg["paths"]["kavita_path_map"]["/kavita"], "library")


@budget()
def test_update_series_resends_the_series_whole_with_the_changes():
    kv, service = client({"/api/Series/update": {}})
    series = kavita_series(7, "N")
    series["coverImageLocked"], series["aniListId"], series["libraryId"] = True, 1, 3
    kv.update_series(series, aniListId=2)
    method, path, body = service.sent[-1]
    assert (method, path) == ("POST", "/api/Series/update")
    assert set(body) == {
        "id",
        "name",
        "nameLocked",
        "sortName",
        "sortNameLocked",
        "localizedName",
        "localizedNameLocked",
        "coverImageLocked",
        "aniListId",
        "malId",
        "mangaBakaId",
        "cbrId",
        "comicVineId",
        "hardcoverId",
        "metronId",
        "metadataProviderOverride",
    }, "every field the update reads is resent (an omitted one is reset); libraryId, which it does not read, is not"
    assert (body["id"], body["aniListId"], body["coverImageLocked"], body["name"]) == (7, 2, True, "N"), (
        "the series' own values are resent, with the change"
    )


@budget()
def test_update_series_refuses_a_series_reply_missing_a_field_it_resends():
    kv, service = client({"/api/Series/update": {}})
    series = kavita_series(7, "N")
    del series["cbrId"]
    with pytest.raises(kavita.ReplyError, match="cbrId"):
        kv.update_series(series, aniListId=2)
    assert [path for _, path, _ in service.sent if path == "/api/Series/update"] == [], (
        "nothing is sent: Kavita would reset the field left out"
    )


@budget()
def test_an_upload_kavita_does_not_serve_is_a_cover_error():
    kv, _ = client({"/api/Upload/series": {}, "/api/Image/series-cover": cover("v70_c7.avif")})
    with pytest.raises(kavita.CoverError):
        kv.upload_cover(7, b"img")


@budget(load="pure")
def test_read_caches_hit_deepcopy_and_invalidate_before_writes():
    first_meta = {"seriesId": 7, "summary": "old"}
    second_meta = {"seriesId": 7, "summary": "new"}
    first_vols = volumes(f"{ROOT}/S/Ch.1.cbz")
    second_vols = volumes(f"{ROOT}/S2/Ch.1.cbz")
    third_vols = volumes(f"{ROOT}/S3/Ch.1.cbz")
    kv, service = client(
        {
            "/api/Series/7": Each(
                [
                    kavita_series(7, "N"),
                    {**kavita_series(7, "N"), "coverImageLocked": True},
                    kavita_series(7, "N2"),
                ]
            ),
            "/api/Series/metadata": Each([first_meta, {}, second_meta]),
            "/api/Series/volumes": Each([first_vols, second_vols, third_vols]),
            "/api/Series/all-v2": [{"id": 7, "name": "N"}],
            "/api/Series/update": {},
            "/api/Upload/series": {},
            "/api/Image/series-cover": cover("series7.png"),
            "/api/Library/scan": {},
        }
    )
    s1 = kv.series(7)
    assert s1 is not None
    s1["name"] = "mutated"
    s2 = kv.series(7)
    assert s2 is not None
    assert s2["name"] == "N", "cached series returns a deepcopy"
    assert sum(1 for _, p, _ in service.sent if p == "/api/Series/7") == 1

    m1 = kv.metadata(7)
    m1["summary"] = "mutated"
    assert kv.metadata(7).get("summary") == "old"
    assert sum(1 for _, p, _ in service.sent if p.startswith("/api/Series/metadata")) == 1
    kv.update_metadata(m1)
    assert kv.metadata(7).get("summary") == "new", "update_metadata invalidates cached metadata"

    assert kv.series_in_library(1) == [{"id": 7, "name": "N"}]
    assert kv.series_in_library(1) == [{"id": 7, "name": "N"}]
    assert sum(1 for _, p, _ in service.sent if p.startswith("/api/Series/all-v2")) == 1

    assert kv.volumes(7) == first_vols
    assert kv.volumes(7) == first_vols
    assert sum(1 for _, p, _ in service.sent if p.startswith("/api/Series/volumes")) == 1
    kv.invalidate_volumes(7)
    assert kv.volumes(7) == second_vols, "invalidate_volumes forces a fresh fetch"
    assert sum(1 for _, p, _ in service.sent if p.startswith("/api/Series/volumes")) == 2

    kv.upload_cover(7, b"img")
    s2 = kv.series(7)
    assert s2 is not None
    assert s2.get("coverImageLocked") is True, "upload_cover invalidates cached series: an upload locks the cover"
    kv.series_in_library(1)
    assert sum(1 for _, p, _ in service.sent if p.startswith("/api/Series/all-v2")) == 2, (
        "upload_cover invalidates cached library series listing"
    )
    kv.scan_library(1)
    assert kv.volumes(7) == third_vols, "scan_library invalidates cached volumes"
    s3 = kv.series(7)
    assert s3 is not None
    assert s3["name"] == "N2", "scan_library invalidates cached series"


@budget(load="pure")
def test_read_caches_handle_negative_lookups_and_progress_invalidations():
    meta_a = {"seriesId": 7, "summary": "a"}
    meta_b = {"seriesId": 7, "summary": "b"}
    vols_a = volumes(f"{ROOT}/S/Ch.1.cbz")
    vols_b = volumes(f"{ROOT}/S/Ch.2.cbz")
    vols_c = volumes(f"{ROOT}/S/Ch.3.cbz")
    kv, service = client(
        {
            "/api/Series/999": http.HttpError(404, "http://k/api/Series/999", b""),
            "/api/Series/7": Each([kavita_series(7, "N"), kavita_series(7, "N2"), kavita_series(7, "N3")]),
            "/api/Series/metadata": Each([meta_a, meta_b]),
            "/api/Series/volumes": Each([vols_a, vols_b, vols_c]),
            "/api/Series/update": {},
            "/api/Series/refresh-metadata": {},
            "/api/reader/progress": {},
            "/api/reader/mark-multiple-read": {},
            "/api/Library/scan": {},
        }
    )
    assert kv.series(999) is None
    assert kv.series(999) is None
    assert sum(1 for _, p, _ in service.sent if p == "/api/Series/999") == 1, "404 negative lookup is cached"

    assert kv.volumes(7) == vols_a
    kv.save_progress(7, 1, 10, 5)
    assert kv.volumes(7) == vols_b, "save_progress invalidates cached volumes"
    kv.mark_read(7, [10])
    assert kv.volumes(7) == vols_c, "mark_read invalidates cached volumes"

    kv.refresh_covers(1, 7)
    s2 = kv.series(7)
    assert s2 is not None
    assert s2["name"] == "N2", "refresh_covers invalidates cached series"
    kv.update_series(s2)
    s3 = kv.series(7)
    assert s3 is not None
    assert s3["name"] == "N3", "update_series invalidates cached series"

    assert kv.metadata(7).get("summary") == "a"
    kv.scan_library(1)
    assert kv.metadata(7).get("summary") == "b", "scan_library invalidates cached metadata"


@budget(load="pure")
def test_series_cover_and_has_uploaded_cover_handle_empty_404_and_500():
    kv_404, _ = client({"/api/Image/series-cover": http.HttpError(404, "http://k/api/Image/series-cover", b"")})
    assert kv_404.series_cover(7) is None, "404 returns None"
    assert kv_404.has_uploaded_cover(7) is False, "missing file on 404 means no uploaded cover"

    kv_empty, _ = client({"/api/Image/series-cover": cover("series7.png", b"")})
    assert kv_empty.series_cover(7) is None, "empty body returns None"
    assert kv_empty.has_uploaded_cover(7) is False, "empty body means no uploaded cover"

    kv_500, _ = client({"/api/Image/series-cover": http.HttpError(500, "http://k/api/Image/series-cover", b"err")})
    with pytest.raises(http.HttpError, match="HTTP 500"):
        kv_500.series_cover(7)
    with pytest.raises(http.HttpError, match="HTTP 500"):
        kv_500.has_uploaded_cover(7)


@budget(load="pure")
def test_local_path_rejects_dotdot_backslash_and_empty_segments_while_keeping_mid_colon():
    """Kavita.local_path rejects traversal, backslashes, and empty/dot segments while keeping mid-segment colons."""
    k, _ = client({}, path_map={ROOT: "F:/share/library"})
    assert k.local_path(f"{ROOT}/Re:Zero/Ch.1.cbz") == Path("F:/share/library") / "Re:Zero" / "Ch.1.cbz"
    for bad in (
        f"{ROOT}/../etc/passwd",
        f"{ROOT}/S/../Ch.1.cbz",
        f"{ROOT}/S/./Ch.1.cbz",
        f"{ROOT}/S//Ch.1.cbz",
        f"{ROOT}/S\\Ch.1.cbz",
    ):
        with pytest.raises(ValueError, match="invalid"):
            k.local_path(bad)


@budget(load="pure")
@pytest.mark.skipif(os.name != "nt", reason="WindowsPath parses leading '<Drive>:' segments as drive prefixes")
def test_local_path_rejects_windows_drive_segments_on_windows():
    """Kavita.local_path rejects leading Windows drive prefixes on Windows host Paths."""
    k, _ = client({}, path_map={ROOT: "F:/share/library"})
    for drive_seg in (f"{ROOT}/C: The Money/Ch.1.cbz", f"{ROOT}/F: The Money/Ch.1.cbz"):
        with pytest.raises(ValueError, match="invalid"):
            k.local_path(drive_seg)


@budget(load="pure")
def test_rename_series_writes_name_first_when_localized_holds_target_unless_swap_folder_is_name():
    """Write name first when localizedName holds target name, unless swapping off a folder-matching name."""
    # Case 1: folder is "Solo Leveling" (currently in localizedName), renaming to name="Solo Leveling", localized=""
    s1_start = {**kavita_series(7, "Na Honjaman"), "localizedName": "Solo Leveling", "originalName": "Na Honjaman"}
    s1_mid = {**s1_start, "name": "Solo Leveling", "nameLocked": True}
    s1_end = {**s1_mid, "localizedName": "", "localizedNameLocked": True}
    kv1, svc1 = client(
        {
            "/api/Series/7": Each([s1_start, s1_mid, s1_end]),
            "/api/Series/update": {},
        }
    )
    assert kv1.rename_series(7, "Solo Leveling", "") == s1_end
    updates1 = [body for _, p, body in svc1.sent if p == "/api/Series/update"]
    assert len(updates1) == 2
    assert updates1[0]["name"] == "Solo Leveling", "name written first while localizedName still holds target"
    assert updates1[0]["localizedName"] == "Solo Leveling"
    assert updates1[1]["localizedName"] == ""

    # Case 2: swap where current name matches a folder segment and != originalName -> localizedName first
    s2_start = {**kavita_series(8, "Na Honjaman"), "localizedName": "Solo Leveling", "originalName": "Other"}
    s2_mid = {**s2_start, "localizedName": "Na Honjaman", "localizedNameLocked": True}
    s2_end = {**s2_mid, "name": "Solo Leveling", "nameLocked": True}
    kv2, svc2 = client(
        {
            "/api/Series/8": Each([s2_start, s2_mid, s2_end]),
            "/api/Series/volumes": volumes(f"{ROOT}/Na Honjaman/Ch.1.cbz"),
            "/api/Series/update": {},
        }
    )
    assert kv2.rename_series(8, "Solo Leveling", "Na Honjaman") == s2_end
    updates2 = [body for _, p, body in svc2.sent if p == "/api/Series/update"]
    assert len(updates2) == 2
    assert updates2[0]["localizedName"] == "Na Honjaman", "localizedName written first to keep folder name held"
    assert updates2[0]["name"] == "Na Honjaman"
    assert updates2[1]["name"] == "Solo Leveling"

    # Case 3: swap where originalName holds current name -> name written first
    s3_start = {**kavita_series(9, "Na Honjaman"), "localizedName": "Solo Leveling", "originalName": "Na Honjaman"}
    s3_mid = {**s3_start, "name": "Solo Leveling", "nameLocked": True}
    s3_end = {**s3_mid, "localizedName": "Na Honjaman", "localizedNameLocked": True}
    kv3, svc3 = client(
        {
            "/api/Series/9": Each([s3_start, s3_mid, s3_end]),
            "/api/Series/update": {},
        }
    )
    assert kv3.rename_series(9, "Solo Leveling", "Na Honjaman") == s3_end
    updates3 = [body for _, p, body in svc3.sent if p == "/api/Series/update"]
    assert len(updates3) == 2
    assert updates3[0]["name"] == "Solo Leveling", "name written first when originalName holds cur_name"
    assert updates3[1]["localizedName"] == "Na Honjaman"

    # Case 4: swap where folder is already Solo Leveling (only filename matches cur_name) -> name written first
    s4_start = {**kavita_series(10, "Na Honjaman"), "localizedName": "Solo Leveling", "originalName": "Other"}
    s4_mid = {**s4_start, "name": "Solo Leveling", "nameLocked": True}
    s4_end = {**s4_mid, "localizedName": "Na Honjaman", "localizedNameLocked": True}
    kv4, svc4 = client(
        {
            "/api/Series/10": Each([s4_start, s4_mid, s4_end]),
            "/api/Series/volumes": volumes(f"{ROOT}/Solo Leveling/Na Honjaman.cbz"),
            "/api/Series/update": {},
        }
    )
    assert kv4.rename_series(10, "Solo Leveling", "Na Honjaman") == s4_end
    updates4 = [body for _, p, body in svc4.sent if p == "/api/Series/update"]
    assert len(updates4) == 2
    assert updates4[0]["name"] == "Solo Leveling", "filename matching cur_name does not count as folder segment"
    assert updates4[1]["localizedName"] == "Na Honjaman"


@budget(load="pure")
def test_series_cover_caches_and_invalidates_on_upload_refresh_and_scan():
    """series_cover caches per series_id and invalidates on upload_cover, refresh_covers, scan_library."""
    kv, svc = client(
        {
            "/api/Image/series-cover": Each([cover("series7.png", f"img{n}".encode()) for n in range(1, 5)]),
            "/api/Upload/series": {},
            "/api/Series/refresh-metadata": {},
            "/api/Library/scan": {},
        }
    )
    assert kv.has_uploaded_cover(7) is True
    assert kv.series_cover(7) == ("series7.png", b"img1")
    cover_gets = [p for _, p, _ in svc.sent if p.startswith("/api/Image/series-cover")]
    assert len(cover_gets) == 1, "has_uploaded_cover + series_cover should issue only 1 GET"

    kv.upload_cover(7, b"new")
    assert kv.series_cover(7) == ("series7.png", b"img2"), "upload_cover invalidates _cover_cache before verifying"
    kv.refresh_covers(1, 7)
    assert kv.series_cover(7) == ("series7.png", b"img3"), "refresh_covers invalidates _cover_cache"
    kv.scan_library(1)
    assert kv.series_cover(7) == ("series7.png", b"img4"), "scan_library clears _cover_cache"


@budget(load="pure")
def test_kavita_write_endpoints_send_exact_methods_paths_and_payloads():
    """Checks refresh_covers, save_progress, update_metadata, and upload_cover HTTP requests and CoverError."""
    kv, svc = client(
        {
            "/api/Series/7": {**kavita_series(7, "Solo"), "libraryId": 4},
            "/api/Series/refresh-metadata": {},
            "/api/reader/progress": {},
            "/api/Series/metadata": {},
            "/api/Upload/series": {},
            "/api/Image/series-cover": cover("series7.png"),
        }
    )
    kv.refresh_covers(4, 7)
    assert svc.sent[-1] == (
        "POST",
        "/api/Series/refresh-metadata",
        {"libraryId": 4, "seriesId": 7, "forceUpdate": True},
    )

    kv.save_progress(7, 10, 20, 3)
    assert svc.sent[-1] == (
        "POST",
        "/api/reader/progress",
        {"volumeId": 10, "chapterId": 20, "pageNum": 3, "seriesId": 7, "libraryId": 4, "bookScrollId": None},
    )

    kv.update_metadata({"seriesId": 7, "summary": "Hello"})
    assert svc.sent[-1] == ("POST", "/api/Series/metadata", {"seriesMetadata": {"seriesId": 7, "summary": "Hello"}})

    kv.upload_cover(7, b"abc")
    upload_call = next(c for c in svc.sent if c[1] == "/api/Upload/series")
    assert upload_call == ("POST", "/api/Upload/series", {"id": 7, "url": "YWJj"})

    with pytest.raises(kavita.CoverError, match="series 8"):
        kv.upload_cover(8, b"abc")


@budget(load="pure")
def test_rename_series_skips_when_already_locked_and_updates_when_unlocked_or_changed():
    """Verifies rename_series skips already-locked matching names and enforces both lock flags on update."""
    already = {
        **kavita_series(7, "Solo"),
        "localizedName": "Ore",
        "nameLocked": True,
        "localizedNameLocked": True,
    }
    kv_noop, svc_noop = client({"/api/Series/7": already, "/api/Series/update": {}})
    assert kv_noop.rename_series(7, "Solo", "Ore") == already
    assert [c for c in svc_noop.sent if c[1] == "/api/Series/update"] == []

    # Only nameLocked is False -> 1 update setting both locks True
    unlocked_name = {**already, "nameLocked": False}
    kv_un, svc_un = client({"/api/Series/7": Each([unlocked_name, already]), "/api/Series/update": {}})
    kv_un.rename_series(7, "Solo", "Ore")
    upd_un = [body for _, p, body in svc_un.sent if p == "/api/Series/update"]
    assert len(upd_un) == 1
    assert (upd_un[0]["nameLocked"], upd_un[0]["localizedNameLocked"]) == (True, True)

    # Only localizedNameLocked is False -> 1 update setting both locks True
    unlocked_loc = {**already, "localizedNameLocked": False}
    kv_ul, svc_ul = client({"/api/Series/7": Each([unlocked_loc, already]), "/api/Series/update": {}})
    kv_ul.rename_series(7, "Solo", "Ore")
    upd_ul = [body for _, p, body in svc_ul.sent if p == "/api/Series/update"]
    assert len(upd_ul) == 1
    assert (upd_ul[0]["nameLocked"], upd_ul[0]["localizedNameLocked"]) == (True, True)

    # localizedName is None and target localized is "" with name already matching -> no name_first
    null_loc = {**kavita_series(7, "Solo"), "localizedName": None, "nameLocked": True, "localizedNameLocked": True}
    kv_nl, svc_nl = client({"/api/Series/7": null_loc, "/api/Series/update": {}})
    assert kv_nl.rename_series(7, "Solo", "") == null_loc
    assert [c for c in svc_nl.sent if c[1] == "/api/Series/update"] == []


@budget(load="pure")
def test_rename_series_decides_from_the_series_as_kavita_holds_it_now():
    """A series read earlier in the run is read again: a name Kavita already holds, locked, is not written again."""
    earlier = kavita_series(7, "Old")
    now = {**kavita_series(7, "Solo"), "localizedName": "Ore", "nameLocked": True, "localizedNameLocked": True}
    kv, svc = client({"/api/Series/7": Each([earlier, now]), "/api/Series/update": {}})
    assert kv.series(7) == earlier
    assert kv.rename_series(7, "Solo", "Ore") == now, "the rename reads the series anew"
    assert [c for c in svc.sent if c[1] == "/api/Series/update"] == [], "a name Kavita already holds is not resent"


@budget(load="pure")
def test_series_folder_error_messages_and_trailing_slash_library_folder():
    """Checks series_folder error formatting for 0 or 2 folders and trailing-slash library folder matching."""
    kv_empty, _ = client({"/api/Series/volumes": []})
    with pytest.raises(kavita.FolderError, match=r"\(none\)"):
        kv_empty.series_folder(1)

    kv_two, _ = client({"/api/Series/volumes": volumes(f"{ROOT}/A/1.cbz", f"{ROOT}/B/2.cbz")})
    with pytest.raises(kavita.FolderError, match=f"{ROOT}/A, {ROOT}/B"):
        kv_two.series_folder(1)

    kv_root, _ = client(
        {
            "/api/Series/volumes": volumes(f"{ROOT}/1.cbz"),
            "/api/Library/libraries": [{"id": 1, "name": "Manga", "folders": [f"{ROOT}/"]}],
        }
    )
    with pytest.raises(kavita.FolderError, match="directly in"):
        kv_root.series_folder(1)


@budget(load="pure")
def test_kavita_caches_return_deepcopies_and_scan_invalidates_only_target_library():
    """Checks series_cover 404 caching, per-library cache isolation on scan, and deepcopy on cached reads."""
    s4 = {**kavita_series(1, "Alpha"), "extra": ["x"]}
    s5 = {**kavita_series(2, "Beta"), "extra": ["y"]}
    kv, svc = client(
        {
            "/api/Image/series-cover": http.HttpError(404, "http://kavita/cover", b""),
            "/api/Series/all-v2": lambda _m, _p, body: [s4] if body["statements"][0]["value"] == "4" else [s5],
            "/api/Series/volumes": volumes(f"{ROOT}/Alpha/1.cbz"),
            "/api/Library/scan": {},
        }
    )
    assert kv.series_cover(7) is None
    assert kv.series_cover(7) is None
    cover_calls = [c for c in svc.sent if c[1].startswith("/api/Image/series-cover")]
    assert len(cover_calls) == 1
    assert cover_calls[0][0] == "GET"

    lib4 = kv.series_in_library(4)
    lib5 = kv.series_in_library(5)
    assert lib4[0]["id"] == 1
    assert lib5[0]["id"] == 2
    lib4[0]["name"] = "Mutated"
    assert kv.series_in_library(4)[0]["name"] == "Alpha"

    kv.scan_library(4)
    all_v2_before = len([c for c in svc.sent if c[1].startswith("/api/Series/all-v2")])
    assert kv.series_in_library(5)[0]["id"] == 2
    assert len([c for c in svc.sent if c[1].startswith("/api/Series/all-v2")]) == all_v2_before, (
        "scan_library(4) must not evict library 5's cache"
    )
    assert kv.series_in_library(4)[0]["id"] == 1
    assert len([c for c in svc.sent if c[1].startswith("/api/Series/all-v2")]) == all_v2_before + 1

    vols1 = kv.volumes(1)
    vols1[0]["chapters"].clear()
    assert len(kv.volumes(1)[0]["chapters"]) == 1, "volumes cache returns deep copies"


@pytest.mark.parametrize(
    ("file_name", "body", "expected"),
    [
        ("series7.avif", b"img", b"img"),
        ("series7.avif", b"", None),
        ("v70_c7.avif", b"img", None),  # made by a scan: the chapter's cover file, shared
        ("v70.avif", b"img", None),  # a volume's own cover file, shared
        ("series70.avif", b"img", None),
    ],
)
@budget(load="pure")
def test_uploaded_cover_is_the_served_image_of_a_cover_named_series_id(file_name, body, expected):
    kv, _ = client({"/api/Image/series-cover": cover(file_name, body)})
    assert kv.uploaded_cover(7) == expected, "uploaded: named series<id>.<ext> by Kavita and served non-empty"
    assert kv.has_uploaded_cover(7) is (expected is not None), "has_uploaded_cover is uploaded_cover's answer"


@pytest.mark.parametrize("header_values", [{}, {"Content-Disposition": "attachment"}])
@budget(load="pure")
def test_a_cover_reply_that_names_no_file_is_an_error_not_a_cover_no_one_uploaded(header_values):
    kv, _ = client({"/api/Upload/series": {}, "/api/Image/series-cover": reply(b"img", header_values)})
    with pytest.raises(kavita.ReplyError, match="series 7 names no file"):
        kv.has_uploaded_cover(7)
    with pytest.raises(kavita.ReplyError, match="series 7 names no file"):
        kv.upload_cover(7, b"img")


@budget(load="pure")
def test_per_series_500_does_not_mark_kavita_unreachable_while_library_500_does(monkeypatch):
    """Per-series 500s leave Kavita usable for later calls; server/library-level 500s mark Kavita down."""
    clock = Clock()
    monkeypatch.setattr(http, "time", clock)
    # Per-series write (update_metadata) 500 x 5 raises HttpError, then scan_library still runs.
    transport = Transport(
        Reply({"token": "tok"}),
        *[http_error(500, b"Could not update metadata") for _ in range(len(http.WAITS) + 1)],
        Reply({}),
    )
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport)
    kv = kavita.Kavita("http://kavita.invalid", "secret", {ROOT: "/local"})
    with pytest.raises(http.HttpError) as err:
        kv.update_metadata({"seriesId": 7, "webLinks": ""})
    assert err.value.status == 500
    kv.scan_library(4)
    assert len(transport.requests) == 1 + len(http.WAITS) + 1 + 1, "subsequent scan_library still runs"

    # Library-level call (libraries) 500 x 5 raises HttpError and marks Kavita unreachable for later calls.
    transport2 = Transport(
        Reply({"token": "tok"}),
        *[http_error(500, b"boom") for _ in range(len(http.WAITS) + 1)],
        Reply(LIBRARIES),
    )
    monkeypatch.setattr(http.urllib3.PoolManager, "request", transport2)
    kv2 = kavita.Kavita("http://kavita.invalid", "secret", {ROOT: "/local"})
    with pytest.raises(http.HttpError) as err2:
        kv2.libraries()
    assert err2.value.status == 500
    with pytest.raises(Unreachable, match="HTTP 500"):
        kv2.libraries()
    assert len(transport2.requests) == 1 + len(http.WAITS) + 1, "second libraries() sends no HTTP request"
