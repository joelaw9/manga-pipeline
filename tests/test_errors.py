"""Unit tests for manga_pipeline.errors share-error classification."""

import errno

import pytest

from manga_pipeline import errors

from tests.timing import budget


@budget(load="pure")
@pytest.mark.parametrize("code", [errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.ENOSPC])
def test_is_share_error_matches_every_share_errno(code):
    """Any OSError carrying a SHARE_ERRNOS errno is classified as a share error."""
    assert errors.is_share_error(OSError(code, "share failure")) is True


class _DroppedShareError(FileNotFoundError):
    """FileNotFoundError carrying a Windows SMB winerror on every platform."""

    def __init__(self, winerror: int) -> None:
        super().__init__(errno.ENOENT, "dropped share")
        self.winerror = winerror


@budget(load="pure")
@pytest.mark.parametrize("winerror", [39, 53, 59, 64, 67, 121, 1231])
def test_is_share_error_matches_every_share_winerror(winerror):
    """Any OSError carrying a SHARE_WINERRORS winerror is classified as a share error."""
    assert errors.is_share_error(_DroppedShareError(winerror)) is True


@budget(load="pure")
@pytest.mark.parametrize(
    "err",
    [
        FileNotFoundError(errno.ENOENT, "missing file"),
        PermissionError(errno.EACCES, "access denied"),
        RuntimeError("not an OSError"),
    ],
    ids=["enoent", "eacces", "runtime-error"],
)
def test_is_share_error_rejects_non_share_and_non_os_errors(err):
    """Plain missing-file, permission, and non-OSError exceptions are not share errors."""
    assert errors.is_share_error(err) is False
