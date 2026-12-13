"""Files on this machine named by an agent: path translation and safe writes."""
from __future__ import annotations

import functools
import os
import re
import stat
import tempfile
from pathlib import Path

from ..problems import RequestError

_DRIVE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_UNC_WSL = re.compile(r"^[\\/]{2}wsl(?:\$|\.localhost)[\\/][^\\/]+[\\/]?(.*)$", re.IGNORECASE)


@functools.cache
def under_wsl() -> bool:
    """True inside Windows Subsystem for Linux, where Windows drives are under /mnt."""
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text(encoding="ascii", errors="ignore")
    except OSError:
        return False
    return "microsoft" in release.lower()


def local_path(text: str, field: str) -> Path:
    """An absolute path on this machine for what an agent sent.

    `~` is expanded. Under WSL a Windows drive path (`C:\\x\\a.png`, `C:/x/a.png`)
    becomes `/mnt/c/x/a.png` and a `\\\\wsl$\\<distro>\\...` path becomes the
    Linux path it names.
    """
    raw = text.strip()
    if not raw:
        raise RequestError(400, f"{field} is empty", code="invalid_request", field=field)
    if "\x00" in raw:
        raise RequestError(400, f"{field} contains a NUL byte", code="invalid_request",
                           field=field)
    drive, unc = _DRIVE.match(raw), _UNC_WSL.match(raw)
    if (drive or unc) and os.name != "nt":
        if not under_wsl():
            raise RequestError(400, f"{field} is a Windows path, and this server is not "
                                    "running under WSL", code="invalid_request", field=field,
                               suggestions=["Pass a path on the machine Brush runs on."])
        if drive:
            rest = drive.group(2).replace("\\", "/")
            raw = f"/mnt/{drive.group(1).lower()}/{rest}"
        elif unc:
            raw = "/" + unc.group(1).replace("\\", "/")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise RequestError(400, f"{field} must be an absolute path or start with ~",
                           code="invalid_request", field=field,
                           suggestions=["Pass the full path, such as ~/project/assets."])
    return Path(os.path.normpath(path))


def windows_path(path: Path) -> str:
    """The path a Windows program started from WSL uses for `path`, with forward slashes:
    `/mnt/c/x` is `C:/x`, anything else is under `//wsl.localhost/<distro>/`. The
    inverse of `local_path`."""
    text = Path(os.path.normpath(path)).as_posix()
    mounted = re.match(r"^/mnt/([A-Za-z])(?:/(.*))?$", text)
    if mounted:
        return f"{mounted.group(1).upper()}:/{mounted.group(2) or ''}"
    distro = os.environ.get("WSL_DISTRO_NAME", "")
    if not distro:
        raise ValueError("WSL_DISTRO_NAME is not set, so a Linux path cannot be named "
                         "for a Windows program")
    return f"//wsl.localhost/{distro}{text}"


def regular_file(path: Path, field: str, limit: int) -> int:
    """The size of a regular file at `path`, refusing anything else by name."""
    try:
        found = path.stat()
    except FileNotFoundError:
        raise RequestError(404, f"{path} does not exist", code="not_found",
                           field=field) from None
    except OSError as error:
        raise RequestError(400, f"{path} cannot be read ({error.strerror or 'refused'})",
                           code="invalid_request", field=field) from None
    if not stat.S_ISREG(found.st_mode):
        raise RequestError(400, f"{path} is not a regular file", code="invalid_request",
                           field=field)
    if found.st_size == 0:
        raise RequestError(400, f"{path} is empty", code="invalid_request", field=field)
    if found.st_size > limit:
        raise RequestError(400, f"{path} is {found.st_size >> 20} MB; the limit is "
                                f"{limit >> 20} MB", code="too_large", field=field)
    return found.st_size


def write_new(folder: Path, name: str, data: bytes, *, overwrite: bool) -> Path:
    """Write `data` as `folder/name` in one step: a temporary file in the same
    folder, then a rename. Without `overwrite` an existing file is never replaced."""
    target = folder / name
    handle, temporary = tempfile.mkstemp(prefix=".brush-", suffix=".part", dir=folder)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        if overwrite:
            os.replace(temporary, target)
            return target
        try:
            os.link(temporary, target)
        except FileExistsError:
            raise exists(target) from None
        except OSError:
            if target.exists():
                raise exists(target) from None
            os.replace(temporary, target)
            return target
        return target
    finally:
        Path(temporary).unlink(missing_ok=True)


def exists(target: Path) -> RequestError:
    return RequestError(409, f"{target} already exists", code="conflict", field="names",
                        suggestions=["Send overwrite: true to replace it, or choose other "
                                     "names."])
