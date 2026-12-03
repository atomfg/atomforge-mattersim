"""The plugin's checkpoint cache.

Checkpoints are stored by their sha256 and checked against it after download.
Each is written to a temporary file and renamed into place under a lock, so
parallel workers download once and never read a partial file.

Pure Python apart from filelock, which is imported where it is used (the
worker has it through torch), so the logic can be tested on the host.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

CACHE_DIR_ENV = "ATOMFORGE_MATTERSIM_CACHE_DIR"
_CHUNK = 1 << 20


def cache_dir() -> Path:
    """``$ATOMFORGE_MATTERSIM_CACHE_DIR``, or ``~/.atomforge/cache/mattersim``."""
    configured = os.environ.get(CACHE_DIR_ENV)
    if configured:
        return Path(configured).expanduser().absolute()
    return Path.home() / ".atomforge" / "cache" / "mattersim"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_path(sha256: str) -> Path:
    return cache_dir() / "checkpoints" / f"{sha256}.pth"


def fetch_checkpoint(url: str, sha256: str) -> Path:
    """The checkpoint at ``url``, downloaded once into the cache and checked
    against ``sha256``. A mismatch is an error and leaves nothing behind."""
    target = checkpoint_path(sha256)
    if target.exists():
        return target
    from filelock import FileLock

    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"):
        if target.exists():
            return target
        # Same directory, so the rename is atomic.
        temporary = target.with_name(f".tmp-{os.getpid()}-{target.name}")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "atomforge-mattersim"}
            )
            with (
                urllib.request.urlopen(request, timeout=600) as response,
                temporary.open("wb") as handle,
            ):
                shutil.copyfileobj(response, handle, _CHUNK)
            actual = file_sha256(temporary)
            if actual != sha256:
                raise ValueError(
                    f"the checkpoint downloaded from {url} has sha256 {actual}, "
                    f"not the pinned {sha256}"
                )
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target
