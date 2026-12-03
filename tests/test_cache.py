"""Host-side tests of the checkpoint cache: download once, check the hash,
leave nothing behind on a mismatch. No model package or torch involved."""

import hashlib
import multiprocessing
from pathlib import Path

import pytest

from atomforge_mattersim import cache


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_cache_dir_follows_the_environment_variable(isolated_cache):
    assert cache.cache_dir() == isolated_cache


def test_cache_dir_default(monkeypatch):
    monkeypatch.delenv(cache.CACHE_DIR_ENV)
    assert cache.cache_dir() == Path.home() / ".atomforge" / "cache" / "mattersim"


def _source(tmp_path: Path, content: bytes) -> tuple[str, str]:
    source = tmp_path / "source.pth"
    source.write_bytes(content)
    return source.as_uri(), hashlib.sha256(content).hexdigest()


def test_checkpoint_is_fetched_once_and_checked(tmp_path):
    url, sha256 = _source(tmp_path, b"checkpoint")
    path = cache.fetch_checkpoint(url, sha256)
    assert path == cache.checkpoint_path(sha256)
    assert path.read_bytes() == b"checkpoint"
    Path(url.removeprefix("file://")).unlink()
    assert cache.fetch_checkpoint(url, sha256) == path  # from the cache


def test_checkpoint_with_another_hash_is_rejected(tmp_path):
    url, _ = _source(tmp_path, b"checkpoint")
    pinned = "0" * 64
    with pytest.raises(ValueError, match="not the pinned"):
        cache.fetch_checkpoint(url, pinned)
    leftovers = [
        p
        for p in cache.checkpoint_path(pinned).parent.iterdir()
        if not p.name.endswith(".lock")
    ]
    assert leftovers == []


def _fetch_in_process(cache_root: str, url: str, sha256: str, barrier) -> None:
    import os

    os.environ[cache.CACHE_DIR_ENV] = cache_root
    barrier.wait()
    cache.fetch_checkpoint(url, sha256)


def test_parallel_workers_on_a_cold_cache_get_the_whole_file(isolated_cache, tmp_path):
    content = bytes(range(256)) * 40000  # 10 MB
    url, sha256 = _source(tmp_path, content)
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(3)
    processes = [
        context.Process(
            target=_fetch_in_process,
            args=(str(isolated_cache), url, sha256, barrier),
        )
        for _ in range(3)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=60)
        assert process.exitcode == 0
    assert cache.checkpoint_path(sha256).read_bytes() == content
    names = [p.name for p in cache.checkpoint_path(sha256).parent.iterdir()]
    assert not [name for name in names if name.startswith(".tmp-")]
