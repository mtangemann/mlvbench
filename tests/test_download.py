"""Tests for mlvbench.download."""

import json
import multiprocessing
import subprocess
from pathlib import Path

import pytest

import mlvbench.download
from mlvbench.download import _get_cache_key, download

CONTENT = b"some content" * 1000


@pytest.fixture(autouse=True)
def downloads_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect all downloads to a temporary directory."""
    path = tmp_path / "downloads"
    monkeypatch.setattr(mlvbench.download, "DOWNLOADS_PATH", path)
    return path


@pytest.fixture()
def url(tmp_path: Path) -> str:
    """URL of a local file, so that the tests don't need network access."""
    path = tmp_path / "data.bin"
    path.write_bytes(CONTENT)
    return path.as_uri()


def _read_metadata(path: Path) -> dict:
    return json.loads((path / "metadata.yaml").read_text())


def test_download(url: str, downloads_path: Path):
    """Test the download of a new file."""
    path = download(url)

    # download() should return a path to the downloaded file.
    assert path == downloads_path / _get_cache_key(url) / "data.bin"
    assert path.read_bytes() == CONTENT

    # The metadata file should provide the url, file size and timestamps.
    metadata = _read_metadata(path.parent)
    assert metadata["url"] == url
    assert metadata["size"] == len(CONTENT)
    assert "created_at" in metadata
    assert "completed_at" in metadata
    assert "last_used_at" in metadata
    assert metadata["completed_at"] == metadata["last_used_at"]

    # There should be no other entry in the downloads path.
    assert list(downloads_path.iterdir()) == [path.parent]


def test_uses_cached_download(
    url: str, downloads_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Test reusing a file that was downloaded before."""
    path = download(url)
    metadata_before = _read_metadata(path.parent)

    # The file should not be downloaded again.
    def fail(*args, **kwargs):
        raise AssertionError("File should not be downloaded again.")

    monkeypatch.setattr(subprocess, "run", fail)
    assert download(url) == path

    # The last_used_at timestamp should be updated.
    metadata_after = _read_metadata(path.parent)
    assert metadata_after["last_used_at"] > metadata_before["last_used_at"]
    assert metadata_after["completed_at"] == metadata_before["completed_at"]

    # There should be no new entry in the downloads directory.
    assert list(downloads_path.iterdir()) == [path.parent]


def test_discards_if_other_job_finishes_first(
    url: str, downloads_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Test discarding a download if a parallel job downloaded the same file first."""
    original_run = subprocess.run
    other_inodes = []

    # Patch the subprocess.run to function that completes a download of the requested
    # file before running the actual download command.
    def run(*args, **kwargs):
        monkeypatch.setattr(subprocess, "run", original_run)
        other_inodes.append(download(url).stat().st_ino)
        return original_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    path = download(url)

    assert path.read_bytes() == CONTENT
    assert [path.stat().st_ino] == other_inodes
    assert list(downloads_path.iterdir()) == [path.parent]


def test_keeps_in_progress_download_of_other_job(url: str, downloads_path: Path):
    other_path = downloads_path / f"{_get_cache_key(url)}_tmp_other"
    other_path.mkdir(parents=True)
    (other_path / "data.bin").write_bytes(b"partial")

    assert download(url).read_bytes() == CONTENT
    assert (other_path / "data.bin").read_bytes() == b"partial"


def test_replaces_incomplete_download(url: str, downloads_path: Path):
    output_path = downloads_path / _get_cache_key(url)
    output_path.mkdir(parents=True)
    (output_path / "metadata.yaml").write_text(json.dumps({"url": url}))
    (output_path / "data.bin").write_bytes(b"partial")

    assert download(url).read_bytes() == CONTENT
    assert list(downloads_path.iterdir()) == [output_path]


def test_failed_download_leaves_no_files(tmp_path: Path, downloads_path: Path):
    with pytest.raises(subprocess.CalledProcessError):
        download((tmp_path / "missing.bin").as_uri())
    assert list(downloads_path.iterdir()) == []


def test_parallel_downloads(url: str, downloads_path: Path):
    """Test that multiple parallel downloads of the same file don't interfere."""
    num_jobs = 4
    # Forking allows for a local worker function and keeps the patched downloads path.
    context = multiprocessing.get_context("fork")
    barrier = context.Barrier(num_jobs)
    results = context.Queue()

    def worker():
        try:
            barrier.wait(timeout=30)
            path = download(url)
            results.put((str(path), path.read_bytes() == CONTENT))
        except BaseException as error:
            results.put((repr(error), False))

    processes = [context.Process(target=worker) for _ in range(num_jobs)]
    for process in processes:
        process.start()
    outputs = [results.get(timeout=60) for _ in processes]
    for process in processes:
        process.join()

    output_path = downloads_path / _get_cache_key(url)
    assert outputs == [(str(output_path / "data.bin"), True)] * num_jobs
    assert list(downloads_path.iterdir()) == [output_path]
