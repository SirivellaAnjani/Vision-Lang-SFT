"""The test-asset fetch script (track small-downloads P1; M1 spec §2.13 T1), with no network."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fetch_test_assets.py"
spec = importlib.util.spec_from_file_location("fetch_test_assets", SCRIPT)
FT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FT)


def manifest_for(content: bytes) -> dict:
    return {
        "repos": [
            {
                "repo": "x/y",
                "revision": "r",
                "folder": "y-r",
                "files": [
                    {
                        "path": "a.txt",
                        "size": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                ],
            }
        ]
    }


def test_keeps_a_good_file_without_network(tmp_path: Path, monkeypatch) -> None:
    content = b"hello"
    (tmp_path / "y-r").mkdir()
    (tmp_path / "y-r" / "a.txt").write_bytes(content)
    monkeypatch.setattr(FT.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("no network"))
    assert FT.run(manifest_for(content), tmp_path, False, None) == 0


def test_rejects_a_bad_hash_in_verify_mode(tmp_path: Path) -> None:
    (tmp_path / "y-r").mkdir()
    (tmp_path / "y-r" / "a.txt").write_bytes(b"tampered")
    assert FT.run(manifest_for(b"hello"), tmp_path, True, None) == 1


def test_download_with_wrong_bytes_is_discarded(tmp_path: Path, monkeypatch) -> None:
    class Resp:
        def __init__(self):
            self.done = False

        def read(self, _n):
            if self.done:
                return b""
            self.done = True
            return b"wrong"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(FT.urllib.request, "urlopen", lambda *_a, **_k: Resp())
    assert FT.run(manifest_for(b"hello"), tmp_path, False, None) == 1
    assert not (tmp_path / "y-r" / "a.txt").exists()
    assert not (tmp_path / "y-r" / "a.txt.part").exists()


def test_archive_is_checked_and_unzipped(tmp_path: Path) -> None:
    zbytes_path = tmp_path / "src.zip"
    with zipfile.ZipFile(zbytes_path, "w") as z:
        z.writestr("punkt_tab/english/collocations.tab", "x\n")
    data = zbytes_path.read_bytes()
    m = {
        "archives": [
            {
                "name": "nltk-punkt_tab-test",
                "url": "https://example.invalid/punkt_tab.zip",
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "unzip_to": "tokenizers",
            }
        ]
    }
    dest = tmp_path / "root" / "nltk-punkt_tab-test"
    dest.mkdir(parents=True)
    (dest / "punkt_tab.zip").write_bytes(data)  # already present: no download
    assert FT.run(m, tmp_path / "root", False, None) == 0
    assert (dest / "tokenizers" / "punkt_tab" / "english" / "collocations.tab").is_file()


def test_committed_manifest_is_well_formed() -> None:
    m = json.loads((SCRIPT.parent.parent / "tests" / "assets" / "hf_test_assets.json").read_text())
    folders = {r["folder"] for r in m["repos"]}
    assert folders == {
        "Qwen2.5-VL-3B-Instruct-66285546",
        "tiny-Qwen2_5_VLForConditionalGeneration-a2ae4f40",
    }
    assert sum(len(r["files"]) for r in m["repos"]) == 20
    assert all(len(f["sha256"]) == 64 for r in m["repos"] for f in r["files"])
    assert m["archives"][0]["sha256"].startswith("e57f6418")
