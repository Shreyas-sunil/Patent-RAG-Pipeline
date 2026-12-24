"""Offline checks: python -m pytest test_pipeline.py"""
import importlib
import json
import sys
import time
import zipfile
from email.utils import formatdate

from common import identify, retry_after, vkey

extract = importlib.import_module("05_extract")
index = importlib.import_module("07_build_index")


def test_retry_after_accepts_numbers_and_dates():
    assert retry_after("7") == 7
    assert 50 <= retry_after(formatdate(time.time() + 60, usegmt=True)) <= 60
    assert retry_after(None, 60) == 60
    assert retry_after("soon", 5) == 5


def test_identify_spec_names():
    assert identify("38331-i60.zip") == ("3GPP", "38.331", "18.6.0")
    assert identify("ts_138331v180600p.pdf") == ("ETSI", "TS 138 331", "18.6.0")
    assert vkey("18.10.0") > vkey("18.6.0")


def test_same_name_in_two_folders_is_kept(tmp_path):
    z = tmp_path / "spec.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a/doc.txt", "one")
        f.writestr("b/doc.txt", "two")
    assert extract.safe_extract(z) == 2
    assert {p.read_text() for p in (tmp_path / "spec").glob("*.txt")} == {"one", "two"}


def test_delete_keeps_corrupt_archives(tmp_path):
    (tmp_path / "bad.ZIP").write_bytes(b"not a zip")
    with zipfile.ZipFile(tmp_path / "good.ZIP", "w") as f:
        f.writestr("doc.txt", "text")
    extract.unzip_all(tmp_path, delete=True)
    assert (tmp_path / "bad.ZIP").exists()
    assert not (tmp_path / "good.ZIP").exists()


def test_named_file_is_indexed_again(tmp_path, monkeypatch, capsys):
    chunks = tmp_path / "b.jsonl"
    chunks.write_text("".join(json.dumps({"doc": f"US{i}", "section": "abstract", "text": f"text {i}"}) + "\n"
                              for i in range(3)))
    monkeypatch.setattr(index, "load_config", lambda: {"paths": {"chunks": tmp_path}})
    monkeypatch.setattr(sys, "argv", ["07", str(chunks), "--fake", "--qdrant-path", str(tmp_path / "q")])
    for _ in range(2):
        index.main()
        assert "Indexed 3 chunks" in capsys.readouterr().out
