import zipfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

import omnisearch
from omnisearch import Search


class FakeModel:
    def encode(self, item, normalize_embeddings: bool = True):
        seed = repr(item.size) if isinstance(item, Image.Image) else str(item)
        vec = np.zeros(8, dtype=np.float32)
        for idx, ch in enumerate(seed.encode("utf-8")):
            vec[idx % 8] += (ch % 31) + 1
        if normalize_embeddings and np.linalg.norm(vec) > 0:
            vec /= np.linalg.norm(vec)
        return vec


@pytest.fixture
def engine():
    s = Search()
    s._model = FakeModel()  # type: ignore[assignment]
    return s


def test_store_folder_indexes_supported_files(tmp_path, engine, monkeypatch):
    (tmp_path / "app.py").write_text("print('hi')", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    (tmp_path / ".secret.txt").write_text("skip", encoding="utf-8")
    Image.new("RGB", (10, 10)).save(tmp_path / "pic.png")

    with zipfile.ZipFile(tmp_path / "arch.zip", "w") as zf:
        zf.writestr("a.txt", "hello")

    (tmp_path / "doc.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(
        omnisearch.pdf,
        "PdfReader",
        MagicMock(return_value=SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda: "Page 1")])),
    )

    engine.store_folder(tmp_path)

    assert str(tmp_path / "app.py") in engine.database
    assert str(tmp_path / "pic.png") in engine.database
    assert str(tmp_path / "arch.zip") in engine.database
    assert f"{tmp_path / 'doc.pdf'} (Page 1)" in engine.database
    assert str(tmp_path / "empty.txt") not in engine.database
    assert str(tmp_path / ".secret.txt") not in engine.database


def test_database_roundtrip(tmp_path, engine, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine.database = {"a.txt": np.array([1.0, 0.0], dtype=np.float32)}
    engine.store_database()

    loaded = Search()
    loaded.open_database()
    assert np.allclose(loaded.database["a.txt"], np.array([1.0, 0.0], dtype=np.float32))


def test_search_folders_filters_and_ranking(engine):
    engine._model.encode = MagicMock(return_value=np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32))
    engine.database = {
        "img.png": np.array([0.9, 0.1, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        "code.py": np.array([0.8, 0.2, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        "pack.zip": np.array([0.7, 0.3, 0, 0, 0, 0, 0, 0], dtype=np.float32),
    }

    res = engine.search_folders("q", 0)
    assert res.startswith("Top 3 Results:")
    assert res.index("img.png") < res.index("code.py") < res.index("pack.zip")
    assert "Results: code.py" in engine.search_folders("q", 3)


def test_search_folders_empty_and_invalid_filter(engine):
    engine.database = {"only.py": np.ones(8, dtype=np.float32)}
    assert engine.search_folders("q", 1) == "No files found for that category!"
    with pytest.raises(SystemExit, match="Enter A Filter"):
        engine.search_folders("q", 99)
