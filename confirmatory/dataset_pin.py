"""Fetch only the published Minari files at the preregistered revision."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


PUBLIC_REVISION = "8e62dc7f7fcb4a19f8f869c65402d4bb60049117"
PUBLIC_FILES = {
    "main_data.hdf5": "b2a72725e8a005e9f2f51cc9ef7ed728a0ee8c26e3d02dd9c24a77982bd2554a",
    "metadata.json": "2ef930148c4369ebcd80d0fa45e76c32c63ce517a03f3afabeef5f429a078ae4",
}
PUBLIC_BASE = f"https://huggingface.co/datasets/farama-minari/mujoco/resolve/{PUBLIC_REVISION}/invertedpendulum/medium-v0/data"


def fetch_public_files(path):
    path.mkdir(parents=True, exist_ok=True)
    for name, digest in PUBLIC_FILES.items():
        output = path / name
        if output.is_file():
            continue
        with tempfile.TemporaryDirectory(dir=path) as staging:
            candidate = Path(staging) / name
            with urlopen(f"{PUBLIC_BASE}/{name}?download=true", timeout=90) as response:
                with candidate.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            with candidate.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError(f"Downloaded Minari file failed checksum verification: {name}")
            candidate.replace(output)
