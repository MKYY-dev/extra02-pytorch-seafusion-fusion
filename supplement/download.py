"""Only downloads public inputs for the supplemental run. Run from the repository root."""

import hashlib, tarfile, zipfile, concurrent.futures, urllib.request
from pathlib import Path


def get(url, path, sha=None):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=180) as r:
                    data = r.read()
                if path.suffix == ".png":
                    assert data.startswith(b"\x89PNG")
                if sha:
                    assert hashlib.sha256(data).hexdigest() == sha
                path.write_bytes(data)
                break
            except Exception:
                if attempt == 2:
                    raise
    if sha:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    return path


def series(base, pattern, folder, count):
    def item(i):
        get(base + pattern.format(i), Path(folder) / f"{i:03}.png")

    with concurrent.futures.ThreadPoolExecutor(6) as t:
        list(t.map(item, range(1, count + 1)))


get(
    "https://raw.githubusercontent.com/Linfeng-Tang/SeAFusion/f217e1cd4b1cda8ca505d70cfb98481fac552408/model/Fusion/fusionmodel_final.pth",
    "fusion.pth",
    "8d65a7f9a50f36349803368cf9920f40420776995e7e8cc8a56d8d30e499431d",
)


def pair(f):
    get(
        "https://raw.githubusercontent.com/Linfeng-Tang/MSRS/5fa66e33c5ba875eec4de4f5a5bf609bdcc566c5/"
        + f,
        Path("MSRS") / f,
    )


with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(pair, Path("msrs_files.txt").read_text().splitlines()))
