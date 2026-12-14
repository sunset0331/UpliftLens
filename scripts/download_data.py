"""Download the public experiment datasets and verify them against published MD5 hashes.

Usage (from the repo root):
    python scripts/download_data.py hillstrom lenta

Hillstrom and Lenta come from the scikit-uplift data releases; the expected
hashes are the ones scikit-uplift (sklift.datasets) publishes for the same
files. Criteo (3.2 GB) is attached to Kaggle kernels as `arashnic/uplift-modeling`
instead of being downloaded here.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RELEASES = "https://github.com/maks-sh/scikit-uplift-data/releases/download"
FILES = {
    "hillstrom": (f"{RELEASES}/hillstrom-v1/hillstorm_no_indices.csv.gz", "hillstrom.csv.gz",
                  "a68a81291f53a14f4e29002629803ba3"),
    "lenta": (f"{RELEASES}/lenta-v1/lenta_dataset.csv.gz", "lenta.csv.gz",
              "6ab28ff0989ed8b8647f530e2e86452f"),
}
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> Path:
    url, filename, expected = FILES[name]
    dest = RAW / filename
    if dest.exists() and md5(dest) == expected:
        print(f"{name}: already present and verified ({dest})")
        return dest
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"{name}: downloading {url}")
    urllib.request.urlretrieve(url, tmp)
    got = md5(tmp)
    if got != expected:
        tmp.unlink()
        raise SystemExit(f"{name}: MD5 mismatch (expected {expected}, got {got}); file discarded")
    tmp.rename(dest)
    print(f"{name}: verified MD5 {got} -> {dest}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", choices=sorted(FILES))
    args = parser.parse_args()
    for name in args.datasets:
        fetch(name)


if __name__ == "__main__":
    sys.exit(main())
