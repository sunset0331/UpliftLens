"""
Kaggle CPU kernel: the full experiment analysis on the large datasets.

Code comes from the private dataset `<owner>/upliftlens-src` (made by
kaggle/package_code.sh from a specific commit, recorded in COMMIT). Data:

  criteo   attached Kaggle dataset `arashnic/uplift-modeling` (13,979,592 rows)
  lenta    downloaded by scripts/download_data.py, which checks the MD5 that
           scikit-uplift publishes (needs internet on the kernel)

Writes /kaggle/working/experiment/<dataset>/ with results.json, report.md,
charts/ and run.json (commit, library versions, wall time). Hillstrom is small
enough to run locally.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

CODE = "/tmp/upliftlens"
OUT = "/kaggle/working/experiment"
DATASETS = ("criteo", "lenta")


def fetch_code() -> str:
    if os.path.exists(CODE):
        shutil.rmtree(CODE)
    tars = glob.glob("/kaggle/input/**/upliftlens-src.tar.gz", recursive=True)
    if tars:
        os.makedirs(CODE)
        with tarfile.open(tars[0]) as t:
            try:
                t.extractall(CODE, filter="data")
            except TypeError:
                t.extractall(CODE)
    else:
        hits = glob.glob("/kaggle/input/**/src/experiment/analysis.py", recursive=True)
        if not hits:
            raise SystemExit("Code dataset not found: attach <owner>/upliftlens-src.")
        shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))), CODE)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    return open(commits[0]).read().strip() if commits else "unknown"


def versions() -> dict:
    import importlib.metadata as md

    out = {}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "matplotlib"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "not installed"
    out["cpus"] = os.cpu_count()
    return out


def data_path(name: str) -> str:
    if name == "criteo":
        return glob.glob("/kaggle/input/**/criteo-uplift-v2.1.csv", recursive=True)[0]
    subprocess.run([sys.executable, "scripts/download_data.py", name], cwd=CODE, check=True)
    return {"lenta": f"{CODE}/data/raw/lenta.csv.gz", "hillstrom": f"{CODE}/data/raw/hillstrom.csv.gz"}[name]


def main() -> None:
    commit = fetch_code()
    print(f"commit={commit}", flush=True)
    for name in DATASETS:
        start = time.time()
        out = f"{OUT}/{name}"
        data = data_path(name)
        print(f"== {name}: {data}", flush=True)
        subprocess.run(
            [sys.executable, "scripts/run_experiment_analysis.py", "--dataset", name, "--data", data,
             "--out", out, "--folds", "3"],
            cwd=CODE, check=True,
        )
        with open(f"{out}/run.json", "w") as f:
            json.dump({"commit": commit, "dataset": name, "versions": versions(),
                       "minutes": round((time.time() - start) / 60, 1)}, f, indent=2)
        print(f"{name} done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
