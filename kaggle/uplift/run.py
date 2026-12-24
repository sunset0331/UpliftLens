"""
Kaggle CPU kernel: Part B (held-out uplift modelling) on the two large experiments.

Code comes from the private dataset `<owner>/upliftlens-src` (kaggle/package_code.sh,
one commit, recorded in COMMIT). Data, as in Part A:

  lenta    downloaded by scripts/download_data.py, checked against scikit-uplift's MD5
  criteo   the attached Kaggle dataset `arashnic/uplift-modeling` (13,979,592 rows)

Both get the inverse-propensity sensitivity check, because Part A found their arms
differ before treatment. Writes /kaggle/working/uplift/<dataset>/ with results.json,
report.md, charts/ and run.json. Hillstrom and the simulated data run locally.
"""

import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

CODE = "/tmp/upliftlens"
OUT = "/kaggle/working/uplift"
RUNS = {"lenta": 500, "criteo": 300}  # dataset -> bootstrap draws (Criteo's test set has 4.2 million users)


def fetch_code() -> str:
    if os.path.exists(CODE):
        shutil.rmtree(CODE)
    tars = glob.glob("/kaggle/input/**/upliftlens-src.tar.gz", recursive=True)
    if tars:
        os.makedirs(CODE)
        with tarfile.open(tars[0]) as t:
            t.extractall(CODE, filter="data")
    else:  # Kaggle unpacks archives on upload
        hits = glob.glob("/kaggle/input/**/src/uplift/evaluate.py", recursive=True)
        if not hits:
            raise SystemExit("Code dataset not found: attach <owner>/upliftlens-src.")
        shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))), CODE)
    commits = glob.glob("/kaggle/input/**/COMMIT", recursive=True)
    commit = open(commits[0]).read().strip() if commits else "unknown"
    with open(f"{CODE}/COMMIT", "w") as f:  # read by run_uplift.py for run.json
        f.write(commit)
    return commit


def data_path(name: str) -> str:
    if name == "criteo":
        return glob.glob("/kaggle/input/**/criteo-uplift-v2.1.csv", recursive=True)[0]
    subprocess.run([sys.executable, "scripts/download_data.py", name], cwd=CODE, check=True)
    return f"{CODE}/data/raw/{name}.csv.gz"


def main() -> None:
    commit = fetch_code()
    print(f"commit={commit} cpus={os.cpu_count()}", flush=True)
    for name, draws in RUNS.items():
        start = time.time()
        data = data_path(name)
        print(f"== {name}: {data}", flush=True)
        subprocess.run([sys.executable, "scripts/run_uplift.py", "--dataset", name, "--data", data, "--ipw",
                        "--bootstrap", str(draws), "--out", f"{OUT}/{name}"], cwd=CODE, check=True)
        print(f"{name} done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
