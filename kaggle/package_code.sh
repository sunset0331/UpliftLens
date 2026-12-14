#!/usr/bin/env bash
# Package the committed code (HEAD) as a private Kaggle dataset for the analysis kernels.
#
#   KAGGLE_OWNER=<your-kaggle-username> kaggle/package_code.sh
#   kaggle datasets create  -p dist/upliftlens-src            # first time
#   kaggle datasets version -p dist/upliftlens-src -m "code"  # afterwards
#   kaggle kernels push -p kaggle/experiment
#
# Only committed files are packaged; the commit hash is stored in COMMIT so every
# result can be traced to the exact code that produced it.
set -euo pipefail

OWNER="${KAGGLE_OWNER:?set KAGGLE_OWNER to your Kaggle username}"
ROOT="$(git rev-parse --show-toplevel)"
OUTDIR="$ROOT/dist/upliftlens-src"

if [ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]; then
  echo "warning: uncommitted changes are NOT included; only HEAD is packaged" >&2
fi

mkdir -p "$OUTDIR"
git -C "$ROOT" archive --format=tar.gz -o "$OUTDIR/upliftlens-src.tar.gz" HEAD
git -C "$ROOT" rev-parse HEAD > "$OUTDIR/COMMIT"
cat > "$OUTDIR/dataset-metadata.json" <<META
{
  "title": "upliftlens-src",
  "id": "$OWNER/upliftlens-src",
  "licenses": [{"name": "unknown"}]
}
META
echo "packaged commit $(cut -c1-7 "$OUTDIR/COMMIT") into $OUTDIR"
