#!/bin/sh
# Run outside the repository using precomputed, verified inputs in a private directory.
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
test "$#" -eq 1 || { echo 'Usage: sh tools/replay_petfinder.sh /path/to/private-run-directory'; exit 2; }
cd "$1"
for f in full.parquet orig.csv full.npz lang.npz; do test -f "$f"; done
for f in PetFinder_results.csv PetFinder_swaps.csv PetFinder_no_shared_text_results.csv PetFinder_no_shared_text_swaps.csv; do
    test ! -e "$f" || { echo "Refusing to overwrite $f"; exit 1; }
done
# Verify all provided raw inputs using original immutable hashes.
# The original source list includes model and image inputs; only the raw tables
# used by this cached-feature replay are required here.
grep -E '  (full.parquet|orig.csv)$| (full.parquet|orig.csv)$' "$here/external/SHA256SUMS" | sha256sum -c -
sha256sum -c "$here/results/replay/cached_features_sha256.txt"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$here/external/evaluate.py"
python "$here/tools/check_external_replay.py" "$PWD"
