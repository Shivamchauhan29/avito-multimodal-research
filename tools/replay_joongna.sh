#!/bin/sh
# Use a fresh authorized input directory with text.csv, photos/, clip.onnx,
# text.onnx and tokenizer.json. Never redownload live photos for a cached replay.
set -eu
[ "$#" -eq 1 ] || { echo "Usage: $0 PRIVATE_INPUT_DIRECTORY"; exit 2; }
repo="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$1"
grep -E '  (text.csv|text.onnx|tokenizer.json|clip.onnx)$' "$repo/external/SHA256SUMS" | sha256sum -c -
for f in Joongna_pilot_results.csv Joongna_pilot_swaps.csv joongna_replay.log joongna_text_baseline_replay.log; do
    [ ! -e "$f" ] || { echo "Refusing to overwrite $f"; exit 2; }
done
[ -d photos ]
export PYTHONPATH="$repo/external${PYTHONPATH:+:$PYTHONPATH}"
python -u "$repo/external/korea_pilot.py" > joongna_replay.log 2>&1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u "$repo/external/korean.py" > joongna_text_baseline_replay.log 2>&1
for f in Joongna_pilot_results.csv Joongna_pilot_swaps.csv; do
    cmp "$f" "$repo/results/external/$f"
    sha256sum "$f"
done
