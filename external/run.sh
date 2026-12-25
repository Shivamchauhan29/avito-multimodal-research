#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python inputs.py
python korean.py
python vision.py
python language.py
python evaluate.py
