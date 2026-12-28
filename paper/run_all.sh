#!/usr/bin/env bash
# Regenerates all theory tables/figures and compiles the paper. Run from repo root.
set -euo pipefail
python3 paper/experiments.py
python3 paper/frozenlake_experiment.py
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
