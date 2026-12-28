#!/usr/bin/env bash
# Regenerates all theory tables/figures and compiles the paper. Run from repo root.
set -euo pipefail
python3 paper/experiments.py
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
python3 frozenlake_experiment.py
