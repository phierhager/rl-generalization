#!/usr/bin/env bash
# Regenerates all theory tables/figures and compiles the paper. Run from repo root.
set -euo pipefail
python3 paper/experiments.py
python3 paper/frozenlake_experiment.py
python3 paper/final_validation.py
python3 paper/strengthen_theory.py
python3 paper/plot_hard_profiles.py
python3 -c "import sys; sys.path.insert(0,'paper'); import frozenlake_experiment as f; f.figures()"
python3 -m pytest -q paper/test_final_validation.py paper/test_hard_budget_profiles.py
cd paper && latexmk -pdf -interaction=nonstopmode main.tex
