# Coverage study

Does passing held-out tasks show that an agent will handle tasks that demand more rules? [Protocol](../COVERAGE_PROTOCOL.md)

Run every command from the repository root with Python 3.12 or later.

```bash
python -m pip install -r coverage_study/requirements.txt
python -m unittest discover -s coverage_study/tests -t . -v
```

For an NVIDIA GPU, also install the matching JAX plugin. On Windows, use WSL2.

```bash
python -m pip install "jax[cuda12]==0.12.2"
python -c "import jax; print(jax.devices())"
```

## Pilot

Measure speed first. The run prints interactions per second, including compilation.

```bash
python -m coverage_study.train pilot --agents gru_ppo transformer_ppo --families suspension --budget 1000000 --output results/coverage/speed
```

Then run the pilot. It trains five agents on three families, at six demands and the surface control, with three seeds each. That is 3.15 billion interactions at the budget below, so divide by the measured speed before starting. If memory runs out, add `--batch 7`.

```bash
python -m coverage_study.train pilot --budget 10000000 --output results/coverage/pilot
```

Finished files are skipped, so the same command resumes an interrupted run. Continue only if two standard agents reach 0.80 at `c=1` and fall below it by `c=12`.

## Later stages

```bash
python -m coverage_study.train tune --budget BUDGET --output results/coverage/tune
python -m coverage_study.train calibration --budget BUDGET --settings results/coverage/tune/settings.json --output results/coverage/calibration
python -m coverage_study.predict results/coverage/calibration/*.csv --budget BUDGET --settings results/coverage/tune/settings.json
```

The last command freezes the study. It needs four families from [outside authors](FAMILY_SPEC.md). Commit `lock.json` and `predictions.json` before going on.

```bash
python -m coverage_study.train heldout --budget BUDGET --settings results/coverage/tune/settings.json --output results/coverage/heldout
python -m coverage_study.rule_learner heldout --output results/coverage/rules
python -m coverage_study.analyze results/coverage/heldout/*.csv --rule-learner results/coverage/rules/*.csv --output results/coverage/verdict.json
```
