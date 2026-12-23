# Write a held-out task family

Thank you for helping. Your family tests forecasts that will be fixed before anyone runs an agent on it. Please work without looking at the project's results, and do not tell the project how agents behave on your task.

## What a family is

An episode has twelve decisions. For each decision a fair bit is drawn in secret. The agent sees a cue, takes a measuring action, receives readings, and later commits to one of two commands. You decide how the readings depend on the bit and when things happen. The project adds the rules and changes their number.

Create `coverage_study/external/<your_family>.py`:

```python
from coverage_study.tasks import Family

FAMILY = Family(
    name='your_family',
    split='heldout',
    author='Your name',
    evidence=(
        (((0, 0), .9), ((1, 1), .1)),   # bit 0: sequences of readings and their probabilities
        (((0, 0), .1), ((1, 1), .9)),   # bit 1
    ),
    live=1,   # decisions open at the same time: 1, 2 or 3
    pad=2,    # random idle steps before each group of decisions
)
```

## Requirements

- Readings are the integers 0 to 3. Every sequence has the same length, from one to three readings.
- The probabilities for each bit sum to one.
- Someone who sees every reading and knows the evidence law picks the right bit at least 80% of the time.
- The mechanism differs from the ones in `families.py`. State the difference in a docstring. Ideas include readings that matter only together, a reading that says whether another can be trusted, or evidence that cancels.

Check it with:

```bash
python -m coverage_study.families your_family
```

The check confirms that no commitment earns 0, guessing earns 0.50, full information earns 1.00, half the rules earn the predicted amount, and the number of rules changes nothing else.

If your idea does not fit this format, describe it to the project before writing code. The interface can be extended before the freeze.
