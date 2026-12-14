# Synthetic test fixtures

`synthetic.py` provides reusable daily time-series inputs and small predictors
for tests that need known values:

- `linear_trend`: `y(d) = d`, with day positions starting at zero.
- `random_walk`: seeded cumulative normal steps; pass the seed explicitly.
- `controlled_gaps`: the linear trend with `NaN` at selected zero-based positions.
- `Lag1PlusOne`, `Lag7Value`, and `NegativeOutput`: minimal `predict(X)` dummies.

Use the project-configured seed rather than defining one in a test:

```python
from src.config import load_config
from tests.fixtures.synthetic import random_walk

series = random_walk(seed=load_config().ml["seed"])
```

All generated series have a continuous daily `DatetimeIndex`; only the
explicitly selected gap positions contain missing values.
