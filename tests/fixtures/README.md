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

## Synthetic inference fixtures (T7.1)

`build_inference_fixtures.py` builds `models/` and the small Layer 1-shaped CSV
files used to develop the inference backend. Run it with:

```powershell
.\.venv\Scripts\python.exe -m tests.fixtures.build_inference_fixtures
```

The valid model is a configured Random Forest fitted only to a deterministic
synthetic price series and persisted through `artifacts.save_bundle`. The
dataset rows are synthetic, use the canonical Beras/Sumut series identity,
and are not copied from `data/raw/`. `inference_scenarios.json` maps each
AC-F13 condition to its fixture and expected loader/service behavior. The
registry excludes invalid bundles, so a service request for a series without
a valid registered model returns E-SEL-002; loader checks separately assert
E-ART-001/E-ART-002. Freeze the service clock at `2026-12-18` when testing the
8-day warning and 31-day rejection.

The model variants cover a missing bundle, checksum mismatch, incomplete
metadata, mismatched series identity, and a valid bundle whose feature list
does not match the inference contract (service rejects the latter as
E-ART-004 per `architecture.md`). CSV variants cover insufficient
history, staleness, a recent missing feature value, and history ending before
the model's `data_end`. AC-F13.7 and AC-F13.8 require injected exceptions and
success-then-failure UI outputs, so the manifest records the setup for those
behavioral tests instead of storing artificial files. All metric values in
the synthetic bundle are placeholders for schema validation, not model
performance claims.
