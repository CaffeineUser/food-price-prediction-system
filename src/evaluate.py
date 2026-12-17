"""Rolling-origin evaluation that shares the application's forecasting path."""
from __future__ import annotations

import pandas as pd

from src import forecasting
from src.errors import FeatureUnavailableError, InsufficientHistoryError
from src.schemas import ForecastSpec


EVALUATION_COLUMNS = ("origin", "h", "y", "y_hat", "target_status")
METRIC_COLUMNS = ("h", "n", "n_mape", "mape_dropped", "MAE", "RMSE", "MAPE", "ME")


def rolling_origin_eval(
    price: pd.Series,
    spec: ForecastSpec,
    origins,
    cfg,
    *,
    target_status: pd.Series | None = None,
    exclude_imputed_targets: bool | None = None,
) -> pd.DataFrame:
    """Evaluate recursive forecasts at chronological origins.

    ``price`` contains the full daily actual series; only values through each
    origin are passed to forecasting. ``target_status`` aligns with ``price``
    and marks label dates such as ``observed`` or ``imputed_ffill``.
    """
    if not isinstance(price, pd.Series) or not isinstance(price.index, pd.DatetimeIndex):
        raise TypeError("price harus berupa pandas.Series dengan DatetimeIndex")
    if not isinstance(spec, ForecastSpec):
        raise TypeError("spec harus berupa ForecastSpec")
    if not price.index.is_monotonic_increasing or not price.index.is_unique:
        raise ValueError("indeks price harus terurut dan unik")
    if target_status is not None:
        if not isinstance(target_status, pd.Series) or not target_status.index.equals(price.index):
            raise ValueError("target_status harus berupa Series dengan indeks sama seperti price")
    if isinstance(origins, pd.DatetimeIndex):
        origin_dates = origins
    else:
        origin_dates = pd.DatetimeIndex(origins)
    if not origin_dates.is_monotonic_increasing or not origin_dates.is_unique:
        raise ValueError("origins harus terurut dan unik")

    ml_cfg = cfg.ml
    horizon = int(ml_cfg["horizon"])
    if exclude_imputed_targets is None:
        exclude_imputed_targets = bool(ml_cfg["eval"]["exclude_imputed_targets"])
    if not isinstance(exclude_imputed_targets, bool):
        raise TypeError("exclude_imputed_targets harus berupa bool")
    statuses = target_status if target_status is not None else pd.Series("observed", index=price.index)
    rows: list[dict] = []
    used_origins = 0
    excluded_origins = 0
    excluded_pairs = 0

    for origin in origin_dates:
        history = price.loc[:origin]
        try:
            result = forecasting.recursive_forecast(history, spec, horizon=horizon, cfg=cfg)
        except (InsufficientHistoryError, FeatureUnavailableError):
            excluded_origins += 1
            continue
        used_origins += 1
        for step, (date, prediction) in enumerate(zip(result.dates, result.values), start=1):
            actual = price.get(date, float("nan"))
            status = statuses.get(date, "missing")
            is_imputed = isinstance(status, str) and status == "imputed_ffill"
            if pd.isna(actual) or (exclude_imputed_targets and is_imputed):
                excluded_pairs += 1
                continue
            rows.append({
                "origin": origin,
                "h": step,
                "y": float(actual),
                "y_hat": float(prediction),
                "target_status": status,
            })

    frame = pd.DataFrame(rows, columns=EVALUATION_COLUMNS)
    frame.attrs["origins_requested"] = len(origin_dates)
    frame.attrs["origins_used"] = used_origins
    frame.attrs["origins_excluded"] = excluded_origins
    frame.attrs["pairs_excluded"] = excluded_pairs
    frame.attrs["exclude_imputed_targets"] = exclude_imputed_targets
    return frame


def compute_metrics(evaluation: pd.DataFrame, cfg) -> pd.DataFrame:
    """Compute price-scale metrics by horizon, macro horizon average, and pooled pairs."""
    required = {"h", "y", "y_hat"}
    missing = required.difference(evaluation.columns)
    if missing:
        raise ValueError(f"evaluation kehilangan kolom wajib: {sorted(missing)}")
    horizon = int(cfg.ml["horizon"])
    eps = float(cfg.ml["eval"]["mape_eps"])
    data = evaluation.loc[:, ["h", "y", "y_hat"]].copy()
    if data[["y", "y_hat"]].isna().any().any():
        raise ValueError("evaluation tidak boleh memuat y atau y_hat kosong")
    if not data["h"].isin(range(1, horizon + 1)).all():
        raise ValueError("nilai h harus berada dalam horizon konfigurasi")
    data["y"] = pd.to_numeric(data["y"], errors="raise").astype(float)
    data["y_hat"] = pd.to_numeric(data["y_hat"], errors="raise").astype(float)
    if not (data[["y", "y_hat"]].map(lambda value: pd.notna(value) and abs(value) != float("inf")).all().all()):
        raise ValueError("y dan y_hat harus terhingga")

    def summarize(group: pd.DataFrame, label) -> dict:
        error = group["y_hat"] - group["y"]
        mape_mask = group["y"] > eps
        mape_values = (error[mape_mask].abs() / group.loc[mape_mask, "y"].abs()) * 100
        return {
            "h": label,
            "n": len(group),
            "n_mape": int(mape_mask.sum()),
            "mape_dropped": int((~mape_mask).sum()),
            "MAE": float(error.abs().mean()) if len(group) else float("nan"),
            "RMSE": float((error.pow(2).mean()) ** 0.5) if len(group) else float("nan"),
            "MAPE": float(mape_values.mean()) if len(mape_values) else float("nan"),
            "ME": float(error.mean()) if len(group) else float("nan"),
        }

    rows = [summarize(data.loc[data["h"] == step], step) for step in range(1, horizon + 1)]
    per_horizon = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    macro = {"h": "macro", "n": int(per_horizon["n"].sum()),
             "n_mape": int(per_horizon["n_mape"].sum()),
             "mape_dropped": int(per_horizon["mape_dropped"].sum())}
    for metric in ("MAE", "RMSE", "MAPE", "ME"):
        values = per_horizon[metric]
        macro[metric] = float(values.mean()) if values.notna().all() else float("nan")
    pooled = summarize(data, "pooled")
    result = pd.concat([per_horizon, pd.DataFrame([macro, pooled])], ignore_index=True)
    return result.loc[:, METRIC_COLUMNS]


def classify_vs_naive(
    metrics: pd.DataFrame,
    naive_metrics: pd.DataFrame,
    cfg,
    *,
    ci_upper_delta_mae: float | None = None,
) -> dict:
    """Compare model to naive by skill and classify using macro MAE thresholds."""
    for label, frame in (("metrics", metrics), ("naive_metrics", naive_metrics)):
        if not {"h", "MAE"}.issubset(frame.columns):
            raise ValueError(f"{label} harus memuat kolom h dan MAE")
        if frame["h"].duplicated().any():
            raise ValueError(f"{label} hanya boleh memiliki satu baris per h")
    model_by_h = metrics.set_index("h")["MAE"]
    naive_by_h = naive_metrics.set_index("h")["MAE"]
    if "macro" not in model_by_h.index or "macro" not in naive_by_h.index:
        raise ValueError("metrics dan naive_metrics harus memuat baris h='macro'")
    threshold_better = float(cfg.ml["selection"]["beats_naive_min_skill"])
    threshold_worse = float(cfg.ml["selection"]["worse_than_naive_max_skill"])

    skill_by_horizon = {}
    for h, model_mae in model_by_h.items():
        if h in ("macro", "pooled"):
            continue
        naive_mae = naive_by_h.get(h, float("nan"))
        skill_by_horizon[int(h)] = (float(1 - model_mae / naive_mae)
                                    if pd.notna(model_mae) and pd.notna(naive_mae) and naive_mae != 0
                                    else None)

    model_macro = model_by_h["macro"]
    naive_macro = naive_by_h["macro"]
    if pd.isna(model_macro) or pd.isna(naive_macro) or naive_macro == 0:
        skill_macro = None
        delta_mae_macro = None
        category = "undetermined"
    else:
        delta_mae_macro = float(model_macro - naive_macro)
        skill_macro = float(1 - model_macro / naive_macro)
        better = skill_macro >= threshold_better and (ci_upper_delta_mae is None or ci_upper_delta_mae < 0)
        if better:
            category = "better_than_naive"
        elif skill_macro <= threshold_worse:
            category = "worse_than_naive"
        else:
            category = "equivalent"

    return {
        "skill_by_horizon": skill_by_horizon,
        "skill_macro": skill_macro,
        "delta_mae_macro": delta_mae_macro,
        "category": category,
    }


def check_suspicious_validation_results(model_metrics: pd.DataFrame, naive_metrics: pd.DataFrame, cfg) -> dict:
    """Flag the two numeric validation alarms fixed by ml-spec §10.2.

    Inputs contain metric rows for validation only. This heuristic triggers an
    investigation; it does not establish leakage or participate in selection.
    """
    required = {"series_id", "model", "split", "h", "MAE"}
    for label, frame in (("model_metrics", model_metrics), ("naive_metrics", naive_metrics)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} kehilangan kolom wajib: {sorted(missing)}")
        if frame.empty or frame["split"].ne("validation").any():
            raise ValueError(f"{label} harus memuat hasil validation saja")
        if frame["MAE"].isna().any() or not pd.to_numeric(frame["MAE"], errors="coerce").map(
                lambda value: pd.notna(value) and abs(value) != float("inf")).all():
            raise ValueError(f"{label}.MAE harus numerik dan terhingga")

    threshold = float(cfg.ml["leakage_alarm"]["h1_skill_vs_naive_gt"])
    horizon = int(cfg.ml["horizon"])
    model_h = pd.to_numeric(model_metrics["h"], errors="coerce")
    naive_h = pd.to_numeric(naive_metrics["h"], errors="coerce")
    candidates = model_metrics.loc[model_h.isin((1, horizon))].copy()
    candidates["_h_numeric"] = model_h.loc[candidates.index]
    baselines = naive_metrics.loc[naive_metrics["model"].eq("naive")
                                  & naive_h.isin((1, horizon))].copy()
    baselines["_h_numeric"] = naive_h.loc[baselines.index]
    if candidates.empty or baselines.empty:
        raise ValueError("Hasil validation memerlukan MAE H1/H7 kandidat dan baseline naive")

    reports = []
    for (series_id, model), rows in candidates.groupby(["series_id", "model"], sort=True):
        by_h = rows.set_index("_h_numeric")["MAE"]
        baseline = baselines.loc[baselines["series_id"].eq(series_id)].set_index("_h_numeric")["MAE"]
        if 1 not in by_h.index or horizon not in by_h.index or 1 not in baseline.index:
            raise ValueError(f"Metrik H1/H{horizon} tidak lengkap untuk {series_id}/{model}")
        model_h1, model_h7 = float(by_h.loc[1]), float(by_h.loc[horizon])
        naive_h1 = float(baseline.loc[1])
        if naive_h1 <= 0:
            raise ValueError(f"MAE naive H1 harus positif untuk {series_id}")
        skill_h1 = 1.0 - model_h1 / naive_h1
        alarms = []
        if skill_h1 > threshold:
            alarms.append("h1_skill_vs_naive_above_threshold")
        if model_h7 <= model_h1:
            alarms.append("mae_does_not_increase_h1_to_h7")
        reports.append({
            "series_id": str(series_id), "model": str(model),
            "mae_h1": model_h1, "mae_h7": model_h7, "naive_mae_h1": naive_h1,
            "skill_h1_vs_naive": skill_h1,
            "h1_skill_threshold": threshold,
            "alarms": alarms, "status": "investigation_required" if alarms else "clear",
        })

    return {
        "split": "validation", "alarm_is_heuristic_not_proof": True,
        "qualitative_checks": "not_scored_without_approved_thresholds",
        "status": "investigation_required" if any(row["alarms"] for row in reports) else "clear",
        "results": reports,
    }
