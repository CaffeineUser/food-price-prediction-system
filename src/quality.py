"""Read-only quality checks for Layer 1 data (T3.6)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.raw_manifest import RawManifestVerification

CHECK_IDS = tuple(f"V{i:02}" for i in range(1, 19))
REQUIRED = {"date", "commodity_id", "commodity_name_source", "region_id", "region_name_source",
            "price_level", "price_idr", "unit", "obs_status", "is_imputed", "gap_length", "source_name",
            "source_file", "retrieved_at", "series_id"}
KNOWN = REQUIRED | {"outlier_flag", "_quality_date"}


@dataclass(frozen=True)
class QualityContext:
    reference_date: date | None = None
    raw_manifest: RawManifestVerification | None = None
    commodity_mapping: pd.DataFrame | None = None
    region_mapping: pd.DataFrame | None = None
    pihps_df: pd.DataFrame | None = None


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    status: str
    severity: str
    message: str
    details: Any = field(default_factory=dict)

    def __post_init__(self):
        if self.check_id not in CHECK_IDS or self.status not in {"pass", "warn", "block", "not_evaluated"} or self.severity not in {"WARN", "BLOCK"}:
            raise ValueError("CheckResult memiliki ID/status/severity tidak valid")
        if (self.status == "block" and self.severity != "BLOCK") or (self.status == "warn" and self.severity != "WARN"):
            raise ValueError("Kombinasi status dan severity bertentangan")


@dataclass(frozen=True)
class SeriesQualityReport:
    series_id: str
    checks: tuple[CheckResult, ...]
    date_range: Any
    gate_status: str
    decisions: tuple[str, ...] = ()
    observations: Any = field(default_factory=dict)
    gaps: Any = field(default_factory=dict)
    source: Any = field(default_factory=dict)
    duplicates: Any = field(default_factory=dict)
    price_stats: Any = field(default_factory=dict)
    outliers_flagged: int = 0
    breakpoints: Any = None
    eligible_rows: Any = field(default_factory=dict)

    def __post_init__(self):
        ids = tuple(c.check_id for c in self.checks)
        if ids != CHECK_IDS:
            raise ValueError("QualityReport harus memiliki V01-V18 tepat satu kali dan berurutan")
        if self.gate_status not in {"PASS", "FAIL"}:
            raise ValueError("gate_status harus PASS atau FAIL")


@dataclass(frozen=True)
class QualityReport:
    series_reports: tuple[SeriesQualityReport, ...]


def _check(cid, status, severity, message, details=None):
    from types import MappingProxyType
    frozen = MappingProxyType(dict(details or {})) if isinstance(details, dict) else details
    return CheckResult(cid, status, severity, message, frozen)


def _feature_eligibility(prices: pd.Series, features: tuple[str, ...]) -> pd.Series:
    """Mask rows with a non-null target and all configured catalog features."""
    past = prices.shift(1)
    feature_values = {}
    for name in features:
        if name.startswith("lag_"):
            feature_values[name] = prices.shift(int(name.removeprefix("lag_")))
        elif name.startswith("rolling_mean_") or name.startswith("rolling_std_"):
            kind, window = name.rsplit("_", 1)
            window = int(window)
            rolling = past.rolling(window, min_periods=window)
            feature_values[name] = rolling.mean() if kind == "rolling_mean" else rolling.std(ddof=1)
        elif name == "day_of_week":
            feature_values[name] = pd.Series(prices.index.day_of_week, index=prices.index)
        elif name == "month":
            feature_values[name] = pd.Series(prices.index.month, index=prices.index)
        else:
            raise ValueError(f"Fitur katalog tidak dikenal: {name}")
    if not feature_values:
        raise ValueError("Katalog fitur kosong")
    return prices.notna() & pd.DataFrame(feature_values, index=prices.index).notna().all(axis=1)


def _v14_result(group: pd.DataFrame, cfg) -> tuple[CheckResult, list[dict[str, Any]]]:
    """Screen 90-day median shifts; candidates are warnings for manual interpretation."""
    required = {"_quality_date", "obs_status", "price_idr"}
    missing = sorted(required - set(group.columns))
    if missing:
        return _check("V14", "not_evaluated", "WARN", "V14 input columns unavailable",
                      {"missing_columns": missing}), []

    dated = group.loc[group["_quality_date"].notna()].copy()
    if dated["_quality_date"].duplicated().any():
        return _check("V14", "not_evaluated", "WARN", "V14 requires unique calendar dates",
                      {"reason": "duplicate_dates"}), []
    if dated.empty:
        return _check("V14", "not_evaluated", "WARN", "V14 date range unavailable",
                      {"reason": "no_valid_dates"}), []

    settings = cfg.data_spec["gate"]
    window_days = int(settings["v14_median_window_days"])
    change_threshold_pct = float(settings["v14_shift_warn_pct"])
    max_missing_fraction = float(settings["max_pct_missing_raw"])
    min_valid_observations = math.ceil(window_days * (1 - max_missing_fraction))
    calendar = pd.date_range(dated["_quality_date"].min(), dated["_quality_date"].max(), freq="D")
    prices = pd.to_numeric(dated["price_idr"], errors="coerce")
    original_valid = dated["obs_status"].eq("observed") & prices.gt(0)
    median_valid = dated["obs_status"].isin({"observed", "imputed_ffill"}) & prices.gt(0)
    observed_by_date = pd.Series(prices.loc[original_valid].to_numpy(),
                                 index=pd.DatetimeIndex(dated.loc[original_valid, "_quality_date"])).reindex(calendar)
    median_by_date = pd.Series(prices.loc[median_valid].to_numpy(),
                               index=pd.DatetimeIndex(dated.loc[median_valid, "_quality_date"])).reindex(calendar)

    if len(calendar) < 2 * window_days:
        return _check("V14", "not_evaluated", "WARN", "Insufficient calendar range for V14 windows",
                      {"window_days": window_days, "calendar_days": len(calendar),
                       "minimum_valid_observations_per_window": min_valid_observations}), []

    candidates: list[dict[str, Any]] = []
    evaluated_windows = 0
    insufficient_windows = 0
    minimum_observed_in_window = window_days
    for position in range(window_days, len(calendar) - window_days + 1):
        before_original = observed_by_date.iloc[position - window_days:position].dropna()
        after_original = observed_by_date.iloc[position:position + window_days].dropna()
        minimum_observed_in_window = min(minimum_observed_in_window,
                                         len(before_original), len(after_original))
        if len(before_original) < min_valid_observations or len(after_original) < min_valid_observations:
            insufficient_windows += 1
            continue
        before = median_by_date.iloc[position - window_days:position].dropna()
        after = median_by_date.iloc[position:position + window_days].dropna()
        if before.empty or after.empty:
            continue
        median_before = float(before.median())
        median_after = float(after.median())
        if median_before <= 0:
            continue
        evaluated_windows += 1
        shift_pct = (median_after / median_before - 1) * 100
        if abs(median_after - median_before) * 100 >= median_before * change_threshold_pct:
            candidates.append({"date": calendar[position].date().isoformat(),
                               "median_before": round(median_before, 2),
                               "median_after": round(median_after, 2),
                               "shift_pct": round(shift_pct, 2)})

    if evaluated_windows == 0 or insufficient_windows:
        return _check("V14", "not_evaluated", "WARN", "V14 cannot evaluate every full window at the minimum valid-observation count",
                      {"window_days": window_days,
                       "minimum_valid_observations_per_window": min_valid_observations,
                       "minimum_observed_in_any_window": minimum_observed_in_window,
                       "evaluated_windows": evaluated_windows,
                       "insufficient_windows": insufficient_windows}), []

    periods: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_date = pd.Timestamp(candidate["date"])
        if periods and candidate_date == pd.Timestamp(periods[-1]["end_date"]) + pd.Timedelta(days=1):
            periods[-1]["end_date"] = candidate["date"]
            periods[-1]["candidate_days"] += 1
            periods[-1]["max_abs_shift_pct"] = max(periods[-1]["max_abs_shift_pct"],
                                                    abs(candidate["shift_pct"]))
        else:
            periods.append({"classification": "candidate", "start_date": candidate["date"],
                            "end_date": candidate["date"],
                            "candidate_days": 1, "max_abs_shift_pct": abs(candidate["shift_pct"])})
    max_positive = max(candidates, key=lambda item: item["shift_pct"], default=None)
    max_negative = min(candidates, key=lambda item: item["shift_pct"], default=None)
    details = {"window_days_each_side": window_days,
               "minimum_valid_observations_per_window": min_valid_observations,
               "minimum_observed_in_any_window": minimum_observed_in_window,
               "change_threshold_pct": change_threshold_pct,
               "evaluated_windows": evaluated_windows,
               "candidate_window_count": len(candidates),
               "candidate_periods": periods,
               "max_positive_shift": max_positive,
               "max_negative_shift": max_negative,
               "interpretation": "Candidate shifts require the documented manual review; a price movement alone is not proof of a reporting or definition break."}
    status = "warn" if candidates else "pass"
    message = "Candidate median shifts require manual interpretation" if candidates else "No candidate structural shifts"
    return _check("V14", status, "WARN", message, details), periods


def write_quality_reports(report: QualityReport, output_dir: str | Path) -> tuple[Path, ...]:
    """Write deterministic per-series JSON reports; caller owns the output location."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for item in report.series_reports:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", item.series_id):
            raise ValueError(f"series_id tidak aman untuk nama berkas: {item.series_id!r}")
        payload = {
            "series_id": item.series_id, "source": item.source,
            "date_range": item.date_range, "observations": item.observations,
            "gaps": item.gaps, "duplicates": item.duplicates,
            "price_stats": item.price_stats, "outliers_flagged": item.outliers_flagged,
            "breakpoints": item.breakpoints if item.breakpoints is not None else [],
            "eligible_rows": item.eligible_rows,
            "checks": [{"check_id": c.check_id, "status": c.status, "severity": c.severity,
                        "message": c.message, "details": c.details} for c in item.checks],
            "gate_status": item.gate_status, "decisions": item.decisions,
        }
        path = target / f"quality_report_{item.series_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True,
                                   default=_json_default) + "\n", encoding="utf-8")
        written.append(path)
    return tuple(written)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()
    if hasattr(value, "items"):
        return dict(value)
    if isinstance(value, (tuple, set)):
        return list(value)
    raise TypeError(f"Nilai tidak dapat diserialisasi ke JSON: {type(value).__name__}")


def _jakarta_calendar_date(value):
    """Parse a retrieval date as a WIB calendar date; reject naive datetimes."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            try:
                return date.fromisoformat(text)
            except ValueError:
                return None
        try:
            value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone(timedelta(hours=7))).date()
    return None


def run_checks(df: pd.DataFrame, cfg, context: QualityContext | None = None) -> QualityReport:
    """Return an aggregate report with one quality report per series."""
    ctx = context
    data = df.copy(deep=True)
    if "series_id" not in data:
        raise ValueError("Layer 1 requiere series_id para generar QualityReport")
    parsed = pd.to_datetime(data["date"], format="ISO8601", errors="coerce") if "date" in data else pd.Series(pd.NaT, index=data.index)
    data["_quality_date"] = parsed.dt.normalize()
    overall_ranges = {}
    groups = list(data.groupby("series_id", sort=True, dropna=False))
    reports = []
    for sid, group in groups:
        ds = group["_quality_date"].dropna()
        overall_ranges[str(sid)] = (ds.min(), ds.max()) if len(ds) else (pd.NaT, pd.NaT)
    valid_ranges = [r for r in overall_ranges.values() if not pd.isna(r[0])]
    if len(valid_ranges) > 1:
        intersection_start, intersection_end = max(x[0] for x in valid_ranges), min(x[1] for x in valid_ranges)
        days = max(0, (intersection_end-intersection_start).days+1)
        if days == 0: intersection_start = intersection_end = pd.NaT
    else:
        intersection_start = intersection_end = pd.NaT; days = 0
    v17_details = {"compared_series": sorted(overall_ranges), "ranges": {k: [str(v[0].date()) if not pd.isna(v[0]) else None, str(v[1].date()) if not pd.isna(v[1]) else None] for k,v in overall_ranges.items()}, "intersection_start": None if pd.isna(intersection_start) else str(intersection_start.date()), "intersection_end": None if pd.isna(intersection_end) else str(intersection_end.date()), "intersection_days": days, "coverage": {k: (100*days/((v[1]-v[0]).days+1) if days and not pd.isna(v[0]) else 0.0) for k,v in overall_ranges.items()}}
    invalid_range_count=sum(pd.isna(v[0]) for v in overall_ranges.values())
    v17status="not_evaluated" if len(overall_ranges)<2 or invalid_range_count else ("pass" if all(v==valid_ranges[0] for v in valid_ranges) else "warn")
    v17result=_check("V17",v17status,"WARN","Cross-series date range",v17_details)
    for sid, g in data.groupby("series_id", sort=True, dropna=False):
        checks = []
        def add(status, sev, msg, det=None): checks.append(_check(f"V{len(checks)+1:02}", status, sev, msg, det))
        m = ctx.raw_manifest if ctx else None
        if m is None or not m.verification_completed or not m.directory_scan_completed: add("not_evaluated","BLOCK","Manifest verification unavailable or incomplete")
        elif not m.manifest_available or not m.manifest_readable or m.errors or m.checked_file_count != m.expected_file_count or any(not f.file_exists or not f.manifest_entry_present or f.metadata_valid is not True for f in m.files): add("block","BLOCK","Raw manifest integrity failed", {"errors":m.errors})
        else: add("pass","BLOCK","Raw manifest integrity passed")
        missing=sorted(REQUIRED-set(g.columns)); unknown=sorted(set(g.columns)-KNOWN)
        type_errors=[]
        for col in set(g.columns)&REQUIRED:
            if col == "date":
                original=g[col]
                date_only=original.map(lambda x: isinstance(x,str) and len(x.strip())==10 or isinstance(x,datetime) and x.time()==time(0,0) or isinstance(x,date) and not isinstance(x,datetime))
                if g["_quality_date"].isna().any() or not date_only.all(): type_errors.append(col)
                continue
            if col=="price_idr":
                if not pd.api.types.is_float_dtype(g[col]) and not g[col].isna().all(): type_errors.append(col)
            elif col=="is_imputed":
                if not pd.api.types.is_bool_dtype(g[col]): type_errors.append(col)
            elif col=="gap_length":
                if not pd.api.types.is_integer_dtype(g[col]): type_errors.append(col)
            elif col in {"source_file","retrieved_at"}:
                allowed_missing=g.obs_status.eq("missing") if "obs_status" in g else pd.Series(False,index=g.index)
                if (g[col].isna() & ~allowed_missing).any(): type_errors.append(col)
                values=g.loc[g[col].notna(),col]
                if col=="source_file" and any(not isinstance(x,str) for x in values): type_errors.append(col)
                if col=="retrieved_at":
                    parsed_times=pd.to_datetime(values,errors="coerce",utc=True)
                    if parsed_times.isna().any() or any(not isinstance(x,(str,pd.Timestamp,date)) for x in values): type_errors.append(col)
                continue
            elif g[col].isna().any() or any(not isinstance(x,str) for x in g[col]): type_errors.append(col)
        add("block" if missing or unknown or type_errors else "pass","BLOCK","Layer 1 schema validation",{"missing":missing,"unknown":unknown,"invalid_types":sorted(type_errors)})
        date_bad=g["_quality_date"].isna().any() or ctx is None or ctx.reference_date is None
        future=False
        if ctx and ctx.reference_date and "_quality_date" in g: future=(g["_quality_date"].dropna().dt.date > ctx.reference_date).any()
        add("not_evaluated" if ctx is None or ctx.reference_date is None else ("block" if date_bad or future else "pass"),"BLOCK","Date validation",{"invalid":bool(g["_quality_date"].isna().any()),"future":bool(future)})
        if not ctx or ctx.commodity_mapping is None or ctx.region_mapping is None:
            add("not_evaluated","BLOCK","Commodity/region mapping unavailable")
        else:
            cm=ctx.commodity_mapping.to_dict("records"); rm=ctx.region_mapping.to_dict("records"); bad=[]
            for ix,row in g.iterrows():
                key=lambda x:str(x).strip().casefold()
                c=[x for x in cm if key(x.get("source_name"))==key(row.get("source_name")) and key(x.get("commodity_name_source"))==key(row.get("commodity_name_source"))]
                r=[x for x in rm if key(x.get("source_name"))==key(row.get("source_name")) and key(x.get("region_name_source"))==key(row.get("region_name_source"))]
                if len(c)!=1 or len(r)!=1: bad.append({"row":int(ix),"reason":"unknown or ambiguous mapping"}); continue
                cc,rr=c[0],r[0]
                if (str(row.get("commodity_id"))!=str(cc.get("commodity_id")) or str(row.get("region_id"))!=str(rr.get("region_id")) or key(row.get("price_level"))!=key(cc.get("price_level_canonical")) or key(row.get("unit"))!=key(cc.get("unit"))): bad.append({"row":int(ix),"reason":"mapped id, level, or unit mismatch"})
            add("block" if bad else "pass","BLOCK","Mapping validation",{"invalid_rows":bad})
        bad5=("price_level" not in g or "unit" not in g or g.price_level.isna().any() or g.unit.isna().any() or g.price_level.nunique(dropna=True)!=1 or g.unit.nunique(dropna=True)!=1)
        add("block" if bad5 else "pass","BLOCK","Price level/unit consistency",{})
        dup=g.duplicated(["_quality_date","series_id"],keep=False).any() if "series_id" in g else False
        add("block" if dup else "pass","BLOCK","Duplicate date-series keys",{"rows":g.index[g.duplicated(["_quality_date","series_id"],keep=False)].tolist() if dup else []})
        v7bad=[]
        v7_required={"obs_status","price_idr","is_imputed","source_file","retrieved_at"}
        v7_missing=sorted(v7_required-set(g.columns))
        if not v7_missing:
            ordered=g.sort_values("_quality_date")
            for i,r in ordered.iterrows():
                st=r.obs_status; price=r.price_idr; source=r.get("source_file"); retrieved=r.get("retrieved_at")
                hasprov=pd.notna(source) and bool(str(source).strip()) and pd.notna(retrieved) and bool(str(retrieved).strip())
                bad=st not in {"observed","imputed_ffill","missing","source_missing","invalid_removed"}
                numeric_price=pd.to_numeric(pd.Series([price]),errors="coerce").iloc[0]
                bad |= st in ("observed","imputed_ffill") and (pd.isna(numeric_price) or numeric_price<=0)
                bad |= st in ("missing","source_missing","invalid_removed") and not pd.isna(price)
                flag=r.get("is_imputed",False)
                bad |= pd.isna(flag) or flag != (st=="imputed_ffill")
                bad |= st=="missing" and (pd.notna(source) or pd.notna(retrieved))
                bad |= st in ("observed","imputed_ffill","source_missing","invalid_removed") and not hasprov
                if st=="imputed_ffill":
                    prev=ordered.loc[ordered["_quality_date"].eq(r["_quality_date"]-pd.Timedelta(days=1))]
                    bad |= prev.empty
                    if not prev.empty:
                        provider=prev.iloc[-1]
                        bad |= provider.obs_status not in {"observed","imputed_ffill"} or str(provider.source_file)!=str(source) or str(provider.retrieved_at)!=str(retrieved)
                        cursor=provider
                        while not bad and cursor.obs_status=="imputed_ffill":
                            earlier=ordered.loc[ordered["_quality_date"].eq(cursor["_quality_date"]-pd.Timedelta(days=1))]
                            if earlier.empty: bad=True; break
                            cursor=earlier.iloc[-1]
                            bad |= cursor.obs_status not in {"observed","imputed_ffill"} or str(cursor.source_file)!=str(source) or str(cursor.retrieved_at)!=str(retrieved)
                        bad |= cursor.obs_status!="observed"
                if bad: v7bad.append({"row":int(i),"status":st,"price_idr":None if pd.isna(price) else price,"is_imputed":r.get("is_imputed"),"source_file":None if pd.isna(source) else source,"retrieved_at":None if pd.isna(retrieved) else retrieved})
        add("not_evaluated" if v7_missing else ("block" if v7bad else "pass"),"BLOCK","Price/status/provenance validity",{"missing_columns":v7_missing,"invalid_rows":v7bad})
        days_n = 0
        dmin, dmax = g["_quality_date"].min(), g["_quality_date"].max()
        if pd.notna(dmin) and pd.notna(dmax): days_n = (dmax-dmin).days+1
        complete_days = set(g["_quality_date"].dropna())
        missing_days = [d for d in pd.date_range(dmin, dmax, freq="D") if d not in complete_days] if days_n else []
        invalid_dates=g["_quality_date"].isna().any()
        add("not_evaluated" if invalid_dates or not days_n else ("block" if missing_days else "pass"),"BLOCK","Calendar continuity",{"missing_dates":[str(d.date()) for d in missing_days],"calendar_days":days_n,"invalid_date_rows":g.index[g["_quality_date"].isna()].tolist()})
        cats={s:int(g.loc[g.obs_status.eq(s),"_quality_date"].nunique()) if "obs_status" in g else 0 for s in ("missing","imputed_ffill","source_missing","invalid_removed")}
        unavailable=int(g.loc[g.obs_status.isin(cats),"_quality_date"].nunique()) if "obs_status" in g and days_n else 0
        miss_pct=unavailable/days_n if days_n else None; miss_limit=cfg.data_spec["gate"]["max_pct_missing_raw"]
        category_overlap=bool(g.loc[g.obs_status.isin(cats)].groupby("_quality_date").obs_status.nunique().gt(1).any()) if "obs_status" in g else False
        add("not_evaluated" if not days_n or "obs_status" not in g else ("block" if miss_pct>miss_limit else "pass"),"BLOCK","Raw observation availability",{"category_days":cats,"category_counts_may_overlap":category_overlap,"unavailable_days":unavailable,"calendar_days":days_n,"fraction":miss_pct,"threshold":miss_limit})
        gap_values=pd.to_numeric(g.get("gap_length",pd.Series(dtype=float)),errors="coerce")
        invalid_gaps=gap_values.isna().any()
        max_gap=int(gap_values.max()) if len(gap_values) and pd.notna(gap_values.max()) else 0
        gap_limit=cfg.data_spec["gate"]["max_calendar_gap_days"]
        add("not_evaluated" if invalid_gaps else ("block" if max_gap>gap_limit else ("warn" if max_gap>7 else "pass")),"BLOCK" if invalid_gaps or max_gap>gap_limit else "WARN","Original maximum gap_length",{"max_gap_days":None if invalid_gaps else max_gap,"threshold":gap_limit,"invalid_rows":g.index[gap_values.isna()].tolist()})
        min_days=cfg.data_spec["gate"]["min_calendar_days"]
        add("not_evaluated" if not days_n else ("block" if days_n<min_days else "pass"),"BLOCK","Minimum calendar range",{"calendar_days":days_n,"minimum":min_days})
        if "outlier_flag" not in g: add("not_evaluated","WARN","outlier_flag unavailable",{"threshold":cfg.data_spec["outlier"]["daily_change_flag_pct"]})
        elif not pd.api.types.is_bool_dtype(g["outlier_flag"]): add("not_evaluated","WARN","outlier_flag has invalid type",{"invalid_rows":g.index[~g["outlier_flag"].map(lambda x:isinstance(x,(bool,)) or pd.isna(x))].tolist(),"threshold":cfg.data_spec["outlier"]["daily_change_flag_pct"]})
        else:
            flagged=g.loc[g.outlier_flag.fillna(False)]; add("warn" if len(flagged) else "pass","WARN","Preprocessing daily outlier flags",{"count":len(flagged),"dates":[str(x.date()) for x in flagged._quality_date],"threshold":cfg.data_spec["outlier"]["daily_change_flag_pct"]})
        streak_limit=cfg.data_spec["outlier"]["constant_streak_warn_days"]; longest=run=0; prevday=prevprice=None; run_start=best_start=best_end=None
        for _, row in g.sort_values("_quality_date").iterrows():
            numeric_price=pd.to_numeric(pd.Series([row.get("price_idr")]),errors="coerce").iloc[0]
            ok=row.get("obs_status")=="observed" and pd.notna(numeric_price) and numeric_price>0
            day=row["_quality_date"]
            if ok and prevday is not None and (day-prevday).days==1 and row.price_idr==prevprice: run+=1
            elif ok: run=1; run_start=day
            else: run=0
            if run>longest: longest=run; best_start=run_start; best_end=day
            prevday=day if ok else None; prevprice=numeric_price if ok else None
        add("warn" if longest>=streak_limit else "pass","WARN","Observed constant-price streak",{"longest_days":longest,"start_date":str(best_start.date()) if best_start is not None else None,"end_date":str(best_end.date()) if best_end is not None else None,"threshold":streak_limit})
        v14_result, breakpoints = _v14_result(g, cfg)
        checks.append(v14_result)
        imp=cats["imputed_ffill"]; imp_pct=imp/days_n if days_n else None; imp_limit=cfg.data_spec["gate"]["max_pct_imputed"]
        add("not_evaluated" if not days_n or "obs_status" not in g else ("block" if imp_pct>imp_limit else "pass"),"BLOCK","Imputation percentage",{"imputed_days":imp,"calendar_days":days_n,"fraction":imp_pct,"threshold":imp_limit})
        freshness_missing = sorted({"date", "obs_status", "price_idr", "retrieved_at"} - set(g.columns))
        fresh_details = {"missing_columns": freshness_missing}
        fresh_status, fresh_severity = "not_evaluated", "WARN"
        if not freshness_missing:
            prices_for_freshness = pd.to_numeric(g["price_idr"], errors="coerce")
            valid_observed = (g["obs_status"].eq("observed") & prices_for_freshness.gt(0)
                              & g["_quality_date"].notna())
            retrieval_rows = g.loc[g["obs_status"].ne("missing") & g["retrieved_at"].notna()]
            retrieval_dates = [_jakarta_calendar_date(value) for value in retrieval_rows["retrieved_at"]]
            last_observed = g.loc[valid_observed, "_quality_date"].max()
            invalid_retrieval_rows = retrieval_rows.index[
                pd.Series([value is None for value in retrieval_dates], index=retrieval_rows.index)
            ].tolist()
            if not valid_observed.any():
                fresh_details["reason"] = "no_valid_original_observation"
            elif not len(retrieval_rows):
                fresh_details["reason"] = "retrieval_date_unavailable"
            elif invalid_retrieval_rows:
                fresh_details["reason"] = "invalid_or_timezone_naive_retrieved_at"
                fresh_details["invalid_retrieved_at_rows"] = [str(index) for index in invalid_retrieval_rows]
            else:
                retrieved_date = max(retrieval_dates)
                age_days = (retrieved_date - last_observed.date()).days
                warn_days = cfg.data_spec["inference"]["max_staleness_days_warn"]
                block_days = cfg.data_spec["inference"]["max_staleness_days_block"]
                fresh_details.update({"last_observed_date": str(last_observed.date()),
                                      "retrieved_date": retrieved_date.isoformat(), "age_days": age_days,
                                      "warn_after_days": warn_days, "block_after_days": block_days})
                if age_days < 0:
                    fresh_details["reason"] = "last_observation_after_retrieved_date"
                else:
                    fresh_status = "block" if age_days > block_days else ("warn" if age_days > warn_days else "pass")
                    fresh_severity = "BLOCK" if fresh_status == "block" else "WARN"
        add(fresh_status, fresh_severity, "Last valid observation freshness", fresh_details)
        checks.append(v17result)
        pihps=ctx.pihps_df if ctx else None
        if pihps is None or pihps.empty:
            add("not_evaluated","WARN","PIHPS comparison unavailable")
        else:
            cols={"date":"date" if "date" in pihps else "tanggal","commodity":"commodity_name_source" if "commodity_name_source" in pihps else "komoditas","region":"region_name_source" if "region_name_source" in pihps else "wilayah","level":"price_level" if "price_level" in pihps else "tingkat_harga","unit":"unit" if "unit" in pihps else "satuan","price":"price_idr" if "price_idr" in pihps else "harga_rp_kg"}
            if any(col not in pihps for col in cols.values()): add("not_evaluated","WARN","PIHPS schema is not comparable")
            else:
                candidates=pihps.copy(); candidates["_d"]=pd.to_datetime(candidates[cols["date"]],errors="coerce").dt.normalize()
                exact=candidates[(candidates["_d"].isin(g["_quality_date"])) & (candidates[cols["commodity"]].astype(str)==str(g.iloc[0].commodity_name_source)) & (candidates[cols["region"]].astype(str)==str(g.iloc[0].region_name_source)) & (candidates[cols["level"]].astype(str)==str(g.iloc[0].price_level)) & (candidates[cols["unit"]].astype(str)==str(g.iloc[0].unit))]
                duplicate_dates=exact.loc[exact["_d"].duplicated(keep=False),"_d"].drop_duplicates()
                exact=exact.loc[~exact["_d"].isin(duplicate_dates)]
                if exact.empty: add("not_evaluated","WARN","No unambiguous comparable PIHPS observations",{"pairs":0,"ambiguous_dates":[str(d.date()) for d in duplicate_dates]})
                else:
                    primary_dupes=g.loc[g["_quality_date"].duplicated(keep=False),"_quality_date"].drop_duplicates()
                    safe_g=g.loc[~g["_quality_date"].isin(primary_dupes)]
                    pairs=safe_g.merge(exact,left_on="_quality_date",right_on="_d",suffixes=("_primary","_comparison"),validate="one_to_one")
                    diffs=[]
                    for _,pair in pairs.iterrows():
                        a=pair.get("price_idr_primary",pair.get("price_idr")); b=pair.get(f"{cols['price']}_comparison",pair.get(cols["price"]))
                        if pd.notna(a) and pd.notna(b): diffs.append({"date":str(pair["_quality_date"].date()),"primary_price":float(a),"comparison_price":float(b),"difference":float(a)-float(b)})
                    add("pass" if len(diffs)==len(g) and len(duplicate_dates)==0 and len(primary_dupes)==0 else "warn","WARN","Descriptive PIHPS comparison",{"pairs":len(diffs),"primary_rows":len(g),"coverage_pct":100*len(diffs)/len(g),"ambiguous_dates":[str(d.date()) for d in duplicate_dates],"ambiguous_primary_dates":[str(d.date()) for d in primary_dupes],"differences":diffs,"interpretation":"Descriptive only; differences are not integrity failures"})
        dates=g["_quality_date"].dropna(); date_range={"start":str(dates.min().date()) if len(dates) else None,"end":str(dates.max().date()) if len(dates) else None,"calendar_days":days_n}
        statuses=g.obs_status if "obs_status" in g else pd.Series(dtype=object)
        valid_prices=pd.to_numeric(g.price_idr,errors="coerce") if "price_idr" in g else pd.Series(dtype=float)
        prices=valid_prices.dropna()
        gaps_series=pd.to_numeric(g.gap_length,errors="coerce") if "gap_length" in g else pd.Series(dtype=float)
        gap_lengths=[]; current=[]
        for _, row in g.sort_values("_quality_date").iterrows():
            gl=pd.to_numeric(pd.Series([row.get("gap_length")]),errors="coerce").iloc[0]
            if pd.notna(gl) and gl>0: current.append(int(gl))
            elif current: gap_lengths.append(max(current)); current=[]
        if current: gap_lengths.append(max(current))
        obs_counts={k:int(g.loc[statuses.eq(k),"_quality_date"].nunique()) for k in ("observed","missing","imputed_ffill","source_missing","invalid_removed")}
        obs_counts["imputed"]=obs_counts["imputed_ffill"]
        source_details={"name":sorted(str(x) for x in g.source_name.dropna().unique()) if "source_name" in g else [],"files":sorted(str(x) for x in g.source_file.dropna().unique()) if "source_file" in g else [],"retrieved_at":sorted(str(x) for x in g.retrieved_at.dropna().unique()) if "retrieved_at" in g else []}
        price_stats={k:(float(v) if pd.notna(v) else None) for k,v in {"min":prices.min() if len(prices) else None,"p1":prices.quantile(.01) if len(prices) else None,"median":prices.median() if len(prices) else None,"p99":prices.quantile(.99) if len(prices) else None,"max":prices.max() if len(prices) else None}.items()}
        gap_dates=g.loc[gaps_series.gt(0),"_quality_date"].dropna().drop_duplicates()
        weekend_share=float((gap_dates.dt.day_of_week>=5).sum()/len(gap_dates)) if len(gap_dates) else 0.0
        gaps_details={"count":len(gap_lengths),"median_len":float(pd.Series(gap_lengths).median()) if gap_lengths else 0.0,"p90_len":float(pd.Series(gap_lengths).quantile(.9)) if gap_lengths else 0.0,"max_len":max(gap_lengths,default=0),"weekend_share":weekend_share,"holiday_share":None}
        dup_rows=g.duplicated(["_quality_date","series_id"],keep=False) if "series_id" in g else pd.Series(False,index=g.index)
        flagged_count=int(g.outlier_flag.fillna(False).astype(bool).sum()) if "outlier_flag" in g else 0
        eligible = {}
        projection_reasons = []
        features = tuple(cfg.ml["features"])
        if len(ds) and not g["_quality_date"].duplicated().any():
            calendar = pd.date_range(ds.min(), ds.max(), freq="D")
            price_by_date = pd.Series(pd.to_numeric(g.set_index("_quality_date")["price_idr"], errors="coerce").groupby(level=0).last().reindex(calendar).to_numpy(), index=calendar)
            eligible_mask = _feature_eligibility(price_by_date, features)
            status_by_date = g.drop_duplicates("_quality_date", keep="last").set_index("_quality_date")["obs_status"].reindex(calendar)
            eligible_label = eligible_mask & status_by_date.ne("imputed_ffill")
            split = cfg.ml["split"]
            train_end = pd.Timestamp(split["train_end"])
            val_end = pd.Timestamp(split["val_end"])
            test_end = pd.Timestamp(split["test_end"])
            train_count = int((eligible_label & (calendar <= train_end)).sum())
            validation_count = int((eligible_label & (calendar > train_end) & (calendar <= val_end)).sum())
            test_count = int((eligible_label & (calendar > val_end) & (calendar <= test_end)).sum())
            minimum_train = int(cfg.data_spec["gate"]["min_train_rows"])
            minimum_test = int(cfg.data_spec["gate"]["min_test_rows"])
            eligible = {"feature_catalog": list(features), "feature_target_rows": int(eligible_mask.sum()),
                        "eligible_label_rows": int(eligible_label.sum()), "train": train_count,
                        "validation": validation_count, "test": test_count,
                        "split": {"train_end": str(split["train_end"]), "val_end": str(split["val_end"]),
                                  "test_end": str(split["test_end"])},
                        "minimum_train": minimum_train, "minimum_test": minimum_test,
                        "train_margin": train_count - minimum_train,
                        "test_margin": test_count - minimum_test,
                        "train_margin_pct": (100 * (train_count - minimum_train) / minimum_train),
                        "test_margin_pct": (100 * (test_count - minimum_test) / minimum_test),
                        "margin_review": "Review margins against project needs; no separate thin-margin threshold is defined.",
                        "projection_evaluated": True}
            if train_count < minimum_train:
                projection_reasons.append(f"eligible train rows {train_count} < {minimum_train}")
            if test_count < minimum_test:
                projection_reasons.append(f"eligible test rows {test_count} < {minimum_test}")
        elif len(ds):
            eligible = {"feature_catalog": list(features), "projection_evaluated": False,
                        "reason": "duplicate dates make feature-row projection ambiguous"}
            projection_reasons.append("feature-row projection unavailable because dates are duplicated")
        else:
            eligible = {"feature_catalog": list(features), "projection_evaluated": False,
                        "reason": "date range unavailable"}
            projection_reasons.append("date range unavailable; eligible row projection not evaluated")
        check_by_id = {check.check_id: check for check in checks}
        required_checks = ("V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08", "V09", "V10", "V11", "V15")
        for check_id in required_checks:
            check = check_by_id[check_id]
            if check.status != "pass" and not (check_id == "V10" and check.status == "warn"):
                projection_reasons.append(f"{check_id} does not establish its gate criterion ({check.status})")
        # V14 WARN identifies candidates for contextual review; an unevaluated screen remains fail-closed.
        if check_by_id["V14"].status == "not_evaluated":
            projection_reasons.append("V14 median-shift evaluation unavailable")
        if check_by_id["V16"].status == "block":
            projection_reasons.append("last valid observation exceeds the OD-05 block threshold")
        gate_status = "FAIL" if projection_reasons else "PASS"
        reports.append(SeriesQualityReport(str(sid),tuple(checks),date_range,gate_status,
            decisions=tuple(projection_reasons),
            observations={**obs_counts,"pct_missing":(sum(obs_counts[k] for k in ("missing","imputed_ffill","source_missing","invalid_removed"))/days_n if days_n else None),"pct_imputed":(obs_counts["imputed_ffill"]/days_n if days_n else None)},
            gaps=gaps_details,source=source_details,duplicates={"identical_removed":None,"conflicting":int(dup_rows.sum())},
            price_stats=price_stats,outliers_flagged=flagged_count,breakpoints=breakpoints,eligible_rows=eligible))
    return QualityReport(tuple(reports))
