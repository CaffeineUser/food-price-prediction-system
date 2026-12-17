import pandas as pd
import pytest

from src.preprocessing import (classify_gap_patterns, diagnose_gaps, impute_approved_gaps,
                               reindex_daily_by_series, add_gap_length_and_segments)

pytestmark = pytest.mark.unit


def sample():
    return pd.DataFrame([
        {"date":"2025-01-01", "series_id":"a", "price_idr":10.0, "obs_status":"observed", "is_imputed":False, "source_file":"a.csv", "retrieved_at":"r", "region_id":"x", "source_name":"s"},
        {"date":"2025-01-03", "series_id":"a", "price_idr":float("nan"), "obs_status":"source_missing", "is_imputed":False, "source_file":"a.csv", "retrieved_at":"r", "region_id":"x", "source_name":"s"},
        {"date":"2025-01-04", "series_id":"a", "price_idr":float("nan"), "obs_status":"invalid_removed", "is_imputed":False, "source_file":"a.csv", "retrieved_at":"r", "region_id":"x", "source_name":"s"},
        {"date":"2025-01-06", "series_id":"a", "price_idr":12.0, "obs_status":"observed", "is_imputed":False, "source_file":"a.csv", "retrieved_at":"r", "region_id":"x", "source_name":"s"},
        {"date":"2025-02-02", "series_id":"b", "price_idr":20.0, "obs_status":"observed", "is_imputed":False, "source_file":"b.csv", "retrieved_at":"r", "region_id":"x", "source_name":"s"},
        {"date":"2025-02-04", "series_id":"b", "price_idr":22.0, "obs_status":"observed", "is_imputed":False, "source_file":"b.csv", "retrieved_at":"r", "region_id":"x", "source_name":"s"},
    ])


def test_reindex_adds_only_in_range_dates_and_preserves_source_rows():
    df=sample(); before=df.copy(deep=True)
    out=reindex_daily_by_series(df)
    assert len(out[out.series_id.eq("a")]) == 6 and len(out[out.series_id.eq("b")]) == 3
    syn=out[(out.series_id=="a") & (out.date==pd.Timestamp("2025-01-02"))].iloc[0]
    assert syn.obs_status=="missing" and pd.isna(syn.price_idr) and not syn.is_imputed
    assert pd.isna(syn.source_file) and pd.isna(syn.retrieved_at)
    assert out.loc[(out.series_id=="a") & (out.date==pd.Timestamp("2025-01-03")),"obs_status"].item()=="source_missing"
    assert out.loc[(out.series_id=="a") & (out.date==pd.Timestamp("2025-01-04")),"obs_status"].item()=="invalid_removed"
    pd.testing.assert_frame_equal(df,before)
    assert out.duplicated(["date","series_id"]).sum()==0
    expected_dtypes={"date":pd.Series([],dtype="datetime64[ns]").dtype,"series_id":df.series_id.dtype,
        "price_idr":pd.Series([],dtype="float64").dtype,"obs_status":df.obs_status.dtype,
        "is_imputed":pd.Series([],dtype="bool").dtype,"source_file":df.source_file.dtype,
        "retrieved_at":df.retrieved_at.dtype,"region_id":df.region_id.dtype,"source_name":df.source_name.dtype}
    assert out.dtypes.to_dict()==expected_dtypes


def test_reindex_uses_requested_frequency():
    df=pd.DataFrame([{"date":"2025-01-01","series_id":"s","price_idr":1.0,"obs_status":"observed"},{"date":"2025-01-03","series_id":"s","price_idr":2.0,"obs_status":"observed"}])
    assert reindex_daily_by_series(df,"2D").date.tolist()==list(pd.to_datetime(["2025-01-01","2025-01-03"]))


def test_diagnosis_counts_only_calendar_missing_and_assigns_gap_lengths():
    out, summary=diagnose_gaps(reindex_daily_by_series(sample()))
    a=next(x for x in summary if x["series_id"]=="a")
    assert (a["calendar_days"],a["missing_numerator"],a["missing_denominator"])==(6,2,6)
    assert a["pct_missing"]==pytest.approx(2/6)
    assert a["source_missing"]==1 and a["invalid_removed"]==1
    assert a["gap_count"]==2 and a["gap_median"]==1 and a["gap_max"]==1
    assert a["holiday_diagnosis"]=="unavailable"
    assert out.loc[out.obs_status.ne("missing"),"gap_length"].eq(0).all()
    assert out.loc[out.series_id.eq("a") & out.obs_status.eq("missing"),"gap_length"].tolist()==[1,1]


def test_diagnosis_weekend_temporal_cross_series_and_deterministic():
    df=pd.DataFrame([{"date":d,"series_id":s,"obs_status":st,"price_idr":float("nan") if st=="missing" else 10.0,"region_id":"r","source_name":"src"}
      for s, missing in [("c1",["2025-01-04","2025-01-05"]),("c2",["2025-01-05"])]
      for d in pd.date_range("2025-01-03","2025-01-06")
      for st in (["missing"] if d.strftime("%Y-%m-%d") in missing else ["observed"])])
    full=reindex_daily_by_series(df)
    diagnosed, summaries=diagnose_gaps(full)
    again, summaries2=diagnose_gaps(full)
    assert summaries==summaries2
    c1=next(x for x in summaries if x["series_id"]=="c1")
    assert c1["weekend_missing"]==2 and c1["missing_by_month"]=={"2025-01":2}
    assert c1["overlapping_missing_dates"]["c2"]==[pd.Timestamp("2025-01-05")]
    pd.testing.assert_frame_equal(diagnosed,again)


def test_gap_statistics_for_runs_of_one_two_and_four_days():
    days=pd.date_range("2025-01-01",periods=12)
    states=["observed","missing","observed","missing","missing","observed","missing","missing","missing","missing","source_missing","invalid_removed"]
    df=pd.DataFrame({"date":days,"series_id":"s","obs_status":states,"price_idr":1.0})
    out,summaries=diagnose_gaps(df); s=summaries[0]
    assert (s["gap_count"],s["gap_median"],s["gap_p90"],s["gap_max"])==(3,2.0,3.6,4)
    assert out.gap_length.tolist()==[0,1,0,2,2,0,4,4,4,4,0,0]


def _calendar_rows(missing_dates):
    days=pd.date_range(min(missing_dates)-pd.Timedelta(days=1),max(missing_dates)+pd.Timedelta(days=1))
    return pd.DataFrame([{"date":d,"series_id":"s","price_idr":None if d in missing_dates else (100.0 if d<min(missing_dates) else 900.0),
      "obs_status":"missing" if d in missing_dates else "observed","is_imputed":False,"source_name":"src",
      "source_file":"old.csv" if d<min(missing_dates) else "future.csv","retrieved_at":"old" if d<min(missing_dates) else "future",
      "gap_length":len(missing_dates) if d in missing_dates else 0} for d in days])


def test_weekday_a_and_repeated_weekday_unclassified():
    one=pd.Timestamp("2025-01-07")
    gaps=classify_gap_patterns(_calendar_rows([one]))
    assert gaps[0]["dates"]==[one] and gaps[0]["pattern"]=="A"
    two=[one,pd.Timestamp("2025-01-14")]
    classified=classify_gap_patterns(_calendar_rows(two))
    assert [g["pattern"] for g in classified]==["A","unclassified"]
    # A kausal: gap pertama tetap A; hanya gap pertama yang boleh diisi.
    df=_calendar_rows(two); out=impute_approved_gaps(df,classified)
    assert out.loc[out.date.eq(one),"obs_status"].item()=="imputed_ffill"
    assert out.loc[out.date.eq(two[1]),"obs_status"].item()=="missing"


def test_weekday_signature_counts_are_isolated_by_series_and_iso_week():
    tuesday=pd.Timestamp("2025-01-07")
    week=tuesday.isocalendar()
    first=_calendar_rows([tuesday]); first["series_id"]="series-a"
    second=_calendar_rows([tuesday]); second["series_id"]="series-b"
    gaps=classify_gap_patterns(pd.concat([first,second],ignore_index=True))
    assert [(g["series_id"],g["dates"],tuple(d.day_of_week for d in g["dates"]),
             (g["dates"][0].isocalendar().year,g["dates"][0].isocalendar().week),g["pattern"])
            for g in gaps]==[("series-a",[tuesday],(1,),(week.year,week.week),"A"),
                             ("series-b",[tuesday],(1,),(week.year,week.week),"A")]


def test_weekend_recurrence_is_causal_and_classified_third_week():
    dates=[pd.Timestamp(f"2025-01-{d:02d}") for d in (4,11,18)]
    gaps=classify_gap_patterns(_calendar_rows(dates))
    assert [g["dates"] for g in gaps]==[[d] for d in dates]
    assert [g["pattern"] for g in gaps]==["unclassified","unclassified","B"]


def test_holiday_and_explicit_source_schedule_evidence_paths():
    holiday=pd.Timestamp("2025-01-07")
    assert classify_gap_patterns(_calendar_rows([holiday]),approved_holidays=[holiday])[0]["pattern"]=="B"
    saturday=pd.Timestamp("2025-01-04")
    assert classify_gap_patterns(_calendar_rows([saturday]),source_weekend_schedules={"src":True})[0]["pattern"]=="B"
    assert classify_gap_patterns(_calendar_rows([saturday]))[0]["pattern"]=="unclassified"


def test_imputation_is_causal_per_gap_and_preserves_status_provenance_and_gap_length():
    missing=[pd.Timestamp("2025-01-07"),pd.Timestamp("2025-01-08")]
    df=_calendar_rows(missing); before=df.copy(deep=True)
    gap={"series_id":"s","dates":missing,"pattern":"A"}
    out=impute_approved_gaps(df,[gap])
    filled=out[out.date.isin(missing)]
    assert filled.price_idr.tolist()==[100.0,100.0]
    assert filled.obs_status.tolist()==["imputed_ffill"]*2 and filled.is_imputed.tolist()==[True,True]
    assert filled.source_file.tolist()==["old.csv"]*2 and filled.retrieved_at.tolist()==["old"]*2
    assert filled.gap_length.tolist()==[2,2]
    pd.testing.assert_frame_equal(df,before)
    pd.testing.assert_frame_equal(out,impute_approved_gaps(df,[gap]))


@pytest.mark.parametrize("length",[4])
def test_unclassified_long_boundary_and_blocked_gaps_remain_untouched(length):
    dates=list(pd.date_range("2025-01-07",periods=length))
    df=_calendar_rows(dates)
    original=df.copy(deep=True)
    out=impute_approved_gaps(df,[{"series_id":"s","dates":dates,"pattern":"A"}])
    pd.testing.assert_frame_equal(out,original)


@pytest.mark.parametrize("blocked_status",["source_missing","invalid_removed"])
def test_imputation_rejects_entire_candidate_containing_blocked_status(blocked_status):
    dates=list(pd.date_range("2025-01-07",periods=3))
    df=_calendar_rows([dates[0],dates[2]])
    df.loc[df.date.eq(dates[1]),"obs_status"]=blocked_status
    before=df.copy(deep=True)
    out=impute_approved_gaps(df,[{"series_id":"s","dates":dates,"pattern":"A"}])
    pd.testing.assert_frame_equal(out,before)
    assert out.attrs["imputation_rejections"][0]["reason"]=="candidate_contains_nonmissing_status"


@pytest.mark.parametrize("blocked_status",["source_missing","invalid_removed"])
def test_imputation_cannot_fill_missing_runs_on_either_side_of_blocked_status(blocked_status):
    missing=[pd.Timestamp("2025-01-07"),pd.Timestamp("2025-01-09")]
    days=pd.date_range("2025-01-06","2025-01-10")
    df=pd.DataFrame({"date":days,"series_id":"s","price_idr":[100.0,None,None,None,900.0],
      "obs_status":["observed","missing",blocked_status,"missing","observed"],"is_imputed":False,
      "source_file":["old.csv",None,"raw.csv",None,"new.csv"],"retrieved_at":["old",None,"raw",None,"new"],"gap_length":[0,1,0,1,0]})
    gaps=[{"series_id":"s","dates":[d],"pattern":"A"} for d in missing]
    out=impute_approved_gaps(df,gaps)
    assert out.loc[out.date.isin(missing),"obs_status"].tolist()==["missing","missing"]
    assert out.loc[out.date.isin(missing),"price_idr"].isna().all()
    assert out.loc[out.date.isin(missing),"source_file"].isna().all()
    assert out.loc[out.date.isin(missing),"retrieved_at"].isna().all()


def test_candidate_date_count_mismatch_and_nonpositive_source_fail_closed():
    df=_calendar_rows([pd.Timestamp("2025-01-07")])
    df=df.loc[~df.date.eq(pd.Timestamp("2025-01-08"))].reset_index(drop=True)
    out=impute_approved_gaps(df,[{"series_id":"s","dates":[pd.Timestamp("2025-01-07"),pd.Timestamp("2025-01-08")],"pattern":"A"}])
    assert out.loc[out.obs_status.eq("missing"),"price_idr"].isna().all()
    assert out.attrs["imputation_rejections"][0]["reason"]=="candidate_date_row_count_mismatch"
    df.loc[df.date.eq(pd.Timestamp("2025-01-06")),"price_idr"]=0
    out=impute_approved_gaps(df,[{"series_id":"s","dates":[pd.Timestamp("2025-01-07")],"pattern":"A"}])
    assert out.loc[out.date.eq(pd.Timestamp("2025-01-07")),"obs_status"].item()=="missing"


def test_initial_and_terminal_gaps_are_not_imputed():
    df=_calendar_rows([pd.Timestamp("2025-01-07")])
    # Remove valid leading/trailing bounds in turn.
    for edge_date in (df.date.min(),df.date.max()):
        edge=df.copy(); edge.loc[edge.date.eq(edge_date),"obs_status"]="missing"; edge.loc[edge.date.eq(edge_date),"price_idr"]=None
        gapdate=edge.loc[edge.obs_status.eq("missing"),"date"].iloc[0]
        out=impute_approved_gaps(edge,[{"series_id":"s","dates":[gapdate],"pattern":"A"}])
        assert out.loc[out.date.eq(gapdate),"obs_status"].item()=="missing"


@pytest.mark.parametrize("gap_len,expected_segments",[(7,1),(8,2),(10,2)])
def test_segment_split_thresholds_and_layer1_integrity(gap_len,expected_segments):
    total=140; dates=pd.date_range("2025-01-01",periods=total)
    gap_start=60
    statuses=["missing" if gap_start<=i<gap_start+gap_len else "observed" for i in range(total)]
    gl=[gap_len if s=="missing" else 0 for s in statuses]
    df=pd.DataFrame({"date":dates,"series_id":"s","obs_status":statuses,"gap_length":gl,"price_idr":1.0})
    before=df.copy(deep=True)
    out,meta=add_gap_length_and_segments(df,{"max_gap_days_before_segment":7,"min_segment_days":60})
    assert len(meta)==expected_segments and len(out)==len(df)
    assert out.duplicated(["date","series_id"]).sum()==0
    pd.testing.assert_frame_equal(out,before)
    if gap_len==7:
        assert meta[0]["start_date"]==dates[0] and meta[0]["end_date"]==dates[-1] and meta[0]["calendar_days"]==140
    else:
        assert (meta[0]["start_date"],meta[0]["end_date"],meta[0]["calendar_days"])==(dates[0],dates[gap_start-1],60)
        assert (meta[1]["start_date"],meta[1]["end_date"],meta[1]["calendar_days"])==(dates[gap_start+gap_len],dates[-1],total-gap_start-gap_len)


@pytest.mark.parametrize("length,eligible",[(59,False),(60,True),(61,True)])
def test_segment_eligibility_calendar_inclusive(length,eligible):
    dates=pd.date_range("2025-01-01",periods=length)
    df=pd.DataFrame({"date":dates,"series_id":"s","obs_status":"observed","gap_length":0})
    _,meta=add_gap_length_and_segments(df,{"max_gap_days_before_segment":7,"min_segment_days":60})
    assert len(meta)==1 and meta[0]["series_id"]=="s"
    assert meta[0]["start_date"]==dates[0] and meta[0]["end_date"]==dates[-1]
    assert meta[0]["calendar_days"]==length and meta[0]["is_eligible"] is eligible


def test_segmentation_is_per_series_and_ignores_source_invalid_rows():
    dates=pd.date_range("2025-01-01",periods=80)
    df=pd.DataFrame([{"date":d,"series_id":sid,"obs_status":status,"gap_length":8 if status=="missing" else 0}
      for sid,statuses in [("a",["observed"]*80),("b",["observed"]*30+["missing"]*8+["observed"]*42)]
      for d,status in zip(dates,statuses)])
    # Source-missing and invalid rows are not missing calendar gaps.
    df.loc[(df.series_id=="a") & (df.date==dates[20]),"obs_status"]="source_missing"
    df.loc[(df.series_id=="a") & (df.date==dates[40]),"obs_status"]="invalid_removed"
    _,meta=add_gap_length_and_segments(df,{"max_gap_days_before_segment":7,"min_segment_days":60})
    assert [(m["series_id"],m["start_date"],m["end_date"],m["calendar_days"]) for m in meta]==[
      ("a",dates[0],dates[-1],80),("b",dates[0],dates[29],30),("b",dates[38],dates[-1],42)]
