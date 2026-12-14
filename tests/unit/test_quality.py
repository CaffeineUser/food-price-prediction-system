import pandas as pd
import pytest

from src.config import load_config
from src.quality import QualityContext, QualityReport, run_checks

pytestmark = pytest.mark.unit


def frame(n=10, sid="s"):
    dates = pd.date_range("2024-01-01", periods=n)
    return pd.DataFrame({"date":dates,"series_id":sid,"commodity_id":"c","commodity_name_source":"C","region_id":"r","region_name_source":"R","price_level":"p","price_idr":[10.]*n,"unit":"kg","obs_status":["observed"]*n,"is_imputed":[False]*n,"gap_length":[0]*n,"source_name":["src"]*n,"source_file":["f.csv"]*n,"retrieved_at":["2024-01-01"]*n,"outlier_flag":[False]*n})


def checks(df):
    return run_checks(df, load_config()).series_reports[0].checks


def context(df, cm=None, rm=None):
    from datetime import date
    return QualityContext(reference_date=date(2025,1,1),commodity_mapping=cm,region_mapping=rm)


def test_v04_casefold_and_mapping_contract():
    df=frame(1); df.loc[0,"source_name"]="src"; df.loc[0,"commodity_id"]="cid"; df.loc[0,"region_id"]="rid"; df.loc[0,"price_level"]="level"; df.loc[0,"commodity_name_source"]="COMMODITY"; df.loc[0,"region_name_source"]="REGION"
    cm=pd.DataFrame([{"source_name":"SRC","commodity_name_source":"commodity","commodity_id":"cid","price_level_canonical":"level","unit":"kg"}])
    rm=pd.DataFrame([{"source_name":"src","region_name_source":"region","region_id":"rid"}])
    report=run_checks(df,load_config(),context(df,cm,rm)); c=report.series_reports[0].checks[3]
    assert (c.status,c.severity)==("pass","BLOCK") and c.details["invalid_rows"]==[]
    assert checks(df)[3].status=="not_evaluated"


@pytest.mark.parametrize("field,value",[("commodity_name_source","unknown"),("region_name_source","unknown"),("source_name","other"),("price_level","wrong"),("unit","piece")])
def test_v04_mapping_mismatches_block(field,value):
    df=frame(1); df.loc[0,"commodity_id"]="cid"; df.loc[0,"region_id"]="rid"; df.loc[0,"price_level"]="level"; df.loc[0,"commodity_name_source"]="C"; df.loc[0,"region_name_source"]="R"
    cm=pd.DataFrame([{"source_name":"src","commodity_name_source":"C","commodity_id":"cid","price_level_canonical":"level","unit":"kg"}]); rm=pd.DataFrame([{"source_name":"src","region_name_source":"R","region_id":"rid"}])
    df.loc[0,field]=value
    c=run_checks(df,load_config(),context(df,cm,rm)).series_reports[0].checks[3]
    assert c.status=="block" and c.severity=="BLOCK" and c.details["invalid_rows"]


@pytest.mark.parametrize("cm,rm",[(pd.DataFrame(),pd.DataFrame([{"source_name":"src","region_name_source":"R","region_id":"rid"}])),(pd.DataFrame([{"source_name":"src","commodity_name_source":"C","commodity_id":"c1","price_level_canonical":"level","unit":"kg"}]),pd.DataFrame())])
def test_v04_empty_mapping_blocks(cm,rm):
    df=frame(1); df["commodity_id"]="c1";df["region_id"]="rid";df["price_level"]="level"
    c=run_checks(df,load_config(),context(df,cm,rm)).series_reports[0].checks[3]
    assert c.status=="block" and c.severity=="BLOCK" and c.details["invalid_rows"]


def test_v04_conflicting_candidates_rejected_without_arbitrary_choice():
    df=frame(1);df["commodity_id"]="c1";df["region_id"]="rid";df["price_level"]="level"
    cm=pd.DataFrame([{"source_name":"src","commodity_name_source":"C","commodity_id":cid,"price_level_canonical":"level","unit":"kg"} for cid in ("c1","c2")])
    rm=pd.DataFrame([{"source_name":"src","region_name_source":"R","region_id":"rid"}])
    c=run_checks(df,load_config(),context(df,cm,rm)).series_reports[0].checks[3]
    assert c.status=="block" and "ambiguous" in c.details["invalid_rows"][0]["reason"]


@pytest.mark.parametrize("status,price,flag,source,expected",[
    ("observed",10.,False,"f.csv","pass"),("imputed_ffill",10.,True,"f.csv","block"),
    ("missing",float("nan"),False,None,"pass"),("source_missing",float("nan"),False,"f.csv","pass"),
    ("invalid_removed",float("nan"),False,"f.csv","pass"),("observed",0.,False,"f.csv","block"),
    ("imputed_ffill",-1.,True,"f.csv","block"),("missing",10.,False,None,"block"),
    ("observed",10.,True,"f.csv","block"),("mystery",float("nan"),False,None,"block")])
def test_v07_status_price_flag_provenance(status,price,flag,source,expected):
    df=frame(1); df.loc[0,"obs_status"]=status; df.loc[0,"price_idr"]=price; df.loc[0,"is_imputed"]=flag; df.loc[0,"source_file"]=source
    if source is None: df.loc[0,"retrieved_at"]=None
    assert checks(df)[6].status==expected


def test_v07_imputed_uses_prior_observed_provenance():
    df=frame(2); df.loc[1,"obs_status"]="imputed_ffill"; df.loc[1,"is_imputed"]=True
    assert checks(df)[6].status=="pass"


def test_v07_imputed_chain_keeps_origin_provenance():
    df=frame(3); df.loc[1:2,"obs_status"]="imputed_ffill"; df.loc[1:2,"is_imputed"]=True
    assert checks(df)[6].status=="pass"


@pytest.mark.parametrize("field",["source_file","retrieved_at"])
def test_v07_imputed_provenance_must_match_source(field):
    df=frame(2); df.loc[1,"obs_status"]="imputed_ffill"; df.loc[1,"is_imputed"]=True; df.loc[1,field]="different"
    assert checks(df)[6].status=="block"


def test_v17_ranges_overlap_none_single_and_identity():
    a=frame(3,"a"); b=frame(3,"b"); b.date=pd.date_range("2024-01-01",periods=3)
    whole=run_checks(pd.concat([a,b]),load_config()); v=[r.checks[16] for r in whole.series_reports]
    assert v[0]==v[1] and v[0].status=="pass" and v[0].details["intersection_days"]==3
    assert v[0].details["coverage"]=={"a":100.0,"b":100.0}
    b.date=pd.date_range("2024-01-02",periods=3); partial=run_checks(pd.concat([a,b]),load_config()).series_reports[0].checks[16]
    assert partial.status=="warn" and partial.details["intersection_days"]==2
    b.date=pd.date_range("2024-02-01",periods=3); none=run_checks(pd.concat([a,b]),load_config()).series_reports[0].checks[16]
    assert none.status=="warn" and none.details["intersection_days"]==0 and none.details["intersection_start"] is None
    one=run_checks(a,load_config()).series_reports[0].checks[16]
    assert one.status=="not_evaluated" and one.severity=="WARN"


def test_v18_exact_pair_descriptive_and_never_block():
    df=frame(2); df.loc[:1,"commodity_name_source"]="C"; df.loc[:1,"region_name_source"]="R"; df.loc[:1,"price_level"]="L"; df.loc[:1,"unit"]="kg"
    pi=pd.DataFrame({"date":pd.date_range("2024-01-01",periods=2),"commodity_name_source":["C","C"],"region_name_source":["R","R"],"price_level":["L","L"],"unit":["kg","kg"],"price_idr":[99,100]})
    from datetime import date
    ctx=QualityContext(reference_date=date(2025,1,1),pihps_df=pi); before=pi.copy(deep=True)
    result=run_checks(df,load_config(),ctx).series_reports[0].checks[17]
    assert result.status=="pass" and result.severity=="WARN" and result.details["pairs"]==2
    assert result.details["differences"][0]["difference"]==-89 and pi.equals(before)
    pi["commodity_name_source"]="Different variant"
    ctx=QualityContext(reference_date=date(2025,1,1),pihps_df=pi)
    result=run_checks(df,load_config(),ctx).series_reports[0].checks[17]
    assert result.status=="not_evaluated" and result.severity=="WARN"


def test_v17_three_series_intersection_coverage_and_order_determinism():
    a=frame(10,"a"); b=frame(10,"b"); c=frame(7,"c")
    b.date=pd.date_range("2024-01-03",periods=10); c.date=pd.date_range("2024-01-02",periods=7)
    inp=pd.concat([a,b,c],ignore_index=True); before=inp.copy(deep=True)
    r1=run_checks(inp,load_config()); r2=run_checks(inp.sample(frac=1,random_state=9),load_config())
    v=[r.checks[16] for r in r1.series_reports]
    assert all(x==v[0] for x in v) and v[0].status=="warn"
    assert v[0].details["intersection_start"]=="2024-01-03" and v[0].details["intersection_end"]=="2024-01-08"
    assert v[0].details["intersection_days"]==6
    assert v[0].details["coverage"]=={"a":60.0,"b":60.0,"c":85.71428571428571}
    assert [x.checks[16] for x in r2.series_reports]==v and inp.equals(before)


def test_review_fixes_fail_closed_v08_and_shared_v17_object():
    bad=frame(2); bad["date"]=bad["date"].astype(str); bad.loc[0,"date"]="not-a-date"
    report=run_checks(bad,load_config())
    assert report.series_reports[0].checks[7].status=="not_evaluated"
    both=pd.concat([frame(2,"a"),frame(2,"b")],ignore_index=True)
    result=run_checks(both,load_config())
    assert result.series_reports[0].checks[16] is result.series_reports[1].checks[16]
    both["date"]=both["date"].astype(str); both.loc[both.series_id.eq("b"),"date"]="invalid"
    assert run_checks(both,load_config()).series_reports[0].checks[16].status=="not_evaluated"


@pytest.mark.parametrize("n,status",[(9,"pass"),(10,"pass"),(11,"block")])
def test_v15_imputation_threshold(n,status):
    df=frame(100); df.loc[:n-1,"obs_status"]="imputed_ffill";df.loc[:n-1,"is_imputed"]=True
    c=checks(df)[14]
    assert c.status==status and c.details["fraction"]==n/100 and c.details["threshold"]==.1


@pytest.mark.parametrize("age,status,severity",[(7,"pass","WARN"),(8,"warn","WARN"),(30,"warn","WARN"),(31,"block","BLOCK")])
def test_v16_staleness_threshold_boundaries(age,status,severity):
    from datetime import date
    retrieved = pd.Timestamp("2024-02-01")
    df = frame(1)
    df["date"] = [retrieved - pd.Timedelta(days=age)]
    df["retrieved_at"] = [retrieved.date().isoformat()]

    result = run_checks(df, load_config(), QualityContext(reference_date=date(2024, 2, 1))).series_reports[0]
    check = result.checks[15]

    assert (check.status, check.severity) == (status, severity)
    assert check.details["age_days"] == age
    assert check.details["warn_after_days"] == 7 and check.details["block_after_days"] == 30
    assert ("OD-05 block threshold" in " ".join(result.decisions)) == (status == "block")


def test_v16_uses_wib_calendar_date_and_last_original_observation():
    from datetime import date
    df = frame(2)
    df["date"] = pd.to_datetime(["2024-01-01", "2024-01-02"])
    df["obs_status"] = ["observed", "imputed_ffill"]
    df["is_imputed"] = [False, True]
    df["retrieved_at"] = ["2024-01-01T18:00:00+00:00"] * 2

    check = run_checks(df, load_config(), QualityContext(reference_date=date(2024, 1, 2))).series_reports[0].checks[15]

    assert check.status == "pass" and check.details["last_observed_date"] == "2024-01-01"
    assert check.details["retrieved_date"] == "2024-01-02" and check.details["age_days"] == 1


@pytest.mark.parametrize("status,retrieved_at",[("imputed_ffill", "2024-02-01"), ("observed", "2024-02-01T08:00:00")])
def test_v16_does_not_pass_without_original_observation_or_valid_retrieval_timezone(status,retrieved_at):
    df = frame(1)
    df["obs_status"] = [status]
    df["is_imputed"] = [status == "imputed_ffill"]
    df["retrieved_at"] = [retrieved_at]

    check = run_checks(df, load_config(), QualityContext()).series_reports[0].checks[15]

    assert check.status == "not_evaluated" and check.severity == "WARN"
    assert "reason" in check.details


def v14_frame(before_price=100.0, after_price=115.0, observed_per_window=90):
    df = frame(180)
    df["price_idr"] = [before_price] * 90 + [after_price] * 90
    for start in (0, 90):
        for position in range(start + observed_per_window, start + 90):
            df.loc[position, "obs_status"] = "imputed_ffill"
            df.loc[position, "is_imputed"] = True
    return df


@pytest.mark.parametrize("after_price,status",[(114.99,"pass"),(115.0,"warn")])
def test_v14_90_day_median_change_threshold_boundary(after_price,status):
    df = v14_frame(after_price=after_price)
    result = run_checks(df, load_config()).series_reports[0]
    check = result.checks[13]

    assert (check.status, check.severity) == (status, "WARN")
    assert check.details["window_days_each_side"] == 90
    assert check.details["minimum_valid_observations_per_window"] == 77
    assert check.details["change_threshold_pct"] == 15
    assert check.details["evaluated_windows"] == 1
    assert check.details["candidate_window_count"] == (1 if status == "warn" else 0)
    assert result.breakpoints == ([{"classification": "candidate", "start_date": "2024-03-31", "end_date": "2024-03-31",
                                    "candidate_days": 1, "max_abs_shift_pct": 15.0}]
                                  if status == "warn" else [])


@pytest.mark.parametrize("observed_per_window",[76,77])
def test_v14_minimum_counts_original_observations_not_imputed_rows(observed_per_window):
    df = v14_frame(observed_per_window=observed_per_window)
    check = run_checks(df, load_config()).series_reports[0].checks[13]

    if observed_per_window == 76:
        assert check.status == "not_evaluated"
        assert check.details["minimum_valid_observations_per_window"] == 77
        assert check.details["insufficient_windows"] == 1
    else:
        assert check.status == "warn"
        assert check.details["evaluated_windows"] == 1


def test_v14_warning_is_deterministic_and_read_only():
    df = v14_frame()
    before = df.copy(deep=True)
    first = run_checks(df, load_config()).series_reports[0].checks[13]
    second = run_checks(df, load_config()).series_reports[0].checks[13]

    assert first == second and first.status == "warn"
    assert first.details["candidate_periods"] == [{"classification": "candidate", "start_date": "2024-03-31", "end_date": "2024-03-31",
                                                   "candidate_days": 1, "max_abs_shift_pct": 15.0}]
    assert df.equals(before)


def test_v14_not_evaluated_for_short_date_range():
    check = run_checks(frame(179), load_config()).series_reports[0].checks[13]
    assert check.status == "not_evaluated"
    assert check.details["calendar_days"] == 179
    assert check.details["window_days"] == 90


def test_v02_type_and_nullability_errors_reported():
    df=frame(2);df["is_imputed"]="false";df.loc[1,"region_id"]=None
    c=checks(df)[1]
    assert c.status=="block" and "is_imputed" in c.details["invalid_types"] and "region_id" in c.details["invalid_types"]


def test_v18_partial_comparison_layer1_adapter():
    from datetime import date
    primary=frame(3); primary["commodity_name_source"]="Exact";primary["region_name_source"]="R";primary["price_level"]="L"
    pihps=pd.DataFrame({"date":pd.date_range("2024-01-01",periods=2),"commodity_name_source":["Exact","Other"],"region_name_source":["R","R"],"price_level":["L","L"],"unit":["kg","kg"],"price_idr":[15.,999.]})
    before=primary.copy(deep=True); pi_before=pihps.copy(deep=True)
    r=run_checks(primary,load_config(),QualityContext(reference_date=date(2025,1,1),pihps_df=pihps)).series_reports[0].checks[17]
    assert r.status=="warn" and r.severity=="WARN" and r.details["pairs"]==1 and r.details["coverage_pct"]==pytest.approx(100/3)
    assert r.details["differences"][0]["comparison_price"]==15 and r.details["differences"][0]["difference"]==-5
    assert primary.equals(before) and pihps.equals(pi_before)


def test_review_v10_invalid_gap_does_not_crash_or_pass():
    df=frame(2); df.loc[0,"gap_length"]=float("nan")
    c=checks(df)[9]
    assert c.status=="not_evaluated" and c.severity=="BLOCK" and c.details["invalid_rows"]


def test_review_v07_nullable_or_string_flag_is_rejected():
    df=frame(1);df["is_imputed"]=pd.Series([pd.NA],dtype="boolean")
    assert checks(df)[6].status=="block"
    df=frame(1);df["is_imputed"]="False"
    assert checks(df)[6].status=="block"


def test_review_v18_duplicate_comparator_date_is_ambiguous_warn():
    from datetime import date
    df=frame(1);df["commodity_name_source"]="C";df["region_name_source"]="R";df["price_level"]="L"
    pi=pd.DataFrame({"date":[pd.Timestamp("2024-01-01")]*2,"commodity_name_source":["C","C"],"region_name_source":["R","R"],"price_level":["L","L"],"unit":["kg","kg"],"price_idr":[10,11]})
    c=run_checks(df,load_config(),QualityContext(reference_date=date(2025,1,1),pihps_df=pi)).series_reports[0].checks[17]
    assert c.severity=="WARN" and c.status=="not_evaluated" and c.details["ambiguous_dates"]==["2024-01-01"]


def test_v08_detects_calendar_holes():
    df=frame(4).drop(index=2)
    c=checks(df)[7]
    assert (c.status,c.severity)==("block","BLOCK") and c.details["missing_dates"]==["2024-01-03"]


@pytest.mark.parametrize("dates",[
    pd.date_range("2024-01-01",periods=6,freq="MS"),
    pd.date_range("2024-01-01",periods=4,freq="QS"),
])
def test_v08_rejects_monthly_and_quarterly_input_frequency(dates):
    df=frame(len(dates)); df["date"]=dates
    report=run_checks(df,load_config()).series_reports[0]
    c=report.checks[7]
    assert c.check_id=="V08" and c.status=="block" and c.severity=="BLOCK"
    assert c.details["calendar_days"]==(dates[-1]-dates[0]).days+1
    assert c.details["missing_dates"] and c.details["invalid_date_rows"]==[]


def test_v08_complete_and_independent_series_ranges():
    a=frame(3,"a"); b=frame(2,"b").iloc[[0,1]].copy(); b["date"]=pd.to_datetime(["2024-01-02","2024-01-03"])
    report=run_checks(pd.concat([a,b]),load_config())
    byid={r.series_id:r.checks[7] for r in report.series_reports}
    assert byid["a"].status=="pass" and byid["a"].details["missing_dates"]==[]
    assert byid["b"].status=="pass" and byid["b"].details["calendar_days"]==2
    holes=frame(5,"a").drop(index=[1,3]); c=checks(holes)[7]
    assert c.details["missing_dates"]==["2024-01-02","2024-01-04"]


@pytest.mark.parametrize("status",["missing","imputed_ffill","source_missing","invalid_removed"])
def test_v09_counts_each_unavailable_date_and_category(status):
    df=frame(20); df.loc[0,"obs_status"]=status
    c=checks(df)[8]
    assert c.details["category_days"][status]==1 and c.details["unavailable_days"]==1
    assert c.details["fraction"]==.05 and c.status=="pass"


@pytest.mark.parametrize("num,status",[(149,"pass"),(150,"pass"),(151,"block")])
def test_v09_exact_boundaries_1000_days(num,status):
    df=frame(1000)
    labels=["missing","imputed_ffill","source_missing","invalid_removed"]
    for i in range(num): df.loc[i,"obs_status"]=labels[i%4]
    c=checks(df)[8]
    assert c.details["calendar_days"]==1000 and c.details["unavailable_days"]==num
    assert c.details["fraction"]==num/1000 and c.status==status and c.severity=="BLOCK"


@pytest.mark.parametrize("gap,status",[(7,"pass"),(8,"warn"),(14,"warn"),(15,"block")])
def test_v10_uses_original_gap_length(gap,status):
    df=frame(2); df["gap_length"]=[gap,gap]
    assert checks(df)[9].status==status


@pytest.mark.parametrize("n,status",[(364,"block"),(365,"pass"),(366,"pass")])
def test_v11_inclusive_calendar_range(n,status):
    assert checks(frame(n))[10].status==status


def test_v12_uses_preprocessing_flags_without_mutating_prices():
    df=frame(3); df.loc[1,"outlier_flag"]=True; before=df.copy(deep=True)
    c=checks(df)[11]
    assert c.status=="warn" and c.details["count"]==1 and df.equals(before)


def test_v12_clear_and_missing_flag():
    df=frame(2); assert checks(df)[11].status=="pass"
    c=checks(df.drop(columns="outlier_flag"))[11]
    assert c.status=="not_evaluated" and c.severity=="WARN"


@pytest.mark.parametrize("n,status",[(29,"pass"),(30,"warn"),(31,"warn")])
def test_v13_constant_observed_streak(n,status):
    c=checks(frame(n))[12]
    assert c.status==status and c.details["longest_days"]==n
    assert c.details["start_date"]=="2024-01-01" and c.details["end_date"]==str((pd.Timestamp("2024-01-01")+pd.Timedelta(days=n-1)).date())


@pytest.mark.parametrize("breaker",["imputed_ffill","missing","source_missing","invalid_removed"])
def test_v13_each_nonobserved_status_breaks_streak(breaker):
    df=frame(31); df.loc[15,"obs_status"]=breaker
    if breaker in ("missing","source_missing","invalid_removed"): df.loc[15,"price_idr"]=float("nan")
    if breaker=="imputed_ffill": df.loc[15,"is_imputed"]=True
    c=checks(df)[12]
    assert c.status=="pass" and c.details["longest_days"]==15


def test_v13_different_price_and_calendar_gap_break_streak():
    df=frame(31); df.loc[15,"price_idr"]=11
    assert checks(df)[12].details["longest_days"]==15
    df=frame(31).drop(index=15)
    assert checks(df)[12].details["longest_days"]==15


def test_aggregate_runtime_and_all_check_ids():
    df=pd.concat([frame(2,"a"),frame(3,"b")],ignore_index=True)
    report=run_checks(df,load_config())
    assert isinstance(report,QualityReport) and len(report.series_reports)==2
    assert all([x.check_id for x in s.checks]==[f"V{i:02}" for i in range(1,19)] for s in report.series_reports)
    assert report.series_reports[0].checks[16]==report.series_reports[1].checks[16]


def test_report_section_83_statistics_populated():
    df=frame(3);df.loc[1,"obs_status"]="source_missing";df.loc[1,"price_idr"]=float("nan")
    report=run_checks(df,load_config()).series_reports[0]
    assert report.source["files"]==["f.csv"] and report.observations["observed"]==2
    assert report.price_stats["median"]==10 and report.outliers_flagged==0
    assert report.duplicates=={"identical_removed":None,"conflicting":0}
    assert set(report.gaps)=={"count","median_len","p90_len","max_len","weekend_share","holiday_share"}
    assert report.date_range=={"start":"2024-01-01","end":"2024-01-03","calendar_days":3}
    assert report.observations["imputed"]==0


def test_v18_duplicate_primary_dates_do_not_inflate_comparison_coverage():
    from datetime import date
    df=frame(2);df["commodity_name_source"]="C";df["region_name_source"]="R";df["price_level"]="L"
    df=pd.concat([df,df.iloc[[0]]],ignore_index=True)
    pi=pd.DataFrame({"date":pd.date_range("2024-01-01",periods=2),"commodity_name_source":["C","C"],"region_name_source":["R","R"],"price_level":["L","L"],"unit":["kg","kg"],"price_idr":[10,10]})
    c=run_checks(df,load_config(),QualityContext(reference_date=date(2025,1,1),pihps_df=pi)).series_reports[0].checks[17]
    assert c.status=="warn" and c.details["pairs"]==1 and c.details["coverage_pct"]==pytest.approx(100/3)


def test_v13_invalid_price_does_not_raise():
    df=frame(2);df["price_idr"]=["bad","bad"]
    report=run_checks(df,load_config()).series_reports[0]
    assert report.checks[12].status=="pass" and report.checks[1].status=="block"


def test_review_v07_missing_required_columns_fails_closed():
    df=frame(1).drop(columns=["is_imputed","source_file","retrieved_at"])
    c=checks(df)[6]
    assert c.status=="not_evaluated" and c.severity=="BLOCK"
    assert c.details["missing_columns"]==["is_imputed","retrieved_at","source_file"]


def test_review_v02_rejects_timestamp_date_and_v12_malformed_flag():
    df=frame(1);df["date"]=[pd.Timestamp("2024-01-01 12:00")]
    report=run_checks(df,load_config()).series_reports[0]
    assert "date" in report.checks[1].details["invalid_types"]
    df=frame(1);df["outlier_flag"]="False"
    c=run_checks(df,load_config()).series_reports[0].checks[11]
    assert c.status=="not_evaluated" and c.severity=="WARN"


@pytest.mark.parametrize("retrieved",["2024-01-01T08:00:00+07:00",pd.Timestamp("2024-01-01T08:00:00+07:00")])
def test_v02_accepts_datetime_retrieved_at(retrieved):
    df=frame(1);df["retrieved_at"]=retrieved
    c=run_checks(df,load_config()).series_reports[0].checks[1]
    assert c.status=="pass" and "retrieved_at" not in c.details["invalid_types"]


def test_v09_reports_when_category_counts_overlap_but_unique_day_total_does_not():
    df=frame(2);df.loc[0,"obs_status"]="missing";duplicate=df.iloc[[0]].copy()
    duplicate["obs_status"]="imputed_ffill"
    df=pd.concat([df,duplicate],ignore_index=True)
    c=run_checks(df,load_config()).series_reports[0].checks[8]
    assert c.details["category_counts_may_overlap"] is True and c.details["unavailable_days"]==1
