"""Build the human-readable evaluation report from locked, persisted T6.1 outputs."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any

import pandas as pd

from src.config import Config
from src.errors import GateFailedError, LockViolationError


_HORIZONS = [*(str(h) for h in range(1, 8)), "macro", "pooled"]
_METRICS = ("MAE", "RMSE", "MAPE", "ME")
_SENSITIVITIES = {"exclude_imputed", "include_imputed"}
_EXPECTED_SERIES = {
    "beras_medium__sumut__konsumen_eceran",
    "cabai_merah_keriting__sumut__konsumen_eceran",
    "telur_ayam_ras__sumut__konsumen_eceran",
}


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GateFailedError(f"Laporan evaluasi ditolak: {label} tidak tersedia atau rusak.", code="E-GATE",
                              log_detail=f"{path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise GateFailedError(f"Laporan evaluasi ditolak: skema {label} bukan objek JSON.", code="E-GATE",
                              log_detail=path.name)
    return payload


def _metric_key(value: Any) -> str:
    text = str(value).strip()
    if text.casefold() in {"macro", "pooled"}:
        return text.casefold()
    number = pd.to_numeric(text, errors="coerce")
    return str(int(number)) if pd.notna(number) and float(number).is_integer() else "invalid"


def _validate_metric_outputs(metrics: pd.DataFrame, summary: dict[str, Any], config: Config,
                              locked: dict[str, dict[str, Any]]) -> pd.DataFrame:
    required = {"series_id", "model", "algorithm", "unit", "sensitivity", "h", "n", "n_mape",
                *_METRICS, "skill_macro", "category_vs_naive"}
    if not required.issubset(metrics.columns):
        raise GateFailedError("Laporan evaluasi ditolak: kolom metrik T6.1 tidak lengkap.", code="E-GATE",
                              log_detail=f"missing={sorted(required - set(metrics.columns))}")
    series_ids = sorted(locked)
    if (summary.get("status") != "completed" or summary.get("config_hash") != config.hash()
            or summary.get("locked_series") != series_ids
            or summary.get("metrics_file") != "final_evaluation_metrics.csv"
            or set(summary.get("classification", {})) != set(series_ids)):
        raise LockViolationError("Laporan evaluasi ditolak: keluaran T6.1 tidak cocok dengan lock aktif.",
                                 log_detail="final evaluation summary/lock/config mismatch")
    if set(metrics["sensitivity"].astype(str)) != _SENSITIVITIES:
        raise GateFailedError("Laporan evaluasi ditolak: tabel sensitivitas T6.1 tidak lengkap.", code="E-GATE")

    normalized = metrics.copy()
    normalized["_h"] = normalized["h"].map(_metric_key)
    if set(normalized["_h"].astype(str)) != set(_HORIZONS):
        raise GateFailedError("Laporan evaluasi ditolak: horizon/agregat metrik tidak lengkap.", code="E-GATE")
    keys = ["series_id", "model", "sensitivity", "_h"]
    if normalized.duplicated(keys).any():
        raise GateFailedError("Laporan evaluasi ditolak: ada baris metrik duplikat.", code="E-GATE")

    expected_models: dict[str, set[str]] = {}
    for series_id, report in locked.items():
        selection = report.get("selection", {})
        candidates = selection.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != summary.get(
                "candidate_count_by_series", {}).get(series_id):
            raise LockViolationError("Laporan evaluasi ditolak: kandidat T6.1 berbeda dari lock.",
                                     log_detail=series_id)
        expected_models[series_id] = {"naive", *(str(candidate["model"]) for candidate in candidates)}
        rows = normalized.loc[normalized["series_id"].astype(str).eq(series_id)]
        if set(rows["model"].astype(str)) != expected_models[series_id]:
            raise LockViolationError("Laporan evaluasi ditolak: cakupan model T6.1 berbeda dari lock.",
                                     log_detail=series_id)
        if summary.get("selection_reports", {}).get(series_id) != report.get("git_commit_hash"):
            raise LockViolationError("Laporan evaluasi ditolak: laporan seleksi terkunci tidak cocok dengan T6.1.",
                                     log_detail=series_id)
        if not rows["unit"].astype(str).eq(f"Rp/{config.data_spec['scope']['unit']}").all():
            raise GateFailedError("Laporan evaluasi ditolak: satuan metrik tidak sesuai konfigurasi.", code="E-GATE",
                                  log_detail=series_id)
        if rows.groupby(["model", "sensitivity"], observed=True).size().ne(len(_HORIZONS)).any():
            raise GateFailedError("Laporan evaluasi ditolak: jumlah horizon per model tidak lengkap.", code="E-GATE",
                                  log_detail=series_id)
    if set(normalized["series_id"].astype(str)) != set(series_ids):
        raise LockViolationError("Laporan evaluasi ditolak: seri T6.1 berbeda dari lock.")

    for name in (*_METRICS, "n", "n_mape"):
        numeric = pd.to_numeric(normalized[name], errors="coerce")
        if numeric.isna().any() or not numeric.map(lambda value: math.isfinite(float(value))).all():
            raise GateFailedError("Laporan evaluasi ditolak: terdapat nilai metrik non-finite.", code="E-GATE",
                                  log_detail=f"column={name}")
        normalized[name] = numeric
    return normalized


def _same_sensitivity(metrics: pd.DataFrame) -> bool:
    compare = metrics.pivot(index=["series_id", "model", "_h"], columns="sensitivity",
                            values=["n", "n_mape", *_METRICS])
    if not {"exclude_imputed", "include_imputed"}.issubset(set(compare.columns.get_level_values(1))):
        return False
    left = compare.xs("exclude_imputed", axis=1, level=1)
    right = compare.xs("include_imputed", axis=1, level=1)
    return left.equals(right)


def _fmt_idr(value: Any) -> str:
    if pd.isna(value):
        return "—"
    number = f"{float(value):,.2f}"
    return "Rp " + number.replace(",", "\0").replace(".", ",").replace("\0", ".")


def _fmt_number(value: Any) -> str:
    if pd.isna(value):
        return "—"
    number = f"{float(value):,.2f}"
    return number.replace(",", "\0").replace(".", ",").replace("\0", ".")


def _fmt_pct(value: Any) -> str:
    return "—" if pd.isna(value) else f"{float(value) * 100:.2f}%"


def _series_title(series_id: str) -> str:
    commodity = series_id.split("__", 1)[0].replace("_", " ").title()
    return f"{commodity} — Sumatera Utara, konsumen eceran"


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_md(value) for value in row) + " |" for row in rows)
    return lines


def _write_metric_heatmap(rows: pd.DataFrame, series_id: str, output_dir: Path) -> Path:
    """Export an OO Matplotlib heatmap using only the already persisted MAE table."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    selected = rows.loc[rows["sensitivity"].eq("exclude_imputed")].copy()
    wide = selected.pivot(index="model", columns="_h", values="MAE")
    model_order = selected.loc[selected["_h"].eq("macro")].set_index("model")["MAE"].sort_values().index
    matrix = wide.loc[model_order, [str(h) for h in range(1, 8)]]
    fig = Figure(figsize=(10.5, max(7.5, len(matrix) * 0.29)), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title(f"MAE per horizon — {_series_title(series_id)}")
    ax.set_xlabel("Horizon prediksi")
    ax.set_ylabel("Model (diurutkan menurut MAE macro)")
    ax.set_xticks(range(7), [f"H{h}" for h in range(1, 8)])
    ax.set_yticks(range(len(matrix)), [str(name) for name in matrix.index], fontsize=7)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("MAE (Rp/kg)")
    path = output_dir / f"mae_horizon_{series_id}.png"
    temp_path = output_dir / f".{path.stem}.tmp.png"
    fig.savefig(temp_path, format="png", dpi=180)
    os.replace(temp_path, path)
    fig.clear()
    return path


def _render_markdown(normalized: pd.DataFrame, summary: dict[str, Any], locked: dict[str, dict[str, Any]],
                     splits: dict[str, dict[str, Any]], qualities: dict[str, dict[str, Any]],
                     ablations: dict[str, pd.DataFrame], figures: dict[str, str],
                     sensitivity_identical: bool, decision_note: str) -> str:
    lines = [
        "# Laporan Evaluasi Model Pangan",
        "",
        f"**Run T6.1:** `{summary['run_id']}`  \n**Config hash:** `{summary['config_hash']}`  \n"
        f"**Periode target uji:** {summary['test_window']['start']} sampai {summary['test_window']['end']}  \n"
        "**Unit metrik:** Rp/kg",
        "",
        "## Ringkasan",
        "",
        "Evaluasi ini merujuk pada satu run T6.1 untuk kandidat yang sudah terkunci. Setiap seri memuat 31 kandidat ML dan baseline naive. Tabel kandidat tetap melaporkan hasil apa adanya, termasuk model yang setara atau lebih buruk daripada naive.",
        "",
        "| Seri | Model terpilih (K1–K6) | MAE macro model | MAE macro naive | Skill vs naive | Kategori uji |",
        "|---|---|---:|---:|---:|---|",
    ]
    selected_summary: dict[str, tuple[str, float, float, str, float]] = {}
    for series_id in sorted(locked):
        report = locked[series_id]
        selected = str(report["selection"]["selected_model"])
        data = normalized.loc[(normalized["series_id"].eq(series_id))
                              & normalized["sensitivity"].eq("exclude_imputed")
                              & normalized["_h"].eq("macro")].set_index("model")
        selected_mae = float(data.loc[selected, "MAE"])
        naive_mae = float(data.loc["naive", "MAE"])
        classification = summary["classification"][series_id][selected]
        category = str(classification["category"])
        skill = float(classification["skill_macro"])
        selected_summary[series_id] = (selected, selected_mae, naive_mae, category, skill)
        category_id = {"better_than_naive": "lebih baik", "equivalent": "setara",
                       "worse_than_naive": "lebih buruk"}.get(category, category)
        lines.append(f"| {_series_title(series_id)} | `{selected}` | {_fmt_idr(selected_mae)} | "
                     f"{_fmt_idr(naive_mae)} | {_fmt_pct(skill)} | {category_id} |")

    lines.extend([
        "",
        "Tidak ada klaim performa permanen. MAE macro adalah ringkasan; rincian H1–H7, RMSE, MAPE, ME, dan `n` tersedia di bawah.",
        "",
        "## Data dan split",
        "",
        "| Seri | Sumber | Rentang data | Train (label layak) | Validasi (label layak) | Uji (label layak) | Origin uji | Origin pertama–terakhir | Hari imputasi | Label imputasi dikeluarkan | Gerbang 1 |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---|",
    ])
    for series_id in sorted(locked):
        split = splits[series_id]
        quality = qualities[series_id]
        obs = quality.get("observations", {})
        test_meta = _test_range_from_split(split)
        imputed = int(obs.get("imputed_ffill", obs.get("imputed", 0)))
        # T6.1 reports equal counts across include/exclude-imputed sensitivities; no imputed test targets were scored.
        excluded_imputed_test = 0
        lines.append(
            f"| {_series_title(series_id)} | Kementan Panel Harga Pangan (Sumber A) | "
            f"{quality['date_range']['start']}–{quality['date_range']['end']} | "
            f"{split['train']['calendar_days']} ({split['train']['eligible_rows']}) | "
            f"{split['validation']['calendar_days']} ({split['validation']['eligible_rows']}) | "
            f"{split['test']['calendar_days']} ({split['test']['eligible_rows']}) | "
            f"{test_meta['origins']} | {test_meta['origin_start']}–{test_meta['origin_end']} | "
            f"{imputed} | {excluded_imputed_test} pada target uji | {quality['gate_status']} |"
        )
    first_quality = qualities[sorted(qualities)[0]]
    observation = first_quality.get("observations", {})
    source_missing = int(observation.get("source_missing", 0))
    imputed_all = int(observation.get("imputed_ffill", observation.get("imputed", 0)))
    unavailable = source_missing + imputed_all
    total_days = int(first_quality.get("date_range", {}).get("calendar_days", 0))
    unavailable_pct = 100 * unavailable / total_days if total_days else 0.0
    lines.extend([
        "",
        f"Semua seri memakai Sumber A. Sumber B tidak dipakai sebagai model atau *ground truth*. Kualitas penuh mencatat {imputed_all} hari `ffill` dan {source_missing} hari `source_missing` dari {total_days} hari kalender ({unavailable_pct:.2f}% hari tidak observed). Gerbang 1 berstatus PASS untuk ketiga seri; V14 cabai berstatus WARN yang sebelumnya ditinjau sebagai siklus pasar (lihat keputusan T3.10).",
        "",
        "Split uji berakhir pada 10 Desember 2026, sehingga Desember hanya mencakup 1–10 Desember. Untuk setiap seri, T6.1 memakai 151 origin dengan target H1–H7; jumlah pasangan per horizon dan `n_h` dirinci di tabel hitungan.",
        "",
        "## Metrik seluruh kandidat",
        "",
        "Nilai di bawah berasal dari `final_evaluation_metrics.csv`, hanya subset `exclude_imputed`; angka ditampilkan dengan dua desimal, sedangkan CSV menyimpan presisi penuh. MAPE ditampilkan sebagai persen. `macro` dan `pooled` mengikuti agregasi T6.1.",
    ])
    for series_id in sorted(locked):
        series_rows = normalized.loc[normalized["series_id"].eq(series_id)]
        ids = list(dict.fromkeys(["naive", *sorted(model for model in series_rows["model"].unique() if model != "naive")]))
        metric_rows = series_rows.loc[series_rows["sensitivity"].eq("exclude_imputed")]
        lines.extend(["", f"### {_series_title(series_id)}", ""])
        for metric in _METRICS:
            unit = "%" if metric == "MAPE" else "Rp/kg"
            lines.extend([f"#### {metric} ({unit})", ""])
            table_rows: list[list[Any]] = []
            for model in ids:
                rowset = metric_rows.loc[metric_rows["model"].eq(model)].set_index("_h")
                formatter = _fmt_pct if metric == "MAPE" else _fmt_idr
                table_rows.append([model, *[formatter(rowset.loc[h, metric]) for h in _HORIZONS]])
            lines.extend(_table(["Model", *[f"H{h}" if h.isdigit() else h.title() for h in _HORIZONS]],
                                table_rows))
            lines.append("")
        n_rows = []
        n_mape_rows = []
        for model in ids:
            rowset = metric_rows.loc[metric_rows["model"].eq(model)].set_index("_h")
            n_rows.append([model, *[str(int(rowset.loc[h, "n"])) for h in _HORIZONS]])
            n_mape_rows.append([model, *[str(int(rowset.loc[h, "n_mape"])) for h in _HORIZONS]])
        horizon_headers = [f"H{h}" if h.isdigit() else h.title() for h in _HORIZONS]
        lines.extend(["#### Jumlah pasangan evaluasi (`n`)", ""])
        lines.extend(_table(["Model", *horizon_headers], n_rows))
        lines.extend(["", "#### Jumlah pasangan valid untuk MAPE (`n_mape`)", ""])
        lines.extend(_table(["Model", *horizon_headers], n_mape_rows))

    lines.extend(["", "## Perbandingan dengan baseline naive", "",
                  "Skill dihitung oleh T6.1 sebagai pengurangan MAE relatif terhadap naive; kategori memakai ambang yang dikunci di konfigurasi. CI bootstrap tidak tersedia karena T6.2 opsional tidak dijalankan."])
    for series_id in sorted(locked):
        lines.extend(["", f"### {_series_title(series_id)}", ""])
        rows = []
        for model, comparison in summary["classification"][series_id].items():
            if model == "naive":
                continue
            skill_h = comparison["skill_by_horizon"]
            rows.append([model, *[_fmt_pct(skill_h[str(h)]) for h in range(1, 8)],
                         _fmt_pct(comparison["skill_macro"]),
                         {"better_than_naive": "lebih baik", "equivalent": "setara",
                          "worse_than_naive": "lebih buruk"}.get(comparison["category"], comparison["category"])])
        lines.extend(_table(["Model", *[f"H{h}" for h in range(1, 8)], "Macro", "Kategori"], rows))

    lines.extend(["", "## Sensitivitas target imputasi", ""])
    if sensitivity_identical:
        lines.append("Hasil `include_imputed` dan `exclude_imputed` identik pada seluruh model, horizon, agregat, `n`, dan `n_mape` (1.728 baris laporan T6.1; 864 pasangan perbandingan sensitivitas). Seluruh 151 target pada setiap horizon uji berstatus observed; tidak ada target imputasi yang dikeluarkan dari metrik uji.")
    else:
        lines.append("Perbedaan sensitivitas ditemukan; rincian metrik kedua mode tetap tersedia di `final_evaluation_metrics.csv`.")
    lines.extend(["Label `imputed_ffill` dikeluarkan dari pelatihan dan metrik sesuai OML-02; nilai imputasi tetap dapat memengaruhi fitur kausal pada baris setelahnya.",
                  "Sensitivitas validasi tidak memiliki pasangan keluaran `include_imputed`/`exclude_imputed` tersimpan; tabel ablasi melaporkan mode target yang tercatat dan tidak dievaluasi ulang oleh laporan ini.",
                  "", "## Ablasi E1–E3 pada validasi", "",
                  "Tabel ini mencakup B0, setiap varian E1/E2/E3, serta keputusan per algoritma. E1 yang tidak memenuhi ambang tetap ditampilkan sebagai kandidat yang ditolak."])
    for series_id in sorted(locked):
        lines.extend(["", f"### {_series_title(series_id)}", ""])
        rows = []
        frame = ablations[series_id]
        macros = frame.loc[frame["_h"].eq("macro")]
        for row in macros.sort_values(["model", "variant"]).to_dict(orient="records"):
            passes = row.get("passes_threshold")
            selected = row.get("selected")
            rows.append([row["model"], row["variant"], row["target_mode"], _fmt_idr(row["MAE_macro"]),
                         "ya" if pd.notna(passes) and bool(passes) else "tidak" if pd.notna(passes) else "—",
                         "terpilih B*" if str(selected).casefold() == "true" else "tidak",
                         row.get("decision_reason", "")])
        lines.extend(_table(["Algoritma", "Varian", "Target", "MAE macro validasi", "Lolos ambang", "Status B*", "Alasan"], rows))

    lines.extend(["", "## Keputusan K1–K6", "",
                  "Tabel berikut mencatat bukti seleksi validasi untuk setiap kandidat ML; hasil uji T6.1 tidak dipakai untuk mengubah pilihan."])
    for series_id in sorted(locked):
        report = locked[series_id]
        selection = report["selection"]
        lines.extend(["", f"### {_series_title(series_id)} — terpilih `{selection['selected_model']}`", "",
                      _md(selection.get("selection_reason", "")), ""])
        candidates = []
        for candidate in selection["candidates"]:
            k1, k2, k3 = candidate["K1"], candidate["K2"], candidate["K3"]
            k4a, k4b, k5, k6 = (candidate[key] for key in ("K4a", "K4b", "K5_ranks", "K6"))
            candidates.append([
                candidate["model"],
                "lulus" if k1["pass"] else "gagal",
                f"{'lulus' if k2['pass'] else 'gagal'}; {candidate['naive_category']}; skill {_fmt_pct(candidate['skill_vs_naive'])}",
                f"rank {k3['rank']} ({k3['eligible_pool']})",
                f"K4a {'lulus' if k4a['pass'] else 'gagal'} ({_fmt_pct(k4a['win_rate'])}); K4b {'lulus' if k4b['pass'] else 'gagal'}",
                f"MAE #{k5['MAE']}, RMSE #{k5['RMSE']}, MAPE #{k5['MAPE']}",
                f"{'terpilih' if k6['selected'] else 'tidak'}; {'di' if k6['in_tie_band'] else 'di luar'} band seri",
            ])
        lines.extend(_table(["Kandidat", "K1", "K2", "K3", "K4", "K5", "K6"], candidates))

    lines.extend(["", "## Grafik", "", "### MAE per horizon", ""])
    for series_id in sorted(figures):
        lines.append(f"![Heatmap MAE per horizon untuk {_series_title(series_id)}]({figures[series_id]})")
        lines.append("")
    lines.extend([
        "### Aktual vs prediksi dan contoh forecast",
        "",
        decision_note,
        "",
        "Tidak ada grafik aktual-vs-prediksi H1/H7 atau contoh forecast pada origin kuartil MAE. Laporan T6.1 hanya menyimpan metrik agregat, bukan prediksi per origin. Sesuai keputusan pemilik proyek pada 2026-12-18, batas evaluasi satu-kali T6.1 dipertahankan: target uji tidak dibaca ulang untuk merekonstruksi grafik. Karena itu tidak ada contoh forecast yang dipilih secara retrospektif.",
        "",
        "## Keterbatasan",
        "",
        "- Strategi rekursif dapat mengakumulasi galat menjelang H7; pada naive Cabai, galat H7 historis sekitar empat kali H1.",
        "- Model hanya memakai riwayat harga dan kalender sederhana; guncangan eksternal tidak dimodelkan. Cabai sangat siklis, dan pergeseran median 90 hari yang pernah tercatat mencapai +169%; pembalikan rezim pada H4–H7 sulit dipelajari dari riwayat harga saja.",
        "- Model pohon tidak mengekstrapolasi di luar rentang harga latih; saat tren menembus rentang historis, estimasi dapat bias. Tinjau ME dan rentang harga latih.",
        "- Riwayat sekitar 35,3 bulan hanya mencakup dua sampai tiga siklus tahunan; pola musiman bulanan belum cukup konsisten untuk dipelajari andal.",
        "- Origin saling berautokorelasi; 151 origin hanya setara kira-kira 22 minggu independen. Uji mencakup satu jendela Jul–Des 2026 dan satu rezim harga, sehingga ketidakpastian tidak kecil dan hasil belum tentu berlaku pada periode lain.",
        "- Desember 2026 hanya tercakup sampai tanggal 10; tanggal tersebut bertepatan dengan fase harga Cabai yang tinggi (rata-rata historis Rp 71.219/kg pada 1–10 Desember).",
        f"- Tiga hari `ffill` ({(imputed_all / total_days * 100) if total_days else 0:.2f}% hari kalender) dapat menyamarkan volatilitas; label imputasi dikeluarkan, tetapi imputasi tetap memengaruhi fitur di sekitarnya.",
        "- Perubahan jumlah pelapor atau metodologi dapat menimbulkan patahan data. Lisensi formal dan sinkronisasi Kementan–Bapanas masih `NOT VERIFIED`; laporan ini untuk eksperimen akademik lokal dan bukan klaim bahwa data setara dengan data resmi Bapanas.",
        "- Kinerja historis tidak menjamin kinerja mendatang.",
        "",
        "## Catatan reproduksibilitas",
        "",
        f"Laporan ini dibangun dari ringkasan T6.1 `{summary['run_id']}`, laporan seleksi terkunci, SplitPlan, laporan kualitas, dan tabel ablasi yang ada. Stage `train report` tidak melatih model, tidak memanggil evaluator, dan tidak membaca target uji.",
        "",
    ])
    return "\n".join(lines)


def _test_range_from_split(split: dict[str, Any]) -> dict[str, Any]:
    test = split["test"]
    end = pd.Timestamp(test["end"])
    start = pd.Timestamp(test["start"])
    return {"origins": int(test["origins"]), "origin_start": (start - pd.Timedelta(days=1)).date().isoformat(),
            "origin_end": (end - pd.Timedelta(days=7)).date().isoformat()}


def write_evaluation_report(project_root: Path, processed_dir: Path, config: Config,
                            locked: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Write a deterministic Markdown report and MAE heatmaps from persisted evaluation outputs only."""
    if set(locked) != _EXPECTED_SERIES:
        raise LockViolationError("Laporan evaluasi ditolak: kumpulan seri tidak sesuai lock.",
                                 log_detail=f"series={sorted(locked)}")
    reports_dir = project_root / "reports"
    summary = _read_json(reports_dir / "final_evaluation_summary.json", "ringkasan T6.1")
    try:
        metrics = pd.read_csv(reports_dir / "final_evaluation_metrics.csv")
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise GateFailedError("Laporan evaluasi ditolak: tabel T6.1 tidak dapat dibaca.", code="E-GATE",
                              log_detail=str(exc)) from exc
    normalized = _validate_metric_outputs(metrics, summary, config, locked)
    if summary.get("test_window") != {"start": "2026-07-07", "end": "2026-12-10"}:
        raise LockViolationError("Laporan evaluasi ditolak: rentang uji T6.1 tidak sesuai SplitPlan.")
    sensitivity_identical = _same_sensitivity(normalized)
    if not sensitivity_identical:
        raise GateFailedError("Laporan evaluasi ditolak: sensitivitas T6.1 tidak identik dengan label uji observed.",
                              code="E-GATE")

    splits: dict[str, dict[str, Any]] = {}
    qualities: dict[str, dict[str, Any]] = {}
    ablations: dict[str, pd.DataFrame] = {}
    for series_id in sorted(locked):
        splits[series_id] = _read_json(processed_dir / f"split_plan_{series_id}.json", "SplitPlan")
        quality = _read_json(processed_dir / f"quality_report_{series_id}.json", "laporan kualitas")
        if quality.get("series_id") != series_id or quality.get("gate_status") != "PASS":
            raise GateFailedError("Laporan evaluasi ditolak: laporan Gerbang 1 tidak cocok atau bukan PASS.",
                                  code="E-GATE", log_detail=series_id)
        qualities[series_id] = quality
        ablation_path = reports_dir / f"tuning_{series_id}.csv"
        try:
            ablation = pd.read_csv(ablation_path)
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise GateFailedError("Laporan evaluasi ditolak: tabel ablasi tidak dapat dibaca.", code="E-GATE",
                                  log_detail=f"{ablation_path.name}: {exc}") from exc
        if (not {"series_id", "model", "variant", "split", "h", "MAE_macro", "selected",
                 "passes_threshold", "decision_reason", "target_mode", "config_hash"}.issubset(ablation.columns)
                or set(ablation["series_id"].astype(str)) != {series_id}
                or set(ablation["split"].astype(str)) != {"validation"}
                or set(ablation["config_hash"].astype(str)) != {config.hash()}):
            raise GateFailedError("Laporan evaluasi ditolak: bukti ablasi basi atau tidak lengkap.", code="E-GATE",
                                  log_detail=ablation_path.name)
        ablation = ablation.copy()
        ablation["_h"] = ablation["h"].map(_metric_key)
        ablations[series_id] = ablation

    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = {}
    for series_id in sorted(locked):
        figure_path = _write_metric_heatmap(
            normalized.loc[normalized["series_id"].eq(series_id)], series_id, figures_dir)
        figures[series_id] = f"figures/{figure_path.name}"
    decision_note = ("Keputusan pemilik proyek: pertahankan batas evaluasi T6.1; target uji tidak dibaca ulang untuk grafik.")
    report_text = _render_markdown(normalized, summary, locked, splits, qualities, ablations, figures,
                                   sensitivity_identical, decision_note)
    destination = reports_dir / "evaluation_report.md"
    temp_path = reports_dir / ".evaluation_report.md.tmp"
    with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(report_text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_path, destination)
    return {"status": "completed", "run_id": summary["run_id"], "report": destination.name,
            "figures": [Path(value).name for value in figures.values()],
            "series": len(locked), "predictions_recomputed": False}
