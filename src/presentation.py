"""Pure Indonesian display formatters for the Gradio presentation layer."""
from __future__ import annotations

import math
import html
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from collections.abc import Mapping
from numbers import Real
import re
from zoneinfo import ZoneInfo

import pandas as pd
import matplotlib.dates as mdates
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from src.errors import Severity
from src.schemas import ErrorInfo, PredictionResponse


_MONTHS_ID = (
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
)


def _decimal(value: int | float | Decimal, *, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
        raise TypeError(f"{name} harus berupa angka")
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} harus berupa angka finite") from exc
    if not number.is_finite() or not math.isfinite(float(number)):
        raise ValueError(f"{name} harus berupa angka finite")
    return number


def format_rupiah(value: int | float | Decimal, *, unit: str | None = None) -> str:
    """Format a Rupiah value for display, rounding only the returned text."""
    grouped = f"{_round_rupiah(value):,}".replace(",", ".")
    suffix = f"/{unit}" if unit else ""
    return f"Rp {grouped}{suffix}"


def _round_rupiah(value: int | float | Decimal) -> int:
    return int(_decimal(value, name="value").quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _format_plot_date(value: float, _position: int) -> str:
    point = mdates.num2date(value)
    return f"{point.day:02d} {_MONTHS_ID[point.month - 1]}"


def format_date_id(value: date) -> str:
    """Format a date as DD MMM YYYY using fixed Indonesian month abbreviations."""
    if not isinstance(value, date):
        raise TypeError("value harus berupa datetime.date")
    return f"{value.day:02d} {_MONTHS_ID[value.month - 1]} {value.year:04d}"


def format_percent(value: int | float | Decimal) -> str:
    """Format a percentage value (percent points) with one decimal and a comma."""
    rounded = _decimal(value, name="value").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{rounded:.1f}".replace(".", ",") + "%"


def format_days_ago(days: int) -> str:
    """Format a nonnegative age in days for a summary line."""
    if isinstance(days, bool) or not isinstance(days, int):
        raise TypeError("days harus berupa integer")
    if days < 0:
        raise ValueError("days tidak boleh negatif")
    return f"{days} hari yang lalu"


_ESTIMATE_NOTICE = (
    "Ini estimasi, bukan harga aktual. Angka berikut dihasilkan model Machine Learning dari pola harga yang lalu. "
    "Bukan harga resmi dan bukan jaminan harga mendatang. Kesalahan dapat membesar pada hari-hari akhir "
    "karena prediksi dilakukan berantai."
)
_WARNING_ORDER = ("W-STALE", "W-NOT-BEAT-NAIVE", "W-JUMP", "W-OUT-OF-RANGE")


def callout_css() -> str:
    """CSS callout ringkas dengan label dan warna teks yang kontras terhadap latar."""
    return """
.fp-callout { border-left: 4px solid; border-radius: 4px; padding: .75rem 1rem; margin: .5rem 0; }
.fp-callout strong { display: inline-block; margin-bottom: .25rem; }
.fp-info { color: #1e3a8a; background: #eff6ff; border-color: #1d4ed8; }
.fp-warn { color: #78350f; background: #fffbeb; border-color: #b45309; }
.fp-error { color: #7f1d1d; background: #fef2f2; border-color: #b91c1c; }
""".strip()


def _callout(kind: str, label: str, message: str) -> str:
    safe_label = html.escape(label)
    safe_message = html.escape(message).replace("\n", "<br>")
    return f'<div class="fp-callout fp-{kind}"><strong>{safe_label}</strong><br>{safe_message}</div>'


def render_banner(response: PredictionResponse | ErrorInfo) -> str:
    """Render success notices or the catalog-backed error banner."""
    if isinstance(response, ErrorInfo):
        return render_error(response)
    if not isinstance(response, PredictionResponse):
        raise TypeError("response harus berupa PredictionResponse atau ErrorInfo")
    parts = [_callout("info", "ℹ Informasi estimasi", _ESTIMATE_NOTICE)]
    warning_groups: dict[str, list[str]] = {code: [] for code in _WARNING_ORDER}
    for warning in response.warnings:
        if warning.code in warning_groups and warning.message not in warning_groups[warning.code]:
            warning_groups[warning.code].append(warning.message)
    for code in _WARNING_ORDER:
        messages = warning_groups[code]
        if messages:
            parts.append(_callout("warn", "⚠ Peringatan", " ".join(messages)))
    return "\n\n".join(parts)


def render_error(error: ErrorInfo) -> str:
    """Render only the user-safe message and action supplied by ``errors.py``."""
    if not isinstance(error, ErrorInfo):
        raise TypeError("error harus berupa ErrorInfo")
    if error.severity is not Severity.BLOCK:
        raise ValueError("render_error hanya menerima galat BLOCK")
    content = f"{error.user_message}\nYang dapat dilakukan: {error.hint}"
    return _callout("error", "⛔ Tidak dapat memprediksi", content)


def _display_label(value: str, *, price_level: bool = False) -> str:
    label = " ".join(str(value).replace("_", " ").split()).title()
    if price_level and not label.casefold().startswith("harga "):
        label = f"Harga {label}"
    return label


def format_label(value: str) -> str:
    """Format a canonical registry ID as a compact display label."""
    return _display_label(value)


def render_startup_notice(message: str) -> str:
    """Render an informational startup state without treating it as a prediction error."""
    return _callout("info", "ℹ Info", message)


def render_summary(response: PredictionResponse, *, today: date | None = None) -> str:
    """Render the last observed point and its age; ``today`` supports deterministic tests."""
    if not isinstance(response, PredictionResponse):
        raise TypeError("response harus berupa PredictionResponse")
    today = today or datetime.now(ZoneInfo("Asia/Jakarta")).date()
    if not isinstance(today, date):
        raise TypeError("today harus berupa datetime.date")
    origin = response.origin_date.date()
    age = (today - origin).days
    title = " · ".join((
        _display_label(response.commodity),
        _display_label(response.region),
        _display_label(response.price_level, price_level=True),
    ))
    return (
        f"**{title}**\n\n"
        f"Data terakhir: {format_date_id(origin)} · Harga terakhir: "
        f"{format_rupiah(response.last_price, unit=response.unit)} "
        f"({format_days_ago(age)})"
    )


def render_table(response: PredictionResponse) -> pd.DataFrame:
    """Return the fixed seven-day, non-interactive-ready table data without Gradio."""
    if not isinstance(response, PredictionResponse):
        raise TypeError("response harus berupa PredictionResponse")
    forecast = response.forecast
    if len(forecast.dates) != 7:
        raise ValueError("tabel hanya dapat dirender untuk estimasi tujuh hari")
    rows = [
        {
            "Hari ke-": day,
            "Tanggal": format_date_id(target.date()),
            "Estimasi harga": format_rupiah(value),
            "Satuan": f"Rp/{response.unit}",
        }
        for day, (target, value) in enumerate(zip(forecast.dates, forecast.values), start=1)
    ]
    return pd.DataFrame(rows, columns=["Hari ke-", "Tanggal", "Estimasi harga", "Satuan"])


def render_limitations(*, n_imputed: int) -> str:
    """Render the fixed disclosure list, adding item seven only when imputation occurred."""
    if isinstance(n_imputed, bool) or not isinstance(n_imputed, int) or n_imputed < 0:
        raise ValueError("n_imputed harus berupa integer nonnegatif")
    items = [
        (1, "Hasil adalah estimasi model; bukan harga resmi, bukan jaminan harga mendatang."),
        (2, "Kesalahan dapat membesar pada hari-hari akhir karena setiap hari diprediksi dari hasil prediksi hari sebelumnya."),
        (3, "Model hanya belajar dari pola harga masa lalu dan kalender sederhana (hari dan bulan). Cuaca ekstrem, gagal panen, kebijakan, hari raya, dan kejadian tak terduga tidak diperhitungkan."),
        (4, "Kinerja dapat menurun jika pola harga berubah. Hasil pengujian lalu tidak menjamin kinerja mendatang."),
        (5, "Harga bersumber dari laporan/agregasi instansi sumber, bukan transaksi di setiap pasar. Hasil untuk satu wilayah tidak berlaku untuk wilayah lain."),
        (6, "Data tidak diperbarui otomatis; kemutakhiran bergantung pada tanggal data terakhir yang tersedia."),
    ]
    if n_imputed > 0:
        items.append((7, "Hari tanpa laporan diisi dengan harga sebelumnya sehingga dapat menyamarkan fluktuasi."))
    items.append((8, "Aplikasi ini tidak memberikan saran membeli, menjual, atau intervensi pasar."))
    return "\n".join(f"{index}. {item}" for index, item in items)


def render_figure(response: PredictionResponse, *, history_days: int) -> Figure:
    """Build an Agg-backed OO figure; the caller passes configured ``ui.plot_history_days``."""
    if not isinstance(response, PredictionResponse):
        raise TypeError("response harus berupa PredictionResponse")
    if isinstance(history_days, bool) or not isinstance(history_days, int) or history_days < 1:
        raise ValueError("history_days harus berupa integer positif")
    if len(response.forecast.dates) != 7:
        raise ValueError("grafik hanya dapat dirender untuk estimasi tujuh hari")
    if not response.history:
        raise ValueError("grafik memerlukan riwayat harga aktual")

    origin = pd.Timestamp(response.origin_date)
    cutoff = origin - pd.Timedelta(days=history_days - 1)
    history = [(pd.Timestamp(day), value) for day, value in response.history
               if cutoff <= pd.Timestamp(day) <= origin]
    if not history:
        raise ValueError("jendela grafik tidak memuat riwayat harga aktual")
    # T is always the final valid observed point, shared by actual and forecast lines.
    if history[-1][0] != origin:
        history.append((origin, response.last_price))
    elif pd.isna(history[-1][1]):
        history[-1] = (origin, response.last_price)

    actual_dates = [point[0] for point in history]
    actual_values = [float(value) if pd.notna(value) else float("nan") for _, value in history]
    forecast_dates = [origin, *map(pd.Timestamp, response.forecast.dates)]
    forecast_values = [_round_rupiah(response.last_price),
                       *(_round_rupiah(value) for value in response.forecast.values)]

    figure = Figure(figsize=(9, 4.6), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(1, 1, 1)
    axis.set_facecolor("white")
    axis.plot(actual_dates, actual_values, color="#17365d", linestyle="-", linewidth=2,
              label="Harga aktual")
    axis.plot(forecast_dates, forecast_values, color="#b45309", linestyle="--", marker="o",
              linewidth=2, markersize=5, label="Estimasi model")
    axis.axvline(origin, color="#475569", linestyle=":", linewidth=1, label="Data terakhir")

    commodity = _display_label(response.commodity)
    region = _display_label(response.region)
    axis.set_title(f"{commodity} — {region}: harga aktual dan estimasi 7 hari", fontsize=12)
    axis.set_xlabel("Tanggal", fontsize=11)
    axis.set_ylabel(f"Harga (Rp/{response.unit})", fontsize=11)
    axis.tick_params(axis="both", labelsize=11)
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: format_rupiah(value)[3:]))
    axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    axis.xaxis.set_major_formatter(FuncFormatter(_format_plot_date))
    axis.margins(y=0.05)
    axis.grid(axis="y", color="#d1d5db", linewidth=0.6, alpha=0.8)
    axis.legend(loc="best", fontsize=11)

    first_actual = format_date_id(actual_dates[0].date())
    origin_label = format_date_id(origin.date())
    first_forecast = format_date_id(forecast_dates[1].date())
    last_forecast = format_date_id(forecast_dates[-1].date())
    figure.subplots_adjust(bottom=0.27)
    figure.text(
        0.08, 0.025,
        f"Grafik menampilkan harga aktual {first_actual} s.d. {origin_label} dan estimasi "
        f"{first_forecast} s.d. {last_forecast}. Nilai lengkap ada pada tabel.",
        ha="left", va="bottom", fontsize=11, wrap=True,
    )
    return figure


def _format_metadata_date(value: str) -> str:
    return format_date_id(pd.Timestamp(value).date())


def _metadata_text(value: object) -> str:
    """Escape dynamic metadata before placing it in Markdown/HTML output."""
    return html.escape(str(value), quote=True)


def render_info(response: PredictionResponse, *, attribution_source: str) -> str:
    """Render UI-11 from the response's artifact metadata and configured attribution."""
    if not isinstance(response, PredictionResponse):
        raise TypeError("response harus berupa PredictionResponse")
    if not isinstance(attribution_source, str) or not attribution_source.strip():
        raise ValueError("attribution_source harus berupa teks tidak kosong")

    metadata = response.model_info
    required = (
        "algorithm", "model_version", "trained_at", "strategy", "horizon", "data_end", "beats_naive",
        "library_versions", "source_name", "source_retrieved_at", "data_start", "commodity_id", "region_id",
        "price_level", "unit", "n_observed", "pct_missing", "n_imputed", "imputation_rule",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise KeyError(f"metadata UI tidak lengkap: {', '.join(missing)}")

    if metadata["strategy"] != "recursive_one_step":
        raise ValueError("strategi prediksi metadata tidak didukung untuk tampilan")
    versions = metadata["library_versions"]
    if not isinstance(versions, dict) and not hasattr(versions, "items"):
        raise TypeError("library_versions harus berupa mapping")
    version_labels = {"python": "Python", "sklearn": "scikit-learn", "pandas": "pandas",
                      "numpy": "NumPy", "joblib": "joblib"}
    missing_versions = [key for key in version_labels if key not in versions]
    if missing_versions:
        raise KeyError(f"library_versions tidak lengkap: {', '.join(missing_versions)}")
    version_text = "; ".join(
        f"{label} {_metadata_text(versions[key])}" for key, label in version_labels.items()
    )

    if not isinstance(metadata["beats_naive"], bool):
        raise TypeError("beats_naive harus berupa boolean")
    if isinstance(metadata["n_imputed"], bool) or not isinstance(metadata["n_imputed"], int):
        raise TypeError("n_imputed harus berupa integer")
    if isinstance(metadata["n_observed"], bool) or not isinstance(metadata["n_observed"], int):
        raise TypeError("n_observed harus berupa integer")
    if metadata["n_imputed"] < 0 or metadata["n_observed"] < 0:
        raise ValueError("jumlah hari metadata tidak boleh negatif")
    missing_percent = _decimal(metadata["pct_missing"], name="pct_missing") * 100
    if not Decimal("0") <= missing_percent <= Decimal("100"):
        raise ValueError("pct_missing metadata harus berupa proporsi 0..1")

    horizon = metadata["horizon"]
    strategy_text = (f"Prediksi satu hari ke depan yang diulang berantai selama "
                     f"{_metadata_text(horizon)} hari")
    naive_text = (
        "Pada pengujian, model ini lebih baik daripada tebakan sederhana "
        "(harga besok sama dengan harga hari ini)."
        if metadata["beats_naive"] else
        "Pada pengujian, model ini tidak terbukti lebih baik daripada tebakan sederhana "
        "(harga besok sama dengan harga hari ini)."
    )

    rows = [
        ("Algoritma", _metadata_text(metadata["algorithm"])),
        ("Versi model", _metadata_text(metadata["model_version"])),
        ("Tanggal pelatihan", _format_metadata_date(metadata["trained_at"])),
        ("Strategi prediksi", strategy_text),
        ("Data latih sampai", _format_metadata_date(metadata["data_end"])),
        ("Pembanding sederhana", naive_text),
    ]
    warning_notes = [
        f"<small>⚠ {_metadata_text(warning.message)}</small>"
        for warning in response.warnings
        if warning.code in ("W-LIB-VERSION", "W-MODEL-OLDER-THAN-DATA")
    ]
    rows.append(("Versi pustaka", f"<small>{version_text}</small>"))
    rows.extend([
        ("Sumber", f"{_metadata_text(_display_label(metadata['source_name']))} · "
                   f"{_metadata_text(attribution_source.strip())}"),
        ("Tanggal pengambilan data", _format_metadata_date(metadata["source_retrieved_at"])),
        ("Tanggal data terakhir", format_date_id(response.origin_date.date())),
        ("Periode data", f"{_format_metadata_date(metadata['data_start'])} – "
                         f"{_format_metadata_date(metadata['data_end'])}"),
        ("Komoditas / wilayah / tingkat harga", " / ".join((
            _metadata_text(_display_label(metadata["commodity_id"])),
            _metadata_text(_display_label(metadata["region_id"])),
            _metadata_text(_display_label(metadata["price_level"], price_level=True)),
        ))),
        ("Satuan", f"Rp/{_metadata_text(metadata['unit'])}"),
        ("Jumlah hari dengan data asli", f"{metadata['n_observed']:,}".replace(",", ".")),
        ("Hari tanpa data", format_percent(missing_percent)),
    ])
    if metadata["n_imputed"] > 0:
        rule = str(metadata["imputation_rule"])
        match = re.fullmatch(r"ffill_max_(\d+)_days", rule)
        if match:
            imputation_text = (
                f"{metadata['n_imputed']} hari diisi dengan harga hari sebelumnya "
                f"(maks. {match.group(1)} hari berturut-turut)"
            )
        else:
            imputation_text = (f"{metadata['n_imputed']} hari diisi (aturan: "
                               f"{_metadata_text(rule)})")
        rows.append(("Hari yang diisi", imputation_text))

    model_rows = "\n".join(f"- **{label}:** {value}" for label, value in rows[:7])
    data_rows = "\n".join(f"- **{label}:** {value}" for label, value in rows[7:])
    note_text = "\n".join(warning_notes)
    parts = [f"### Model\n{model_rows}", f"### Data\n{data_rows}"]
    if note_text:
        parts.append(note_text)
    return "\n\n".join(parts)


def _metric_value(metrics: Mapping[str, object], name: str, horizon: str) -> float | None:
    values = metrics.get(name)
    if not isinstance(values, Mapping) or horizon not in values:
        raise KeyError(f"metrik {name}.{horizon} tidak tersedia")
    value = values[horizon]
    if value is None:
        return None
    number = _decimal(value, name=f"{name}.{horizon}")
    if number < 0 and name != "ME":
        raise ValueError(f"metrik {name}.{horizon} tidak boleh negatif")
    return float(number)


def _format_metric(value: float | None, *, allow_missing: bool = False) -> str:
    if value is None:
        if allow_missing:
            return "—"
        raise ValueError("metrik yang diperlukan tidak boleh kosong")
    return format_rupiah(value)


def render_metrics(response: PredictionResponse) -> str:
    """Render UI-12 when enabled; return empty text when the config disables it."""
    if not isinstance(response, PredictionResponse):
        raise TypeError("response harus berupa PredictionResponse")
    if response.horizon_metrics is None:
        return ""

    metrics = response.horizon_metrics
    metadata = response.model_info
    required = ("baseline_naive_metrics", "eval", "metrics_source", "refit_scope")
    missing = [key for key in required if key not in metadata]
    if missing:
        raise KeyError(f"metadata metrik UI tidak lengkap: {', '.join(missing)}")
    if not isinstance(metrics, Mapping) or not isinstance(metadata["baseline_naive_metrics"], Mapping):
        raise TypeError("metrics_test dan baseline_naive_metrics harus berupa mapping")
    evaluation = metadata["eval"]
    if not isinstance(evaluation, Mapping):
        raise TypeError("eval harus berupa mapping")
    for key in ("n_origins", "origin_start", "origin_end"):
        if key not in evaluation:
            raise KeyError(f"eval.{key} tidak tersedia")
    n_origins = evaluation["n_origins"]
    if isinstance(n_origins, bool) or not isinstance(n_origins, int) or n_origins < 1:
        raise ValueError("eval.n_origins harus berupa integer positif")
    origin_start = _format_metadata_date(evaluation["origin_start"])
    origin_end = _format_metadata_date(evaluation["origin_end"])
    baseline = metadata["baseline_naive_metrics"]

    lines = [
        f"Hasil pengujian pada data historis (periode uji: {origin_start} – {origin_end}, "
        f"{n_origins} titik awal prediksi). Bukan jaminan kinerja mendatang.",
        "",
        "| Hari ke- | Kesalahan rata-rata model (MAE) | Kesalahan relatif (MAPE) | MAE tebakan sederhana |",
        "|---|---:|---:|---:|",
    ]
    for horizon in (*map(str, range(1, 8)), "macro"):
        mae = _metric_value(metrics, "MAE", horizon)
        mape = _metric_value(metrics, "MAPE", horizon)
        naive_mae = _metric_value(baseline, "MAE", horizon)
        label = "Rata-rata" if horizon == "macro" else horizon
        lines.append(
            f"| {label} | {_format_metric(mae)} | {format_percent(mape) if mape is not None else '—'} "
            f"| {_format_metric(naive_mae)} |"
        )
    lines.extend([
        "",
        "Keterangan: MAE = rata-rata selisih absolut estimasi dan harga aktual (dalam rupiah).",
        "MAPE = selisih relatif dalam persen. Semakin kecil semakin baik.",
        "Tebakan sederhana = harga hari berikutnya dianggap sama dengan harga terakhir.",
    ])
    if metadata["refit_scope"] == "all" and metadata["metrics_source"] != "all":
        lines.extend([
            "",
            "Metrik berasal dari model yang diuji pada periode di atas; model aplikasi dilatih ulang "
            "dengan data lebih baru.",
        ])
    return "\n".join(lines)
