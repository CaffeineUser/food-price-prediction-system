"""Local Gradio application; inference is delegated to service and display to presentation."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import uuid4

import gradio as gr
import pandas as pd

from src import presentation, service
from src.config import Config, PROJECT_ROOT, load_config
from src.registry import ModelStore, scan


_TABLE_COLUMNS = ("Hari ke-", "Tanggal", "Estimasi harga", "Satuan")
_READY_HINT = "Pilih komoditas lalu tekan **Prediksi**."


def setup_logging(config: Config) -> logging.Logger:
    """Configure the local rotating application log."""
    log_dir = Path(str(config.app["paths"]["log_dir"])).expanduser()
    if not log_dir.is_absolute():
        log_dir = PROJECT_ROOT / log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("food_price.app")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers):
        handler = RotatingFileHandler(
            log_dir / "app.log", maxBytes=1_000_000, backupCount=5, encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    return logger


def _history_is_readable(config: Config) -> bool:
    path = Path(str(config.app["paths"]["history_csv"])).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        with path.open("rb") as stream:
            stream.read(1)
    except OSError:
        return False
    return True


def _region_label(region: str, config: Config) -> str:
    scope = config.data_spec["scope"]
    if region == str(scope["region_id"]):
        return str(scope["region_name"])
    return presentation.format_label(region)


def _region_choices(regions: tuple[str, ...], config: Config) -> list[tuple[str, str]]:
    return [(_region_label(region, config), region) for region in regions]


def cleared_outputs(banner: str) -> tuple[str, str, pd.DataFrame, None, str, str]:
    """Return the fixed six outputs with no stale prediction content."""
    return banner, "", pd.DataFrame(columns=_TABLE_COLUMNS), None, "", ""


def on_predict(
    commodity: str | None,
    region: str | None,
    *,
    config: Config,
    store: ModelStore,
    logger: logging.Logger | None = None,
) -> tuple[str, str, pd.DataFrame, object | None, str, str]:
    """Handle one click, clear all result outputs on any refusal or rendering failure."""
    log = logger or logging.getLogger("food_price.app")
    try:
        outcome = service.predict(commodity, region, store=store, cfg=config, logger=log)
        if not outcome.ok:
            return cleared_outputs(presentation.render_error(outcome.error))
        response = outcome.response
        return (
            presentation.render_banner(response),
            presentation.render_summary(response),
            presentation.render_table(response),
            presentation.render_figure(
                response, history_days=int(config.app["ui"]["plot_history_days"]),
            ),
            presentation.render_info(
                response, attribution_source=str(config.app["attribution"]["source_text"]),
            ),
            presentation.render_metrics(response),
        )
    except Exception:
        incident_id = uuid4().hex[:6]
        log.exception("prediction_render_failed incident_id=%s", incident_id)
        error = service.unexpected_error(incident_id)
        return cleared_outputs(presentation.render_error(error))


def _limitations_for(commodity: str | None, region: str | None, store: ModelStore) -> str:
    if not commodity or not region:
        return presentation.render_limitations(n_imputed=0)
    try:
        series_id = store.resolve(commodity, region)
        count = store.get_bundle(series_id).metadata["n_imputed"]
    except (KeyError, TypeError, ValueError):
        count = 0
    return presentation.render_limitations(n_imputed=count)


def _initial_banner(store: ModelStore, history_available: bool) -> str:
    if not store.commodities():
        return presentation.render_startup_notice(
            "Tidak ada model yang tersedia. Hubungi pengelola aplikasi."
        )
    if not history_available:
        return presentation.render_startup_notice(
            "Data riwayat tidak tersedia atau tidak dapat dibaca. Hubungi pengelola aplikasi."
        )
    return _READY_HINT


def build_app(
    *,
    config: Config,
    store: ModelStore,
    history_available: bool,
    logger: logging.Logger | None = None,
) -> gr.Blocks:
    """Build the single-page UI; startup dependencies are injectable for local checks."""
    commodities = store.commodities()
    selected_commodity = commodities[0] if commodities else None
    regions = store.regions(selected_commodity) if selected_commodity else ()
    selected_region = regions[0] if regions else None
    has_multiple_regions = len(regions) > 1
    has_ready_inference = bool(commodities) and history_available
    initial_banner = _initial_banner(store, history_available)
    initial_fixed_region = (
        f"Wilayah: **{_region_label(selected_region, config)}**" if selected_region else ""
    )
    initial_limitations = _limitations_for(selected_commodity, selected_region, store)

    with gr.Blocks(title="Prediksi Harga Pangan") as demo:
        gr.Markdown(
            "# Prediksi Harga Pangan\n"
            "Estimasi harga 7 hari ke depan berbasis Machine Learning. Proyek eksperimen.\n\n"
            "1. Pilih komoditas · 2. Tekan **Prediksi** · 3. Baca estimasi dan keterbatasannya"
        )
        with gr.Row():
            commodity_input = gr.Dropdown(
                choices=[(presentation.format_label(item), item) for item in commodities],
                value=selected_commodity,
                label="Komoditas",
                info="Pilih komoditas yang ingin diprediksi.",
                allow_custom_value=False,
                interactive=bool(commodities),
                min_width=200,
            )
            region_input = gr.Dropdown(
                choices=_region_choices(regions, config),
                value=selected_region,
                label="Wilayah",
                info="Pilih wilayah yang ingin diprediksi.",
                allow_custom_value=False,
                interactive=has_multiple_regions,
                visible=has_multiple_regions,
                min_width=200,
            )
            fixed_region = gr.Markdown(
                initial_fixed_region,
                visible=bool(selected_region) and not has_multiple_regions,
                min_width=200,
            )
            predict_button = gr.Button(
                "Prediksi", variant="primary", interactive=has_ready_inference,
                scale=1, min_width=160,
            )

        banner = gr.Markdown(initial_banner)
        summary = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=2, min_width=320):
                table = gr.Dataframe(
                    value=None,
                    headers=list(_TABLE_COLUMNS),
                    label="Estimasi harga 7 hari ke depan",
                    interactive=False,
                    buttons=["copy"],
                    wrap=True,
                    show_row_numbers=False,
                )
            with gr.Column(scale=3, min_width=420):
                chart = gr.Plot(label="Grafik harga aktual dan estimasi")

        with gr.Accordion("Informasi model dan data", open=True):
            info = gr.Markdown()
        with gr.Accordion("Metrik evaluasi per horizon", open=False):
            metrics = gr.Markdown()
        with gr.Accordion("Keterbatasan prediksi (baca sebelum memakai hasil)", open=False):
            limitations = gr.Markdown(initial_limitations)
        attribution = str(config.app["attribution"]["source_text"])
        footer_text = f"{attribution.rstrip().rstrip('.')}. "
        footer_text += "Proyek eksperimen penerapan Machine Learning; hasil bukan harga resmi."
        gr.Markdown(footer_text)

        outputs = [banner, summary, table, chart, info, metrics]
        predict_button.click(
            fn=lambda commodity, region: on_predict(
                commodity, region, config=config, store=store, logger=logger,
            ),
            inputs=[commodity_input, region_input],
            outputs=outputs,
            trigger_mode="once",
        )

        commodity_input.change(
            fn=lambda commodity: on_commodity_change(
                commodity, config=config, store=store, initial_banner=initial_banner,
            ),
            inputs=commodity_input,
            outputs=[region_input, fixed_region, limitations, *outputs],
            trigger_mode="always_last",
        )
        region_input.change(
            fn=lambda commodity, region: on_region_change(
                commodity, region, store=store, initial_banner=initial_banner,
            ),
            inputs=[commodity_input, region_input],
            outputs=[limitations, *outputs],
            trigger_mode="always_last",
        )
    return demo


def on_commodity_change(
    commodity: str | None,
    *,
    config: Config,
    store: ModelStore,
    initial_banner: str,
) -> tuple[object, object, str, str, str, pd.DataFrame, None, str, str]:
    regions = store.regions(commodity) if commodity else ()
    selected_region = regions[0] if regions else None
    multiple = len(regions) > 1
    region_update = gr.update(
        choices=_region_choices(regions, config), value=selected_region,
        visible=multiple, interactive=multiple,
    )
    fixed_update = gr.update(
        value=(f"Wilayah: **{_region_label(selected_region, config)}**" if selected_region else ""),
        visible=bool(selected_region) and not multiple,
    )
    limitations = _limitations_for(commodity, selected_region, store)
    return region_update, fixed_update, limitations, *cleared_outputs(initial_banner)


def on_region_change(
    commodity: str | None,
    region: str | None,
    *,
    store: ModelStore,
    initial_banner: str,
) -> tuple[str, str, str, pd.DataFrame, None, str, str]:
    limitations = _limitations_for(commodity, region, store)
    return limitations, *cleared_outputs(initial_banner)


def main() -> None:
    config = load_config()
    logger = setup_logging(config)
    store = scan(cfg=config, logger=logger)
    history_available = _history_is_readable(config)
    if not store.commodities():
        logger.warning("application_startup_no_valid_models")
    if not history_available:
        logger.warning("application_startup_history_unavailable")
    demo = build_app(
        config=config, store=store, history_available=history_available, logger=logger,
    )
    launch = config.app["ui"]["launch"]
    demo.queue(default_concurrency_limit=int(config.app["ui"]["queue"]["default_concurrency_limit"]))
    app_css = (
        f"{presentation.callout_css()}\n"
        ".gradio-container { max-width: 1100px !important; margin: auto; }"
    )
    demo.launch(
        server_name=str(launch["server_name"]),
        server_port=int(launch["server_port"]),
        share=bool(launch["share"]),
        css=app_css,
    )


if __name__ == "__main__":
    main()
