"""导出精简高速 Web JSON 数据包，供 Cloudflare Worker + R2 驱动 python-data-analytics.yanlong.org。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CSV_ENCODING, DEFAULT_DB_PATH, FILTERED_DIR, PROCESSED_DIR, PUB_FIG_DIR, RESULTS_DIR

WEB_DATA_DIR = PROJECT_ROOT / "web" / "data"


def _clean_records(df: pd.DataFrame) -> list[dict]:
    """将 DataFrame 转为标准 JSON 列表（NaN/Inf 统一转为 None，确保严格合法 JSON）。"""
    clean = df.replace([np.inf, -np.inf], np.nan)
    return json.loads(clean.to_json(orient="records", force_ascii=False))


def main() -> int:
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    overview = json.loads((RESULTS_DIR / "01_data_profile_overview.json").read_text(encoding="utf-8"))
    ols = json.loads((RESULTS_DIR / "12_city_ev_ols_regression.json").read_text(encoding="utf-8"))
    model_meta = json.loads((RESULTS_DIR / "14_modeling_metadata.json").read_text(encoding="utf-8"))
    hb_sum = json.loads((RESULTS_DIR / "15_home_bias_summary.json").read_text(encoding="utf-8"))

    monthly_macro = pd.read_csv(RESULTS_DIR / "02b_group_monthly_macro_kpi.csv", encoding=CSV_ENCODING)
    monthly_energy = pd.read_csv(RESULTS_DIR / "02_group_monthly_energy_evolution.csv", encoding=CSV_ENCODING)
    city_summary = pd.read_csv(RESULTS_DIR / "03_group_city_climate_penetration.csv", encoding=CSV_ENCODING)
    pivot_climate = pd.read_csv(RESULTS_DIR / "04_pivot_climate_x_energy_penetration.csv", encoding=CSV_ENCODING)
    origin_energy = pd.read_csv(RESULTS_DIR / "05_group_origin_x_energy_price_war.csv", encoding=CSV_ENCODING)
    brand_bm = pd.read_csv(RESULTS_DIR / "06_group_brand_3yr_benchmark.csv", encoding=CSV_ENCODING)
    tier_grad = pd.read_csv(RESULTS_DIR / "08_group_city_tier_gradient.csv", encoding=CSV_ENCODING)
    seasonality = pd.read_csv(RESULTS_DIR / "08b_group_monthly_seasonality_index.csv", encoding=CSV_ENCODING)
    hyp_tests = pd.read_csv(RESULTS_DIR / "11_hypothesis_tests.csv", encoding=CSV_ENCODING)
    scored = pd.read_csv(RESULTS_DIR / "13_series_scorecard_and_clusters.csv", encoding=CSV_ENCODING)
    home_bias = pd.read_csv(RESULTS_DIR / "15_home_bias_oem_effect.csv", encoding=CSV_ENCODING)
    manifest = pd.read_csv(FILTERED_DIR / "00_filter_manifest.csv", encoding=CSV_ENCODING)
    high_attn = pd.read_csv(FILTERED_DIR / "04_high_attention_low_conversion_models.csv", encoding=CSV_ENCODING)

    # 1. 核心总览数据包 dashboard.json (~280 KB，首屏秒开！)
    series_cols = [
        "dcd_series_id", "brand_name", "series_name", "origin_type", "body_group", "energy_type",
        "energy_macro", "price_tier", "guide_price_mid", "active_months", "total_sales_3yr",
        "avg_monthly_sales", "avg_discount_pct", "avg_daily_attention", "attention_conversion_index",
        "cities_with_sales", "competitiveness_score", "competitiveness_grade", "cluster_label",
        "pca_1", "pca_2",
    ]
    series_lite = scored[[c for c in series_cols if c in scored.columns]].copy()
    for col in ("guide_price_mid", "avg_monthly_sales", "avg_discount_pct", "avg_daily_attention", "attention_conversion_index", "competitiveness_score"):
        if col in series_lite.columns:
            series_lite[col] = pd.to_numeric(series_lite[col], errors="coerce").round(2)

    # 2. 80 城每城 Top 12 热销车系紧凑字典
    city_panel = pd.read_parquet(PROCESSED_DIR / "city_spatiotemporal_panel.parquet")
    city_top_map: dict[str, list[dict]] = {}
    for city, grp in city_panel.groupby("city_name"):
        top = grp.sort_values("local_sales", ascending=False).head(12)[
            ["city_rank", "dcd_brand_name", "dcd_series_name", "energy_type", "local_sales", "guide_min_price", "dealer_min_price", "discount_pct", "daily_attention"]
        ]
        city_top_map[str(city)] = _clean_records(top)

    # 3. 518 款主流车系 37 个月月度销量精简时序字典（按 dcd_series_id 索引，点击即出走势图！）
    monthly_clean = pd.read_parquet(PROCESSED_DIR / "monthly_sales_cleaned.parquet")
    main_ids = set(series_lite["dcd_series_id"].astype(int).tolist())
    m_sub = monthly_clean[monthly_clean["dcd_series_id"].isin(main_ids)].sort_values(["dcd_series_id", "year_month"])
    series_ts_map: dict[str, list[list]] = {}
    for sid, grp in m_sub.groupby("dcd_series_id"):
        series_ts_map[str(int(sid))] = [
            [str(ym), int(cnt)] for ym, cnt in zip(grp["year_month"], grp["sales_count"])
        ]

    # 4. 可供 R2 下载的数据集元信息清单（将 44MB SQLite 压缩为 zip 方便老师秒下）
    import zipfile

    db_zip_path = WEB_DATA_DIR / "auto_quality.db.zip"
    if DEFAULT_DB_PATH.exists():
        with zipfile.ZipFile(db_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.write(DEFAULT_DB_PATH, arcname="auto_quality.db")

    r2_downloads = []
    download_candidates = [
        ("datasets/auto_quality.db.zip", db_zip_path, "完整 SQLite + Peewee ORM 11 表关系数据库压缩包（181,414 行）"),
        ("datasets/monthly_sales_cleaned.csv", PROCESSED_DIR / "monthly_sales_cleaned.csv", "37 个月全国车系月度销量清洗面板 CSV（19,802 行）"),
        ("datasets/city_spatiotemporal_panel.csv", PROCESSED_DIR / "city_spatiotemporal_panel.csv", "80 城本地销量、终端折扣与关注度时空面板 CSV（16,152 行）"),
        ("datasets/series_market_profile.csv", PROCESSED_DIR / "series_market_profile.csv", "792 款车系 3 年全景市场画像 CSV"),
        ("datasets/01_mainstream_series_3yr_panel.csv", FILTERED_DIR / "01_mainstream_series_3yr_panel.csv", "筛选队列 1：518 款主流在售车系面板 CSV"),
        ("datasets/03_deep_price_war_discount_models.csv", FILTERED_DIR / "03_deep_price_war_discount_models.csv", "筛选队列 3：112 款深度价格战（≥15%折扣）标的 CSV"),
        ("datasets/15_home_bias_oem_effect.csv", RESULTS_DIR / "15_home_bias_oem_effect.csv", "40 个本土车企制造基地“主场溢价倍数”实证结果 CSV"),
        ("datasets/top100_manual_audit_sheet.xlsx", PROJECT_ROOT / "team_work" / "data_audit" / "top100_manual_audit_sheet.xlsx", "Top 100 热门车型与 80 城人工抽样审计台账 Excel"),
    ]
    for r2_key, fpath, desc in download_candidates:
        if fpath.exists():
            size_kb = round(fpath.stat().st_size / 1024.0, 1)
            r2_downloads.append(
                {
                    "key": r2_key,
                    "filename": fpath.name,
                    "description": desc,
                    "size_label": f"{size_kb/1024:.2f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB",
                }
            )

    pub_figures = sorted([p.name for p in PUB_FIG_DIR.glob("*.png")])

    dashboard_bundle = {
        "overview": overview,
        "monthly_macro": _clean_records(monthly_macro),
        "monthly_energy": _clean_records(monthly_energy),
        "city_summary": _clean_records(city_summary),
        "pivot_climate": _clean_records(pivot_climate),
        "origin_energy": _clean_records(origin_energy),
        "brand_benchmark": _clean_records(brand_bm.head(30)),
        "tier_gradient": _clean_records(tier_grad),
        "seasonality": _clean_records(seasonality),
        "hypothesis_tests": _clean_records(hyp_tests),
        "ols": ols,
        "model_meta": model_meta,
        "home_bias_summary": hb_sum,
        "home_bias": _clean_records(home_bias),
        "filter_manifest": _clean_records(manifest),
        "high_attn_low_conv": _clean_records(high_attn),
        "series": _clean_records(series_lite),
        "pub_figures": pub_figures,
        "r2_downloads": r2_downloads,
    }

    (WEB_DATA_DIR / "dashboard.json").write_text(json.dumps(dashboard_bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (WEB_DATA_DIR / "city_top.json").write_text(json.dumps(city_top_map, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (WEB_DATA_DIR / "series_ts.json").write_text(json.dumps(series_ts_map, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    for p in sorted(WEB_DATA_DIR.glob("*.json")):
        print(f"Exported {p.name:18s}: {p.stat().st_size/1024:7.1f} KB")
    print(f"R2 downloadable artifacts prepared: {len(r2_downloads)} files + {len(pub_figures)} publication figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
