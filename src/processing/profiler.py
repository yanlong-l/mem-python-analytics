"""数据读取与基础信息体检模块（对应评分项：数据读取和基础信息输出 10分）。"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src.config import CSV_ENCODING, RESULTS_DIR
from src.db.repository import AutoQualityRepository
from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__)


def profile_dataframe(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """对任意 DataFrame 输出列级数据质量体检表（类型、缺失率、唯一值基数、示例值）。"""
    rows: list[dict[str, Any]] = []
    n_rows = len(df)
    for col in df.columns:
        series = df[col]
        missing_cnt = int(series.isna().sum())
        non_null_cnt = n_rows - missing_cnt
        missing_pct = round((missing_cnt / n_rows) * 100, 2) if n_rows else 0.0
        nunique = int(series.nunique(dropna=True))
        samples = [str(x)[:36] for x in series.dropna().head(3).tolist()]
        rows.append(
            {
                "table_name": table_name,
                "column_name": col,
                "dtype": str(series.dtype),
                "total_rows": n_rows,
                "non_null_count": non_null_cnt,
                "missing_count": missing_cnt,
                "missing_pct": missing_pct,
                "nunique": nunique,
                "sample_values": " | ".join(samples),
            }
        )
    return pd.DataFrame(rows)


def run_data_profiling(
    monthly_sales_df: pd.DataFrame,
    city_sales_df: pd.DataFrame,
    city_attn_df: pd.DataFrame,
) -> dict[str, Any]:
    """执行全库表基础信息输出与跨源数据质量体检，并保存结果至 data/results/。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table_counts = AutoQualityRepository.get_table_counts()

    col_profile = pd.concat(
        [
            profile_dataframe(monthly_sales_df, "monthly_sales"),
            profile_dataframe(city_sales_df, "city_sales"),
            profile_dataframe(city_attn_df, "city_attentions"),
        ],
        ignore_index=True,
    )
    col_profile.to_csv(RESULTS_DIR / "01_data_profile_columns.csv", index=False, encoding=CSV_ENCODING)

    sales_total_vol = int(monthly_sales_df["sales_count"].sum()) if len(monthly_sales_df) else 0
    matched_mask = monthly_sales_df["series_id"].notna() if len(monthly_sales_df) else pd.Series(dtype=bool)
    matched_vol = int(monthly_sales_df.loc[matched_mask, "sales_count"].sum()) if len(monthly_sales_df) else 0

    overview: dict[str, Any] = {
        "orm_table_counts": table_counts,
        "total_fact_records": int(
            len(monthly_sales_df) + len(city_sales_df) + len(city_attn_df) + table_counts.get("city_climate_daily", 0)
        ),
        "city_climate_daily_rows": int(table_counts.get("city_climate_daily", 0)),
        "monthly_sales": {
            "rows": int(len(monthly_sales_df)),
            "cols": int(monthly_sales_df.shape[1]),
            "memory_mb": round(float(monthly_sales_df.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
            "month_min": str(monthly_sales_df["year_month"].min()) if len(monthly_sales_df) else None,
            "month_max": str(monthly_sales_df["year_month"].max()) if len(monthly_sales_df) else None,
            "unique_months": int(monthly_sales_df["year_month"].nunique()) if len(monthly_sales_df) else 0,
            "unique_series": int(monthly_sales_df["dcd_series_id"].nunique()) if len(monthly_sales_df) else 0,
            "unique_brands": int(monthly_sales_df["normalized_brand"].nunique()) if len(monthly_sales_df) else 0,
            "total_sales_volume": sales_total_vol,
            "series_fk_match_rate_pct": round(float(matched_mask.mean()) * 100, 2) if len(monthly_sales_df) else 0.0,
            "volume_match_rate_pct": round(matched_vol / sales_total_vol * 100, 2) if sales_total_vol else 0.0,
        },
        "city_sales": {
            "rows": int(len(city_sales_df)),
            "cols": int(city_sales_df.shape[1]),
            "unique_cities": int(city_sales_df["city_name"].nunique()) if len(city_sales_df) else 0,
            "unique_series": int(city_sales_df["dcd_series_id"].nunique()) if len(city_sales_df) else 0,
            "total_local_sales": int(city_sales_df["local_sales"].sum()) if len(city_sales_df) else 0,
        },
        "city_attentions": {
            "rows": int(len(city_attn_df)),
            "cols": int(city_attn_df.shape[1]),
            "unique_cities": int(city_attn_df["city_name"].nunique()) if len(city_attn_df) else 0,
            "unique_series": int(city_attn_df["dcd_series_id"].nunique()) if len(city_attn_df) else 0,
        },
    }

    (RESULTS_DIR / "01_data_profile_overview.json").write_text(
        json.dumps(overview, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "数据体检完成 | 全国月销量=%d行(%d个月) | 36城销量=%d行 | 36城关注度=%d行 | 合计事实表=%d行",
        overview["monthly_sales"]["rows"],
        overview["monthly_sales"]["unique_months"],
        overview["city_sales"]["rows"],
        overview["city_attentions"]["rows"],
        overview["total_fact_records"],
    )
    return overview
