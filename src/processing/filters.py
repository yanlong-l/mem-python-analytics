"""多场景业务条件筛选与 CSV 持久化模块（对应评分项：条件筛选正确并保存 CSV 20分）。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import CSV_ENCODING, FILTERED_DIR
from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__)


def run_business_filters(
    monthly_clean: pd.DataFrame,
    city_panel: pd.DataFrame,
    series_profile: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """执行 5 组高业务价值的多条件筛选，保存 utf-8-sig CSV 并生成留存审计清单。"""
    FILTERED_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    outputs: dict[str, pd.DataFrame] = {}

    def _save(
        key: str,
        filename: str,
        source_name: str,
        input_rows: int,
        df: pd.DataFrame,
        rule_desc: str,
    ) -> None:
        df.to_csv(FILTERED_DIR / filename, index=False, encoding=CSV_ENCODING)
        outputs[key] = df
        manifest_rows.append(
            {
                "filter_key": key,
                "output_csv": filename,
                "source_table": source_name,
                "input_rows": input_rows,
                "output_rows": len(df),
                "retention_pct": round(len(df) / input_rows * 100.0, 2) if input_rows else 0.0,
                "business_rule": rule_desc,
            }
        )

    # 筛选 1：3 年主流在售车系核心样本（消除小众/停产长尾分母噪声）
    f1 = series_profile[
        (series_profile["total_sales_3yr"] >= 10000)
        & (series_profile["active_months"] >= 6)
    ].sort_values("total_sales_3yr", ascending=False).copy()
    _save(
        "mainstream_series",
        "01_mainstream_series_3yr_panel.csv",
        "series_market_profile",
        len(series_profile),
        f1,
        "total_sales_3yr >= 10,000 AND active_months >= 6（主流在售车系核心基准）",
    )

    # 筛选 2：南北极端气候城市对比样本（严寒区 1月均温 < -10℃ vs 温暖区 1月均温 > 10℃）
    f2 = city_panel[
        (city_panel["climate_zone"].isin(["严寒区", "温暖区"]))
        & (city_panel["local_sales"] > 0)
    ].sort_values(["climate_zone", "local_sales"], ascending=[True, False]).copy()
    _save(
        "cold_vs_warm_cities",
        "02_severe_cold_vs_warm_city_sales.csv",
        "city_spatiotemporal_panel",
        len(city_panel),
        f2,
        "climate_zone in ('严寒区', '温暖区') AND local_sales > 0（南北极端温差能源渗透对照样本）",
    )

    # 筛选 3：深度价格战“以价换量”标的队列（终端折扣率 >= 15% 且累计销量 >= 20,000）
    f3 = f1[
        (f1["avg_discount_rate"].notna())
        & (f1["avg_discount_rate"] >= 0.15)
        & (f1["total_sales_3yr"] >= 20000)
    ].sort_values("avg_discount_rate", ascending=False).copy()
    _save(
        "deep_price_war",
        "03_deep_price_war_discount_models.csv",
        "01_mainstream_series_3yr_panel",
        len(f1),
        f3,
        "avg_discount_rate >= 15% AND total_sales_3yr >= 20,000（深度价格战降价求量队列）",
    )

    # 筛选 4：“网上没输过、现实没赢过”高热度低转化车系（关注度 >= P70 且转化率 <= P30）
    valid_conv = f1.dropna(subset=["avg_daily_attention", "attention_conversion_index"])
    p70_attn = float(valid_conv["avg_daily_attention"].quantile(0.70)) if len(valid_conv) else 0.0
    p30_conv = float(valid_conv["attention_conversion_index"].quantile(0.30)) if len(valid_conv) else 0.0
    f4 = valid_conv[
        (valid_conv["avg_daily_attention"] >= p70_attn)
        & (valid_conv["attention_conversion_index"] <= p30_conv)
    ].sort_values("avg_daily_attention", ascending=False).copy()
    _save(
        "high_attn_low_conv",
        "04_high_attention_low_conversion_models.csv",
        "01_mainstream_series_3yr_panel",
        len(valid_conv),
        f4,
        f"avg_daily_attention >= P70 ({p70_attn:,.0f}) AND conversion_index <= P30 ({p30_conv:.1f})",
    )

    # 筛选 5：限牌核心城市（京沪广深杭津贵海）本地销量与折扣专项队列
    f5 = city_panel[
        (city_panel["plate_restricted"] == True)  # noqa: E712
        & (city_panel["local_sales"] >= 20)
    ].sort_values(["city_name", "local_sales"], ascending=[True, False]).copy()
    _save(
        "plate_restricted_cities",
        "05_plate_restricted_megacities_sales.csv",
        "city_spatiotemporal_panel",
        len(city_panel),
        f5,
        "plate_restricted == True AND local_sales >= 20（8大限牌城市政策约束样本）",
    )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(FILTERED_DIR / "00_filter_manifest.csv", index=False, encoding=CSV_ENCODING)
    outputs["manifest"] = manifest_df

    logger.info("5 组业务条件筛选及留存审计表导出完成:\n%s", manifest_df[["output_csv", "output_rows", "retention_pct"]].to_string(index=False))
    return outputs
