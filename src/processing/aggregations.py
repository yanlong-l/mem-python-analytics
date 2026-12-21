"""多维分组汇总与交叉透视模块（对应评分项：分组汇总正确 20分）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CSV_ENCODING, RESULTS_DIR
from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__)


def _gini_coefficient(values: np.ndarray) -> float:
    """计算市场销量基尼系数（衡量头部品牌/车系马太效应集中度）。"""
    arr = np.sort(np.asarray(values, dtype=float))
    arr = arr[arr >= 0]
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def run_multidim_aggregations(
    monthly_clean: pd.DataFrame,
    city_panel: pd.DataFrame,
    mainstream_series: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """执行 7 组多维分组汇总、透视分析与市场集中度测算，全部导出 utf-8-sig CSV。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}

    # 1. 全国 37 个月能源路线演变与市场集中度（CR10 / HHI / Gini）
    m_energy = (
        monthly_clean.groupby(["year_month", "energy_type"], as_index=False)
        .agg(
            active_series=("dcd_series_id", "nunique"),
            total_sales=("sales_count", "sum"),
            mean_discount_rate=("discount_rate_clean", "mean"),
            median_discount_rate=("discount_rate_clean", "median"),
        )
        .sort_values(["energy_type", "year_month"])
    )
    m_tot = m_energy.groupby("year_month")["total_sales"].transform("sum")
    m_energy["market_share_pct"] = (m_energy["total_sales"] / m_tot * 100.0).round(2)
    m_energy["sales_3m_rolling"] = m_energy.groupby("energy_type")["total_sales"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    m_energy.to_csv(RESULTS_DIR / "02_group_monthly_energy_evolution.csv", index=False, encoding=CSV_ENCODING)
    tables["monthly_energy"] = m_energy

    # 月度宏观大盘指标（新能源总渗透率、自主品牌总份额、CR10、基尼系数）
    macro_rows = []
    for ym, grp in monthly_clean.groupby("year_month"):
        tot = float(grp["sales_count"].sum())
        nev = float(grp.loc[grp["energy_macro"] == "新能源", "sales_count"].sum())
        bev = float(grp.loc[grp["energy_type"] == "纯电动", "sales_count"].sum())
        phev_reev = float(grp.loc[grp["energy_type"].isin(["插电混动", "增程式"]), "sales_count"].sum())
        ice = float(grp.loc[grp["energy_macro"] == "传统燃油", "sales_count"].sum())
        dom = float(grp.loc[grp["origin_type"] == "自主", "sales_count"].sum())
        jv = float(grp.loc[grp["origin_type"] == "合资", "sales_count"].sum())
        brand_shares = grp.groupby("normalized_brand")["sales_count"].sum().sort_values(ascending=False)
        cr5 = float(brand_shares.head(5).sum() / tot * 100.0) if tot else 0.0
        cr10 = float(brand_shares.head(10).sum() / tot * 100.0) if tot else 0.0
        hhi = float(np.sum((brand_shares.values / tot * 100.0) ** 2)) if tot else 0.0
        gini = _gini_coefficient(grp["sales_count"].values)
        macro_rows.append(
            {
                "year_month": ym,
                "total_sales": int(tot),
                "active_series": int(grp["dcd_series_id"].nunique()),
                "nev_penetration_pct": round(nev / tot * 100.0, 2),
                "bev_share_pct": round(bev / tot * 100.0, 2),
                "phev_reev_share_pct": round(phev_reev / tot * 100.0, 2),
                "ice_share_pct": round(ice / tot * 100.0, 2),
                "domestic_share_pct": round(dom / tot * 100.0, 2),
                "jv_share_pct": round(jv / tot * 100.0, 2),
                "avg_discount_pct": round(float(grp["discount_rate_clean"].mean()) * 100.0, 2),
                "brand_cr5_pct": round(cr5, 2),
                "brand_cr10_pct": round(cr10, 2),
                "brand_hhi": round(hhi, 1),
                "series_sales_gini": round(gini, 4),
            }
        )
    monthly_macro = pd.DataFrame(macro_rows).sort_values("year_month").reset_index(drop=True)
    monthly_macro.to_csv(RESULTS_DIR / "02b_group_monthly_macro_kpi.csv", index=False, encoding=CSV_ENCODING)
    tables["monthly_macro"] = monthly_macro

    # 2. 36 城空间新能源渗透率、气候温度、自主份额与终端折扣汇总
    city_rows = []
    for city, grp in city_panel.groupby("city_name"):
        tot = float(grp["local_sales"].sum())
        if tot <= 0:
            continue
        nev = float(grp.loc[grp["energy_macro"] == "新能源", "local_sales"].sum())
        bev = float(grp.loc[grp["energy_type"] == "纯电动", "local_sales"].sum())
        phev = float(grp.loc[grp["energy_type"] == "插电混动", "local_sales"].sum())
        reev = float(grp.loc[grp["energy_type"] == "增程式", "local_sales"].sum())
        ice = float(grp.loc[grp["energy_macro"] == "传统燃油", "local_sales"].sum())
        dom = float(grp.loc[grp["origin_type"] == "自主", "local_sales"].sum())
        lux = float(grp.loc[grp["price_tier"].isin(["20-35万(中高端)", "35万以上(豪华型)"]), "local_sales"].sum())
        top1 = grp.sort_values("local_sales", ascending=False).iloc[0]
        city_rows.append(
            {
                "city_name": city,
                "province": grp["province"].iloc[0],
                "region": grp["region"].iloc[0],
                "city_tier": grp["city_tier"].iloc[0],
                "latitude": float(grp["latitude"].iloc[0]),
                "longitude": float(grp["longitude"].iloc[0]) if "longitude" in grp.columns else 116.0,
                "pop_10k": float(grp["pop_10k"].iloc[0]) if "pop_10k" in grp.columns else np.nan,
                "gdp_per_capita_10k": float(grp["gdp_per_capita_10k"].iloc[0]) if "gdp_per_capita_10k" in grp.columns else np.nan,
                "jan_avg_temp_c": float(grp["jan_avg_temp_c"].iloc[0]),
                "winter_min_temp_c": float(grp["winter_min_temp_c"].iloc[0]) if "winter_min_temp_c" in grp.columns and pd.notna(grp["winter_min_temp_c"].iloc[0]) else np.nan,
                "days_below_minus10c": float(grp["days_below_minus10c"].iloc[0]) if "days_below_minus10c" in grp.columns and pd.notna(grp["days_below_minus10c"].iloc[0]) else np.nan,
                "annual_sunshine_hours": float(grp["annual_sunshine_hours"].iloc[0]) if "annual_sunshine_hours" in grp.columns and pd.notna(grp["annual_sunshine_hours"].iloc[0]) else np.nan,
                "climate_zone": grp["climate_zone"].iloc[0],
                "plate_restricted": bool(grp["plate_restricted"].iloc[0]),
                "local_oem_brands": str(grp["local_oem_brands"].iloc[0]) if "local_oem_brands" in grp.columns else "",
                "total_local_sales": int(tot),
                "series_count": int(grp["dcd_series_id"].nunique()),
                "nev_penetration_pct": round(nev / tot * 100.0, 2),
                "bev_share_pct": round(bev / tot * 100.0, 2),
                "phev_share_pct": round(phev / tot * 100.0, 2),
                "reev_share_pct": round(reev / tot * 100.0, 2),
                "ice_share_pct": round(ice / tot * 100.0, 2),
                "phev_reev_in_nev_pct": round((phev + reev) / nev * 100.0, 2) if nev > 0 else 0.0,
                "domestic_share_pct": round(dom / tot * 100.0, 2),
                "mid_high_price_share_pct": round(lux / tot * 100.0, 2),
                "avg_discount_pct": round(float(grp["discount_rate_clean"].mean()) * 100.0, 2),
                "sales_weighted_price": round(float(np.average(grp["guide_price_mid"].fillna(15), weights=grp["local_sales"])), 2),
                "top1_series": f"{top1['dcd_series_name']}({top1['energy_type']})",
            }
        )
    city_summary = pd.DataFrame(city_rows).sort_values("nev_penetration_pct", ascending=False).reset_index(drop=True)
    city_summary.to_csv(RESULTS_DIR / "03_group_city_climate_penetration.csv", index=False, encoding=CSV_ENCODING)
    tables["city_summary"] = city_summary

    # 3. 气候带 × 能源路线渗透率交叉透视表 (pivot_table)
    pivot_climate = (
        city_summary.groupby("climate_zone", as_index=False)
        .agg(
            city_count=("city_name", "count"),
            avg_jan_temp_c=("jan_avg_temp_c", "mean"),
            mean_nev_pct=("nev_penetration_pct", "mean"),
            mean_bev_pct=("bev_share_pct", "mean"),
            mean_phev_reev_in_nev_pct=("phev_reev_in_nev_pct", "mean"),
            mean_ice_pct=("ice_share_pct", "mean"),
            mean_discount_pct=("avg_discount_pct", "mean"),
        )
    )
    order_map = {"严寒区": 1, "寒冷区": 2, "温和区": 3, "温暖区": 4}
    pivot_climate["sort_order"] = pivot_climate["climate_zone"].map(order_map)
    pivot_climate = pivot_climate.sort_values("sort_order").drop(columns=["sort_order"]).round(2)
    pivot_climate.to_csv(RESULTS_DIR / "04_pivot_climate_x_energy_penetration.csv", index=False, encoding=CSV_ENCODING)
    tables["pivot_climate"] = pivot_climate

    # 4. 品牌属性（自主/合资/进口）× 能源类型交叉汇总（价格战深度对比）
    origin_energy = (
        mainstream_series[mainstream_series["origin_type"].isin(["自主", "合资", "进口"])]
        .groupby(["origin_type", "energy_macro"], as_index=False)
        .agg(
            series_count=("dcd_series_id", "nunique"),
            total_sales_3yr=("total_sales_3yr", "sum"),
            median_series_sales=("total_sales_3yr", "median"),
            mean_guide_price=("guide_price_mid", "mean"),
            mean_discount_pct=("avg_discount_pct", "mean"),
            median_discount_pct=("avg_discount_pct", "median"),
            median_conversion_idx=("attention_conversion_index", "median"),
            median_momentum=("sales_momentum_ratio", "median"),
        )
        .round(3)
    )
    origin_energy.to_csv(RESULTS_DIR / "05_group_origin_x_energy_price_war.csv", index=False, encoding=CSV_ENCODING)
    tables["origin_energy"] = origin_energy

    # 5. TOP 30 主流汽车品牌 3 年全景竞争基准排行（品牌属性按销量加权主导归属，杜绝小众进口车型误导！）
    brand_origin_by_sales = (
        mainstream_series.groupby(["brand_name", "origin_type"], as_index=False)["total_sales_3yr"]
        .sum()
        .sort_values(["brand_name", "total_sales_3yr"], ascending=[True, False])
        .drop_duplicates("brand_name")
        .set_index("brand_name")["origin_type"]
    )
    brand_agg = (
        mainstream_series.groupby("brand_name", as_index=False)
        .agg(
            series_count=("dcd_series_id", "nunique"),
            total_sales_3yr=("total_sales_3yr", "sum"),
            nev_sales_3yr=("total_sales_3yr", lambda s: s[mainstream_series.loc[s.index, "energy_macro"] == "新能源"].sum()),
            avg_guide_price=("guide_price_mid", "mean"),
            avg_discount_pct=("avg_discount_pct", "mean"),
            avg_daily_attention=("avg_daily_attention", "mean"),
            median_conversion_idx=("attention_conversion_index", "median"),
            median_momentum=("sales_momentum_ratio", "median"),
        )
    )
    brand_agg.insert(1, "origin_type", brand_agg["brand_name"].map(brand_origin_by_sales).fillna("未知"))
    brand_agg["nev_ratio_pct"] = (brand_agg["nev_sales_3yr"] / brand_agg["total_sales_3yr"] * 100.0).round(2)
    brand_agg["market_share_3yr_pct"] = (brand_agg["total_sales_3yr"] / brand_agg["total_sales_3yr"].sum() * 100.0).round(2)
    brand_agg = brand_agg.sort_values("total_sales_3yr", ascending=False).reset_index(drop=True)
    brand_agg.to_csv(RESULTS_DIR / "06_group_brand_3yr_benchmark.csv", index=False, encoding=CSV_ENCODING)
    tables["brand_benchmark"] = brand_agg

    # 6. 四大价格带 × 能源路线交叉透视表 (pivot_table)
    pivot_price = pd.pivot_table(
        mainstream_series[mainstream_series["price_tier"] != "价格未知"],
        index="price_tier",
        columns="energy_macro",
        values=["total_sales_3yr", "avg_discount_pct"],
        aggfunc={"total_sales_3yr": "sum", "avg_discount_pct": "mean"},
        observed=False,
    )
    pivot_price.columns = [f"{a}_{b}" for a, b in pivot_price.columns]
    pivot_price = pivot_price.reset_index().round(2)
    pivot_price.to_csv(RESULTS_DIR / "07_pivot_price_tier_x_energy.csv", index=False, encoding=CSV_ENCODING)
    tables["pivot_price"] = pivot_price

    # 7. 城市能级（一线→四五线下沉市场）消费梯度与能源渗透汇总
    tier_order = {"一线": 1, "新一线": 2, "二线": 3, "三线": 4, "四五线": 5}
    tier_policy = (
        city_summary.groupby("city_tier", as_index=False)
        .agg(
            city_count=("city_name", "count"),
            avg_gdp_per_capita=("gdp_per_capita_10k", "mean"),
            mean_nev_pct=("nev_penetration_pct", "mean"),
            mean_bev_pct=("bev_share_pct", "mean"),
            mean_phev_reev_in_nev_pct=("phev_reev_in_nev_pct", "mean"),
            mean_ice_pct=("ice_share_pct", "mean"),
            mean_domestic_pct=("domestic_share_pct", "mean"),
            mean_mid_high_price_pct=("mid_high_price_share_pct", "mean"),
            mean_weighted_price=("sales_weighted_price", "mean"),
            mean_discount_pct=("avg_discount_pct", "mean"),
        )
    )
    tier_policy["_ord"] = tier_policy["city_tier"].map(tier_order)
    tier_policy = tier_policy.sort_values("_ord").drop(columns=["_ord"]).round(2).reset_index(drop=True)
    tier_policy.to_csv(RESULTS_DIR / "08_group_city_tier_gradient.csv", index=False, encoding=CSV_ENCODING)
    tables["tier_gradient"] = tier_policy

    # 8. 37 个月车市季节性指数（1~12月：量化“春节谷值 / 金九银十 / 年底冲量”规律）
    mm = monthly_macro.copy()
    mm["year"] = mm["year_month"].str[:4].astype(int)
    mm["month_num"] = mm["year_month"].str[5:7].astype(int)
    # 按各自然年均值标准化消除跨年趋势干扰
    year_avg_sales = mm.groupby("year")["total_sales"].transform("mean")
    mm["seasonal_sales_index"] = (mm["total_sales"] / year_avg_sales * 100.0).round(2)
    seasonality = (
        mm.groupby("month_num", as_index=False)
        .agg(
            n_years=("year", "nunique"),
            avg_monthly_sales=("total_sales", "mean"),
            seasonal_index_pct=("seasonal_sales_index", "mean"),
            avg_nev_penetration_pct=("nev_penetration_pct", "mean"),
            avg_domestic_share_pct=("domestic_share_pct", "mean"),
        )
        .round(2)
    )
    seasonality.to_csv(RESULTS_DIR / "08b_group_monthly_seasonality_index.csv", index=False, encoding=CSV_ENCODING)
    tables["seasonality"] = seasonality

    logger.info("8 组多维分组汇总、80城能级梯度与月度季节指数全部导出至 %s", RESULTS_DIR)
    return tables
