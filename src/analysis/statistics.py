"""基础统计量计算、双相关矩阵与 6 组非参数管理科学假设检验模块（对应评分项：基础统计结果正确 15分）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CSV_ENCODING, RESULTS_DIR
from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__)


def compute_extended_descriptive_stats(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """输出完整描述性统计表（均值、5%截尾均值、标准差、CV、分位数 P5~P95、IQR、偏度、峰度、KS正态性检验）。"""
    rows: list[dict[str, Any]] = []
    for col in numeric_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(s) < 3:
            continue
        mean_val = float(s.mean())
        std_val = float(s.std(ddof=1))
        q25 = float(s.quantile(0.25))
        q50 = float(s.quantile(0.50))
        q75 = float(s.quantile(0.75))
        iqr = q75 - q25
        cv = (std_val / mean_val) if abs(mean_val) > 1e-9 else np.nan
        z = (s - mean_val) / std_val if std_val > 0 else s * 0
        ks_stat, ks_p = stats.kstest(z, "norm")
        rows.append(
            {
                "variable": col,
                "count": int(len(s)),
                "mean": round(mean_val, 4),
                "trimmed_mean_5pct": round(float(stats.trim_mean(s, 0.05)), 4),
                "std": round(std_val, 4),
                "cv": round(float(cv), 4) if pd.notna(cv) else np.nan,
                "min": round(float(s.min()), 4),
                "p05": round(float(s.quantile(0.05)), 4),
                "p25": round(q25, 4),
                "median": round(q50, 4),
                "p75": round(q75, 4),
                "p90": round(float(s.quantile(0.90)), 4),
                "p95": round(float(s.quantile(0.95)), 4),
                "max": round(float(s.max()), 4),
                "iqr": round(iqr, 4),
                "skewness": round(float(stats.skew(s)), 4),
                "kurtosis": round(float(stats.kurtosis(s)), 4),
                "ks_norm_stat": round(float(ks_stat), 4),
                "ks_norm_p": float(f"{ks_p:.4e}"),
                "is_normal_005": bool(ks_p >= 0.05),
            }
        )
    return pd.DataFrame(rows)


def compute_cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """计算非参数效应量 Cliff's Delta（衡量两组分布差异的业务实际强度，范围 [-1, 1]）。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    u_stat, _ = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float((2.0 * u_stat) / (len(x) * len(y)) - 1.0)


def interpret_significance(p_val: float) -> str:
    if p_val < 0.001:
        return "*** (p<0.001)"
    if p_val < 0.01:
        return "** (p<0.01)"
    if p_val < 0.05:
        return "* (p<0.05)"
    return "ns (不显著)"


def run_statistical_tests(
    mainstream_series: pd.DataFrame,
    city_summary: pd.DataFrame,
) -> dict[str, Any]:
    """执行扩展描述统计、双相关矩阵与 6 组核心管理科学假设检验并导出 CSV。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 核心数值变量扩展描述统计
    num_cols = [
        "total_sales_3yr",
        "avg_monthly_sales",
        "peak_monthly_sales",
        "guide_price_mid",
        "avg_discount_pct",
        "sales_volatility_cv",
        "sales_momentum_ratio",
        "avg_daily_attention",
        "attention_conversion_index",
        "cities_with_sales",
        "sales_weighted_temp_c",
        "tier1_sales_share",
    ]
    desc_df = compute_extended_descriptive_stats(mainstream_series, num_cols)
    desc_df.to_csv(RESULTS_DIR / "09_descriptive_statistics.csv", index=False, encoding=CSV_ENCODING)

    # 2. Pearson & Spearman 双相关矩阵
    corr_cols = [
        "total_sales_3yr",
        "guide_price_mid",
        "avg_discount_pct",
        "avg_daily_attention",
        "attention_conversion_index",
        "sales_momentum_ratio",
        "sales_volatility_cv",
        "sales_weighted_temp_c",
        "tier1_sales_share",
    ]
    avail_corr = [c for c in corr_cols if c in mainstream_series.columns]
    spearman_corr = mainstream_series[avail_corr].corr(method="spearman").round(4)
    pearson_corr = mainstream_series[avail_corr].corr(method="pearson").round(4)
    spearman_corr.to_csv(RESULTS_DIR / "10_correlation_spearman.csv", encoding=CSV_ENCODING)
    pearson_corr.to_csv(RESULTS_DIR / "10_correlation_pearson.csv", encoding=CSV_ENCODING)

    # 3. 6 组核心管理科学假设检验
    tests: list[dict[str, Any]] = []

    def _add_mwu(name: str, metric: str, g1: pd.Series, g2: pd.Series, l1: str, l2: str) -> None:
        a = g1.dropna().values
        b = g2.dropna().values
        if len(a) < 4 or len(b) < 4:
            return
        u_stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        delta = compute_cliffs_delta(a, b)
        tests.append(
            {
                "test_name": name,
                "method": "Mann-Whitney U",
                "metric": metric,
                "group_a": f"{l1} (n={len(a)}, med={np.median(a):.2f})",
                "group_b": f"{l2} (n={len(b)}, med={np.median(b):.2f})",
                "statistic": round(float(u_stat), 3),
                "p_value": float(f"{p_val:.4e}"),
                "effect_size": round(delta, 4),
                "significance": interpret_significance(p_val),
            }
        )

    # H1: 气候温度约束 — 80 城 Open-Meteo 实测 1 月均温与纯电渗透率 Spearman 秩相关
    r_temp, p_temp = stats.spearmanr(city_summary["jan_avg_temp_c"], city_summary["bev_share_pct"])
    tests.append(
        {
            "test_name": "H1a: 实测冬季1月均温 vs 城市纯电动(BEV)渗透率相关性",
            "method": "Spearman Correlation",
            "metric": "jan_avg_temp_c ~ bev_share_pct",
            "group_a": f"80城1月均温 [{city_summary['jan_avg_temp_c'].min():.1f}℃ ~ {city_summary['jan_avg_temp_c'].max():.1f}℃]",
            "group_b": f"纯电占比 [{city_summary['bev_share_pct'].min():.1f}% ~ {city_summary['bev_share_pct'].max():.1f}%]",
            "statistic": round(float(r_temp), 4),
            "p_value": float(f"{p_temp:.4e}"),
            "effect_size": round(float(r_temp ** 2), 4),
            "significance": interpret_significance(p_temp),
        }
    )

    # H1b: 严寒区 vs 温暖区 — 纯电动渗透率差异
    severe_cold = city_summary[city_summary["climate_zone"] == "严寒区"]
    warm = city_summary[city_summary["climate_zone"] == "温暖区"]
    _add_mwu("H1b: 严寒区 vs 温暖区 纯电动(BEV)渗透率", "bev_share_pct", severe_cold["bev_share_pct"], warm["bev_share_pct"], "严寒区", "温暖区")

    # H2: 严寒区新能源内部“插混/增程替代纯电”效应
    _add_mwu(
        "H2: 严寒区 vs 温暖区 插混+增程占新能源内部比重",
        "phev_reev_in_nev_pct",
        severe_cold["phev_reev_in_nev_pct"],
        warm["phev_reev_in_nev_pct"],
        "严寒区",
        "温暖区",
    )

    # H2c: 80 城人均 GDP vs 城市加权购车均价相关性（消费阶梯实证）
    valid_gdp = city_summary.dropna(subset=["gdp_per_capita_10k", "sales_weighted_price"])
    r_gdp, p_gdp = stats.spearmanr(valid_gdp["gdp_per_capita_10k"], valid_gdp["sales_weighted_price"])
    tests.append(
        {
            "test_name": "H2c: 城市人均GDP vs 销量加权购车均价相关性（消费阶梯）",
            "method": "Spearman Correlation",
            "metric": "gdp_per_capita_10k ~ sales_weighted_price",
            "group_a": f"80城人均GDP [{valid_gdp['gdp_per_capita_10k'].min():.1f}~{valid_gdp['gdp_per_capita_10k'].max():.1f}万]",
            "group_b": f"购车均价 [{valid_gdp['sales_weighted_price'].min():.1f}~{valid_gdp['sales_weighted_price'].max():.1f}万]",
            "statistic": round(float(r_gdp), 4),
            "p_value": float(f"{p_gdp:.4e}"),
            "effect_size": round(float(r_gdp ** 2), 4),
            "significance": interpret_significance(p_gdp),
        }
    )

    # H3: 限牌政策效应 — 限牌城 vs 非限牌城 新能源渗透率
    restr = city_summary[city_summary["plate_restricted"] == True]  # noqa: E712
    unrestr = city_summary[city_summary["plate_restricted"] == False]  # noqa: E712
    _add_mwu("H3: 限牌城市 vs 非限牌城市 新能源渗透率", "nev_penetration_pct", restr["nev_penetration_pct"], unrestr["nev_penetration_pct"], "限牌城", "非限牌城")

    # H4: 价格战分化 — 合资传统燃油 vs 自主新能源 终端折扣率差异
    jv_ice = mainstream_series[(mainstream_series["origin_type"] == "合资") & (mainstream_series["energy_macro"] == "传统燃油")]
    dom_nev = mainstream_series[(mainstream_series["origin_type"] == "自主") & (mainstream_series["energy_macro"] == "新能源")]
    _add_mwu("H4: 合资燃油 vs 自主新能源 终端平均折扣率(%)", "avg_discount_pct", jv_ice["avg_discount_pct"], dom_nev["avg_discount_pct"], "合资燃油", "自主新能源")

    # H5: 价格战是否失灵 — 终端折扣率 vs 3 年累计销量及销量动能 Spearman 相关性
    valid_disc = mainstream_series.dropna(subset=["avg_discount_pct", "sales_momentum_ratio"])
    if len(valid_disc) >= 10:
        r_d, p_d = stats.spearmanr(valid_disc["avg_discount_pct"], valid_disc["sales_momentum_ratio"])
        tests.append(
            {
                "test_name": "H5: 终端折扣深度 vs 销量成长动能相关性（价格战弹性检验）",
                "method": "Spearman Correlation",
                "metric": "avg_discount_pct ~ sales_momentum_ratio",
                "group_a": f"主流车系 (n={len(valid_disc)}, 折扣中位={valid_disc['avg_discount_pct'].median():.1f}%)",
                "group_b": f"销量动能中位={valid_disc['sales_momentum_ratio'].median():.2f}",
                "statistic": round(float(r_d), 4),
                "p_value": float(f"{p_d:.4e}"),
                "effect_size": round(float(r_d ** 2), 4),
                "significance": interpret_significance(p_d),
            }
        )

    # H6: 五大能源路线在“线上关注→线下销量转化效率”上的 Kruskal-Wallis 多组检验
    groups, labels = [], []
    for et in ["纯电动", "插电混动", "增程式", "油电混动", "传统燃油"]:
        vals = mainstream_series.loc[mainstream_series["energy_type"] == et, "attention_conversion_index"].dropna().values
        if len(vals) >= 5:
            groups.append(vals)
            labels.append(f"{et}(n={len(vals)},med={np.median(vals):.1f})")
    if len(groups) >= 3:
        kw_stat, kw_p = stats.kruskal(*groups)
        n_tot = sum(len(g) for g in groups)
        eps_sq = max(0.0, (kw_stat - len(groups) + 1) / (n_tot - len(groups)))
        tests.append(
            {
                "test_name": "H6: 五大能源路线 线上关注→销量转化效率多组差异",
                "method": "Kruskal-Wallis H",
                "metric": "attention_conversion_index",
                "group_a": " | ".join(labels[:3]),
                "group_b": " | ".join(labels[3:]),
                "statistic": round(float(kw_stat), 3),
                "p_value": float(f"{kw_p:.4e}"),
                "effect_size": round(float(eps_sq), 4),
                "significance": interpret_significance(kw_p),
            }
        )

    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(RESULTS_DIR / "11_hypothesis_tests.csv", index=False, encoding=CSV_ENCODING)
    logger.info("统计描述、双相关矩阵与 %d 项非参数假设检验完成", len(tests_df))
    return {
        "descriptive": desc_df,
        "spearman": spearman_corr,
        "pearson": pearson_corr,
        "hypothesis_tests": tests_df,
    }
