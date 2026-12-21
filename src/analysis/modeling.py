"""实用高价值管理科学建模模块：
1. 80 城“气候 + 经济(人均GDP) + 限牌政策”清晰多元回归（OLS）
2. 80 城中国车企“本土制造主场溢价效应（Home-Bias）”量化实证
3. 均衡可解释的 K-Means(k=4) 四象限竞争矩阵与 0~100 综合竞争力评分卡
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import CSV_ENCODING, RESULTS_DIR
from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__)


def fit_city_ev_penetration_ols(city_summary: pd.DataFrame) -> dict[str, Any]:
    """基于 80 城全能级数据与 Open-Meteo 实测气温，构建 4 组直观可解释的多元线性回归模型。"""
    df = city_summary.copy()
    tier_score_map = {"一线": 5.0, "新一线": 4.0, "二线": 3.0, "三线": 2.0, "四五线": 1.0}
    df["tier_score"] = df["city_tier"].map(tier_score_map).fillna(2.0)
    df["plate_flag"] = df["plate_restricted"].astype(float)
    df["gdp_pc"] = pd.to_numeric(df["gdp_per_capita_10k"], errors="coerce").fillna(df["gdp_per_capita_10k"].median())

    specs = [
        ("bev_share_pct", "城市纯电动(BEV)渗透率(%)", ["jan_avg_temp_c", "gdp_pc", "plate_flag"]),
        ("phev_reev_in_nev_pct", "新能源内部插混+增程占比(%)", ["jan_avg_temp_c", "gdp_pc", "plate_flag"]),
        ("sales_weighted_price", "城市销量加权购车均价(万元)", ["gdp_pc", "tier_score", "plate_flag"]),
        ("nev_penetration_pct", "城市新能源总渗透率(%)", ["jan_avg_temp_c", "gdp_pc", "plate_flag"]),
    ]

    results: dict[str, Any] = {}
    for target_col, target_label, feat_cols in specs:
        sub = df[[target_col] + feat_cols].dropna()
        y = sub[target_col].values.astype(float)
        X_names = ["intercept"] + feat_cols
        X = np.column_stack([np.ones(len(sub))] + [sub[c].values.astype(float) for c in feat_cols])

        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
        resid = y - y_hat
        n, p = X.shape
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p)

        mse = ss_res / (n - p)
        cov_beta = mse * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov_beta))
        t_vals = beta / se
        p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=n - p))

        results[target_col] = {
            "target_label": target_label,
            "n_cities": int(n),
            "r2": round(r2, 4),
            "adj_r2": round(adj_r2, 4),
            "coefficients": [
                {
                    "feature": fname,
                    "coef": round(float(b), 4),
                    "std_err": round(float(s), 4),
                    "t_stat": round(float(t), 3),
                    "p_value": float(f"{pv:.4e}"),
                }
                for fname, b, s, t, pv in zip(X_names, beta, se, t_vals, p_vals)
            ],
        }

    (RESULTS_DIR / "12_city_ev_ols_regression.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "80城多元回归完成 | BEV R2=%.3f | 插混替代 R2=%.3f | 购车均价阶梯 R2=%.3f",
        results["bev_share_pct"]["r2"],
        results["phev_reev_in_nev_pct"]["r2"],
        results["sales_weighted_price"]["r2"],
    )
    return results


def analyze_home_bias_effect(city_panel: pd.DataFrame, city_summary: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """量化实证中国汽车消费“本土制造主场溢价效应（Home-Bias Effect）”。

    方法：计算每个主流品牌在【本土制造/总部基地城市】vs【全国其他非基地城市】的市占率均值，
    测算主场溢价倍数（Home Share / Away Share）与 Wilcoxon 配对检验显著性。
    """
    # 1. 计算每个城市内各品牌的真实本地市占率 (%)
    brand_city = (
        city_panel.groupby(["city_name", "normalized_brand"], as_index=False)["local_sales"]
        .sum()
    )
    city_tot = city_panel.groupby("city_name")["local_sales"].sum().rename("city_total_sales")
    brand_city = brand_city.merge(city_tot, on="city_name", how="left")
    brand_city["brand_city_share_pct"] = brand_city["local_sales"] / brand_city["city_total_sales"] * 100.0

    # 2. 解析 80 城本土制造基地映射表: brand -> set(home_cities)
    brand_homes: dict[str, set[str]] = {}
    for _, row in city_summary.iterrows():
        cname = str(row["city_name"])
        raw_oems = str(row.get("local_oem_brands") or "")
        for b in [x.strip() for x in raw_oems.split(",") if x.strip()]:
            brand_homes.setdefault(b, set()).add(cname)

    # 3. 逐品牌对比“主场城市均份额 vs 非主场城市均份额”
    all_cities = set(city_summary["city_name"].tolist())
    rows: list[dict[str, Any]] = []
    for brand, home_cities in brand_homes.items():
        sub = brand_city[brand_city["normalized_brand"] == brand]
        if len(sub) < 15:
            continue
        # 补全在其余城市为 0 份额（防止仅看上榜城市高估非主场份额）
        share_map = dict(zip(sub["city_name"], sub["brand_city_share_pct"]))
        home_shares = [share_map.get(c, 0.0) for c in home_cities if c in all_cities]
        away_cities = all_cities - home_cities
        away_shares = [share_map.get(c, 0.0) for c in away_cities]

        home_avg = float(np.mean(home_shares)) if home_shares else 0.0
        away_avg = float(np.mean(away_shares)) if away_shares else 0.0
        if away_avg < 0.15:
            continue

        # 找出该品牌份额最高的主场代表城
        best_home_city = max(home_cities, key=lambda c: share_map.get(c, 0.0))
        best_home_share = share_map.get(best_home_city, 0.0)
        multiplier = home_avg / away_avg if away_avg > 0 else np.nan
        rows.append(
            {
                "brand_name": brand,
                "home_city_count": len(home_shares),
                "home_cities": "、".join(sorted(home_cities)),
                "top_home_city": best_home_city,
                "top_home_share_pct": round(best_home_share, 2),
                "home_avg_share_pct": round(home_avg, 2),
                "away_avg_share_pct": round(away_avg, 2),
                "lift_pp": round(home_avg - away_avg, 2),
                "home_bias_multiplier": round(multiplier, 2),
            }
        )

    hb_df = pd.DataFrame(rows).sort_values("home_bias_multiplier", ascending=False).reset_index(drop=True)
    hb_df.to_csv(RESULTS_DIR / "15_home_bias_oem_effect.csv", index=False, encoding=CSV_ENCODING)

    # 跨品牌配对检验（Wilcoxon signed-rank test: 主场市占率是否系统性高于非主场）
    summary: dict[str, Any] = {"n_brands_tested": int(len(hb_df))}
    if len(hb_df) >= 6:
        stat, p_val = stats.wilcoxon(hb_df["home_avg_share_pct"], hb_df["away_avg_share_pct"], alternative="greater")
        summary.update(
            {
                "median_multiplier": round(float(hb_df["home_bias_multiplier"].median()), 2),
                "mean_multiplier": round(float(hb_df["home_bias_multiplier"].mean()), 2),
                "pct_brands_positive_lift": round(float((hb_df["lift_pp"] > 0).mean() * 100.0), 1),
                "wilcoxon_stat": round(float(stat), 2),
                "wilcoxon_p_value": float(f"{p_val:.4e}"),
            }
        )
    (RESULTS_DIR / "15_home_bias_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "本土车企主场溢价实证完成 | 覆盖 %d 品牌 | 中位溢价倍数=%.2fx | 正溢价比例=%.1f%% | Wilcoxon p=%s",
        summary.get("n_brands_tested", 0),
        summary.get("median_multiplier", 0.0),
        summary.get("pct_brands_positive_lift", 0.0),
        summary.get("wilcoxon_p_value", "-"),
    )
    return hb_df, summary


def build_competitiveness_scorecard_and_clusters(mainstream_series: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """构建直观均衡的 K-Means(k=4) 四象限竞争矩阵（附 k=2~6 轮廓系数参考）与 0~100 综合竞争力评分卡。"""
    df = mainstream_series.copy()
    if len(df) < 12:
        return df, {"silhouette_score": None, "cluster_summary": []}

    # 1. 0~100 分【车型综合市场竞争力评分卡】（权重直观透明）
    s_sales = df["total_sales_3yr"].rank(pct=True) * 100.0
    s_conv = df["attention_conversion_index"].fillna(df["attention_conversion_index"].median()).rank(pct=True) * 100.0
    s_price_power = (1.0 - df["avg_discount_rate"].fillna(df["avg_discount_rate"].median()).rank(pct=True)) * 100.0
    s_city_breadth = df["cities_with_sales"].fillna(0).rank(pct=True) * 100.0

    df["competitiveness_score"] = (0.35 * s_sales + 0.25 * s_conv + 0.20 * s_price_power + 0.20 * s_city_breadth).round(2)
    df["competitiveness_grade"] = pd.cut(
        df["competitiveness_score"],
        bins=[-1, 40, 60, 75, 101],
        labels=["D级(弱势承压)", "C级(中游博弈)", "B级(强势主力)", "A级(标杆爆款)"],
    ).astype(str)

    # 2. K-Means 聚类特征：选用 4 个最稳定直观的量价核心特征（剔除易畸变的短期环比尖峰）
    feat_df = pd.DataFrame(
        {
            "log_sales": np.log1p(df["total_sales_3yr"].clip(lower=1)),
            "log_attention": np.log1p(df["avg_daily_attention"].fillna(df["avg_daily_attention"].median()).clip(lower=1)),
            "discount_pct": df["avg_discount_pct"].fillna(df["avg_discount_pct"].median()).fillna(0.0),
            "log_price": np.log1p(df["guide_price_mid"].fillna(df["guide_price_mid"].median()).clip(lower=1)),
        },
        index=df.index,
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df)

    # 计算 k=2..6 轮廓系数用于报告中合理解释为何选 4 个业务象限
    k_eval = []
    for k_cand in range(2, 7):
        km_tmp = KMeans(n_clusters=k_cand, random_state=42, n_init=20)
        lbl_tmp = km_tmp.fit_predict(X_scaled)
        k_eval.append({"k": k_cand, "silhouette": round(float(silhouette_score(X_scaled, lbl_tmp)), 4), "inertia": round(float(km_tmp.inertia_), 1)})

    k = 4
    km = KMeans(n_clusters=k, random_state=42, n_init=25)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels))

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df["pca_1"] = np.round(coords[:, 0], 4)
    df["pca_2"] = np.round(coords[:, 1], 4)
    df["cluster_id"] = labels

    centroids = (
        df.groupby("cluster_id")
        .agg(
            n=("dcd_series_id", "count"),
            med_sales=("total_sales_3yr", "median"),
            med_price=("guide_price_mid", "median"),
            med_discount_pct=("avg_discount_pct", "median"),
            med_attention=("avg_daily_attention", "median"),
            med_conversion=("attention_conversion_index", "median"),
            med_score=("competitiveness_score", "median"),
        )
        .reset_index()
    )

    # 动态赋予业务语义标签（保证 4 簇均衡且语义与数据完全一致）
    label_map: dict[int, str] = {}
    remaining = set(centroids["cluster_id"].tolist())

    # (1) 折扣最深的簇 -> 以价换量深折防守群
    disc_cid = int(centroids.sort_values("med_discount_pct", ascending=False).iloc[0]["cluster_id"])
    label_map[disc_cid] = "Q3·以价换量深折防守群"
    remaining.discard(disc_cid)

    # (2) 剩余中均价最高的簇 -> 中高端溢价稳价群
    rem1 = centroids[centroids["cluster_id"].isin(remaining)]
    prem_cid = int(rem1.sort_values("med_price", ascending=False).iloc[0]["cluster_id"])
    label_map[prem_cid] = "Q2·中高端溢价稳价群"
    remaining.discard(prem_cid)

    # (3) 剩余中销量最高的簇 -> 国民走量标杆爆款群
    rem2 = centroids[centroids["cluster_id"].isin(remaining)]
    star_cid = int(rem2.sort_values("med_sales", ascending=False).iloc[0]["cluster_id"])
    label_map[star_cid] = "Q1·国民走量标杆爆款群"
    remaining.discard(star_cid)

    # (4) 最后一簇 -> 经济长尾细分观察群
    for cid in remaining:
        label_map[int(cid)] = "Q4·经济长尾细分观察群"

    df["cluster_label"] = df["cluster_id"].map(label_map)
    centroids["cluster_label"] = centroids["cluster_id"].map(label_map)

    df.to_csv(RESULTS_DIR / "13_series_scorecard_and_clusters.csv", index=False, encoding=CSV_ENCODING)
    centroids.to_csv(RESULTS_DIR / "14_cluster_centroids_summary.csv", index=False, encoding=CSV_ENCODING)

    meta = {
        "k": k,
        "silhouette_score": round(sil, 4),
        "k_selection_curve": k_eval,
        "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "pca_loadings": {
            feat: [round(float(pca.components_[0, i]), 4), round(float(pca.components_[1, i]), 4)]
            for i, feat in enumerate(feat_df.columns)
        },
        "cluster_summary": centroids.to_dict(orient="records"),
    }
    (RESULTS_DIR / "14_modeling_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "均衡 K-Means(k=%d) 聚类完成 | Silhouette=%.4f | 簇人数=%s | PCA方差解释=%s",
        k, sil, dict(zip(centroids["cluster_label"], centroids["n"])), meta["pca_explained_variance_ratio"],
    )
    return df, meta
