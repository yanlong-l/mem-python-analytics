"""数据清洗、特征工程与时空融合面板构建模块（系统涵盖 12+ 类 Pandas 核心操作）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CSV_ENCODING, PROCESSED_DIR
from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__)


def _assign_price_tier(price_series: pd.Series) -> pd.Series:
    return (
        pd.cut(
            price_series,
            bins=[0, 10, 20, 35, 1000],
            labels=["10万以下(经济型)", "10-20万(主流家用)", "20-35万(中高端)", "35万以上(豪华型)"],
        )
        .astype("object")
        .fillna("价格未知")
    )


def _flag_and_winsorize_discount(df: pd.DataFrame, col: str = "discount_rate") -> pd.DataFrame:
    """使用 IQR 法透明标记终端折扣异常值，并生成 1%~99% Winsorize 稳健折扣率。"""
    s = pd.to_numeric(df[col], errors="coerce")
    valid = s.dropna()
    if len(valid) > 20:
        q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
        iqr = q3 - q1
        df["is_discount_outlier"] = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
        df["discount_rate_clean"] = s.clip(lower=0.0, upper=valid.quantile(0.99))
    else:
        df["is_discount_outlier"] = False
        df["discount_rate_clean"] = s.clip(lower=0.0, upper=0.6)
    return df


def clean_monthly_sales(raw_df: pd.DataFrame) -> pd.DataFrame:
    """清洗全国 37 个月车系销量面板，并派生时间维、价格带、环比、3月滚动与组内排名特征。"""
    df = raw_df.copy()
    if df.empty:
        return df

    # 1. 去重与基础过滤 (drop_duplicates + boolean indexing)
    df = df.drop_duplicates(subset=["dcd_series_id", "year_month"], keep="last").reset_index(drop=True)
    df = df[df["sales_count"] > 0].copy()

    # 2. 日期解析与季节维特征 (to_datetime + .dt)
    df["month_dt"] = pd.to_datetime(df["year_month"] + "-01", errors="coerce")
    df["year"] = df["month_dt"].dt.year.astype("int32")
    df["month_num"] = df["month_dt"].dt.month.astype("int32")
    df["quarter"] = df["month_dt"].dt.to_period("Q").astype(str)

    # 3. 缺失值规范填补与价格中位数计算 (fillna + groupby.transform)
    df["origin_type"] = df["origin_type"].fillna("未知")
    df["body_group"] = df["body_group"].fillna("其他")
    df["body_class"] = df["body_class"].fillna("其他")
    df["guide_price_mid"] = (
        pd.to_numeric(df["guide_min_price"], errors="coerce")
        + pd.to_numeric(df["guide_max_price"], errors="coerce")
    ) / 2.0
    class_med = df.groupby("body_class")["guide_price_mid"].transform("median")
    df["guide_price_mid"] = df["guide_price_mid"].fillna(class_med)
    df["price_tier"] = _assign_price_tier(df["guide_price_mid"])

    # 4. 终端价格战折扣清洗与 IQR 异常标记
    df = _flag_and_winsorize_discount(df, "discount_rate")
    df["discount_pct"] = (df["discount_rate_clean"] * 100.0).round(2)

    # 5. 时序窗口特征：3个月滚动销量、环比增速、月度市场份额 (sort_values + rolling + pct_change + transform)
    df = df.sort_values(["dcd_series_id", "year_month"]).reset_index(drop=True)
    df["sales_3m_rolling"] = df.groupby("dcd_series_id")["sales_count"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    df["sales_mom_pct"] = df.groupby("dcd_series_id")["sales_count"].pct_change().clip(-0.95, 5.0)
    monthly_total = df.groupby("year_month")["sales_count"].transform("sum")
    df["market_share_pct"] = (df["sales_count"] / monthly_total * 100.0).round(4)

    # 6. 同月同级别内销量百分位排名 (groupby + rank)
    df["rank_pct_in_month"] = df.groupby("year_month")["sales_count"].rank(pct=True)
    return df


def build_city_spatiotemporal_panel(
    city_sales_raw: pd.DataFrame,
    city_attn_raw: pd.DataFrame,
) -> pd.DataFrame:
    """融合 36 城本地零售销量、当地经销商折扣与线上日均关注度，构建【流量→成交转化漏斗】宽表。"""
    cs = city_sales_raw.drop_duplicates(subset=["city_name", "dcd_series_id"], keep="last").copy()
    ca = city_attn_raw.drop_duplicates(subset=["city_name", "dcd_series_id"], keep="last").copy()

    cs["origin_type"] = cs["origin_type"].fillna("未知")
    cs["body_group"] = cs["body_group"].fillna("其他")
    cs["guide_price_mid"] = (
        pd.to_numeric(cs["guide_min_price"], errors="coerce")
        + pd.to_numeric(cs["guide_max_price"], errors="coerce")
    ) / 2.0
    cs["price_tier"] = _assign_price_tier(cs["guide_price_mid"])
    cs = _flag_and_winsorize_discount(cs, "discount_rate")
    cs["discount_pct"] = (cs["discount_rate_clean"] * 100.0).round(2)

    # 左连接同城同车系的线上日均关注度 (merge)
    attn_cols = ca[["city_name", "dcd_series_id", "daily_attention", "attention_rank"]].copy()
    panel = pd.merge(cs, attn_cols, on=["city_name", "dcd_series_id"], how="left")

    # 城市内销量份额与流量转化效率指数 = 本地销量 / (日均关注度 / 10,000)
    city_tot = panel.groupby("city_name")["local_sales"].transform("sum")
    panel["city_sales_share_pct"] = (panel["local_sales"] / city_tot * 100.0).round(4)
    panel["conversion_per_10k_attn"] = np.where(
        panel["daily_attention"].notna() & (panel["daily_attention"] > 0),
        panel["local_sales"] / (panel["daily_attention"] / 10000.0),
        np.nan,
    )
    return panel


def build_series_market_profile(
    monthly_clean: pd.DataFrame,
    city_panel: pd.DataFrame,
    city_attn_raw: pd.DataFrame,
) -> pd.DataFrame:
    """构建【车系级 3 年全景市场竞争力主画像表】（整合 37 月时序 + 36 城空间 + 流量转化）。"""
    # 1. 37 个月时序维度汇总
    m_agg = (
        monthly_clean.groupby("dcd_series_id", as_index=False)
        .agg(
            series_id=("series_id", "first"),
            brand_name=("normalized_brand", "first"),
            series_name=("dcd_series_name", "first"),
            origin_type=("origin_type", "first"),
            body_group=("body_group", "first"),
            body_class=("body_class", "first"),
            energy_type=("energy_type", "first"),
            energy_macro=("energy_macro", "first"),
            price_tier=("price_tier", "first"),
            guide_price_mid=("guide_price_mid", "mean"),
            active_months=("year_month", "nunique"),
            first_month=("year_month", "min"),
            last_month=("year_month", "max"),
            total_sales_3yr=("sales_count", "sum"),
            avg_monthly_sales=("sales_count", "mean"),
            peak_monthly_sales=("sales_count", "max"),
            sales_volatility_cv=("sales_count", lambda s: float(s.std() / s.mean()) if len(s) > 1 and s.mean() > 0 else 0.0),
            avg_discount_rate=("discount_rate_clean", "mean"),
            latest_discount_rate=("discount_rate_clean", "last"),
            car_review_count=("car_review_count", "max"),
        )
    )

    # 计算近期 12 个月 vs 前期 12 个月月均销量同比动能（避免新品上市首月脉冲噪声）
    def _calc_momentum(sub: pd.DataFrame) -> float:
        sub = sub.sort_values("year_month")
        n = len(sub)
        if n < 6:
            return np.nan
        win = min(12, n // 2)
        recent = sub.tail(win)["sales_count"].mean()
        earlier = sub.iloc[max(0, n - 2 * win) : n - win]["sales_count"].mean()
        if earlier <= 0:
            return np.nan
        return float(np.clip((recent - earlier) / earlier, -0.95, 3.0))

    mom_df = (
        monthly_clean.groupby("dcd_series_id")
        .apply(_calc_momentum, include_groups=False)
        .rename("sales_momentum_ratio")
        .reset_index()
    )
    m_agg = pd.merge(m_agg, mom_df, on="dcd_series_id", how="left")

    # 2. 36 城空间销量广度、真实终端经销商折扣率与南北偏好指标
    if not city_panel.empty:
        c_agg = (
            city_panel.groupby("dcd_series_id", as_index=False)
            .agg(
                cities_with_sales=("city_name", "nunique"),
                sum_36city_sales=("local_sales", "sum"),
                avg_city_discount_rate=("discount_rate_clean", "mean"),
                max_city_discount_rate=("discount_rate_clean", "max"),
                city_discount_std=("discount_rate_clean", "std"),
                sales_weighted_temp_c=("jan_avg_temp_c", lambda s: float(np.average(s, weights=city_panel.loc[s.index, "local_sales"])) if city_panel.loc[s.index, "local_sales"].sum() > 0 else np.nan),
                tier1_sales_share=("local_sales", lambda s: float(s[city_panel.loc[s.index, "city_tier"] == "一线"].sum() / s.sum()) if s.sum() > 0 else 0.0),
            )
        )
        m_agg = pd.merge(m_agg, c_agg, on="dcd_series_id", how="left")

    # 3. 36 城线上平均日均关注度 & 关注度表自带当地终端折扣兜底
    if not city_attn_raw.empty:
        ca_tmp = city_attn_raw.copy()
        ca_tmp["attn_disc_clean"] = pd.to_numeric(ca_tmp["discount_rate"], errors="coerce").clip(0.0, 0.55)
        a_agg = (
            ca_tmp.groupby("dcd_series_id", as_index=False)
            .agg(
                cities_with_attn=("city_name", "nunique"),
                avg_daily_attention=("daily_attention", "mean"),
                max_daily_attention=("daily_attention", "max"),
                avg_attn_discount_rate=("attn_disc_clean", "mean"),
            )
        )
        m_agg = pd.merge(m_agg, a_agg, on="dcd_series_id", how="left")

    # 优先采用 36 城真实当地经销商终端折扣率（全国月榜不含本地优惠，36城均值更真实反映价格战深度）
    city_disc = m_agg["avg_city_discount_rate"] if "avg_city_discount_rate" in m_agg.columns else pd.Series(np.nan, index=m_agg.index)
    attn_disc = m_agg["avg_attn_discount_rate"] if "avg_attn_discount_rate" in m_agg.columns else pd.Series(np.nan, index=m_agg.index)
    m_agg["avg_discount_rate"] = city_disc.fillna(attn_disc).fillna(m_agg["avg_discount_rate"])

    # 流量转化效率指数 = 月均全国销量 / (全国平均日均关注度 / 10,000)
    m_agg["attention_conversion_index"] = np.where(
        m_agg["avg_daily_attention"].notna() & (m_agg["avg_daily_attention"] > 0),
        m_agg["avg_monthly_sales"] / (m_agg["avg_daily_attention"] / 10000.0),
        np.nan,
    )
    m_agg["avg_discount_pct"] = (m_agg["avg_discount_rate"] * 100.0).round(2)

    # 同级别内百分位排名 (groupby + rank)
    m_agg["sales_pct_rank_global"] = m_agg["total_sales_3yr"].rank(pct=True)
    m_agg["sales_pct_rank_in_energy"] = m_agg.groupby("energy_macro")["total_sales_3yr"].rank(pct=True)

    return m_agg.sort_values("total_sales_3yr", ascending=False).reset_index(drop=True)


def run_cleaning_and_feature_engineering(
    monthly_sales_raw: pd.DataFrame,
    city_sales_raw: pd.DataFrame,
    city_attn_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """执行全流程数据清洗、特征工程与时空融合并落盘至 data/processed/。"""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    monthly_clean = clean_monthly_sales(monthly_sales_raw)
    city_panel = build_city_spatiotemporal_panel(city_sales_raw, city_attn_raw)
    series_profile = build_series_market_profile(monthly_clean, city_panel, city_attn_raw)

    monthly_clean.to_parquet(PROCESSED_DIR / "monthly_sales_cleaned.parquet", index=False)
    monthly_clean.to_csv(PROCESSED_DIR / "monthly_sales_cleaned.csv", index=False, encoding=CSV_ENCODING)

    city_panel.to_parquet(PROCESSED_DIR / "city_spatiotemporal_panel.parquet", index=False)
    city_panel.to_csv(PROCESSED_DIR / "city_spatiotemporal_panel.csv", index=False, encoding=CSV_ENCODING)

    series_profile.to_parquet(PROCESSED_DIR / "series_market_profile.parquet", index=False)
    series_profile.to_csv(PROCESSED_DIR / "series_market_profile.csv", index=False, encoding=CSV_ENCODING)

    logger.info(
        "清洗与特征工程完成 | 月度面板=%d行 | 36城时空面板=%d行 | 车系总画像=%d款",
        len(monthly_clean),
        len(city_panel),
        len(series_profile),
    )
    return monthly_clean, city_panel, series_profile
