"""独立可交互 Plotly HTML 图表生成模块（对应加分项：交互式图表 +5分）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import INTERACTIVE_FIG_DIR
from src.utils.logging_setup import setup_logger
from src.viz.theme import CLUSTER_COLORS, ENERGY_COLORS

logger = setup_logger(__name__)


def generate_all_interactive_charts(
    monthly_macro: pd.DataFrame,
    city_summary: pd.DataFrame,
    scored_df: pd.DataFrame,
    brand_benchmark: pd.DataFrame,
) -> list[Path]:
    """生成 4 个浏览器双击即可交互探索的独立 Plotly HTML 图表文件。"""
    INTERACTIVE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. 37 个月新能源渗透率与自主/合资份额双轴交互演化图
    fig1 = make_subplots(specs=[[{"secondary_y": True}]])
    fig1.add_trace(
        go.Bar(x=monthly_macro["year_month"], y=monthly_macro["total_sales"] / 10000.0,
               name="月度总销量(万辆)", marker_color="rgba(148, 163, 184, 0.35)"),
        secondary_y=False,
    )
    fig1.add_trace(
        go.Scatter(x=monthly_macro["year_month"], y=monthly_macro["nev_penetration_pct"],
                   name="新能源渗透率(%)", mode="lines+markers", line={"color": "#009E73", "width": 3}),
        secondary_y=True,
    )
    fig1.add_trace(
        go.Scatter(x=monthly_macro["year_month"], y=monthly_macro["domestic_share_pct"],
                   name="自主品牌份额(%)", mode="lines+markers", line={"color": "#C62828", "width": 2.5}),
        secondary_y=True,
    )
    fig1.add_trace(
        go.Scatter(x=monthly_macro["year_month"], y=monthly_macro["jv_share_pct"],
                   name="合资品牌份额(%)", mode="lines+markers", line={"color": "#1565C0", "width": 2.5, "dash": "dash"}),
        secondary_y=True,
    )
    fig1.update_layout(
        title="交互图 1：2023-10 ~ 2026-10 中国乘用车月度销量、新能源渗透率与自主/合资份额演化",
        template="plotly_white", hovermode="x unified", height=540,
    )
    fig1.update_yaxes(title_text="月度总销量（万辆）", secondary_y=False)
    fig1.update_yaxes(title_text="市场份额 / 渗透率（%）", secondary_y=True)
    p1 = INTERACTIVE_FIG_DIR / "interactive_01_monthly_evolution.html"
    fig1.write_html(p1, include_plotlyjs="cdn")
    paths.append(p1)

    # 2. 36 城气候温度 vs 纯电渗透率 & 插混替代交互气泡图
    fig2 = px.scatter(
        city_summary,
        x="jan_avg_temp_c",
        y="bev_share_pct",
        size="total_local_sales",
        color="climate_zone",
        hover_name="city_name",
        hover_data={
            "region": True,
            "city_tier": True,
            "nev_penetration_pct": ":.1f",
            "phev_reev_in_nev_pct": ":.1f",
            "avg_discount_pct": ":.1f",
            "top1_series": True,
        },
        text="city_name",
        title=f"交互图 2：{len(city_summary)} 城 Open-Meteo 实测冬季气温 vs 纯电动(BEV)渗透率与插混/增程替代效应",
        labels={
            "jan_avg_temp_c": "1 月多年平均气温 (℃)",
            "bev_share_pct": "本地纯电动(BEV)销量占比 (%)",
            "climate_zone": "气候带",
        },
        template="plotly_white",
        height=580,
    )
    fig2.update_traces(textposition="top center")
    p2 = INTERACTIVE_FIG_DIR / "interactive_02_city_climate_ev.html"
    fig2.write_html(p2, include_plotlyjs="cdn")
    paths.append(p2)

    # 3. 518 款主流车系交互式四象限探索器（关注度 vs 销量 vs 终端折扣）
    sub_s = scored_df.dropna(subset=["avg_daily_attention", "avg_monthly_sales"]).copy()
    sub_s["size_bubble"] = np.clip(sub_s["guide_price_mid"].fillna(15), 5, 60)
    fig3 = px.scatter(
        sub_s,
        x="avg_daily_attention",
        y="avg_monthly_sales",
        log_x=True,
        log_y=True,
        size="size_bubble",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        hover_name="series_name",
        hover_data={
            "brand_name": True,
            "origin_type": True,
            "energy_type": True,
            "guide_price_mid": ":.1f",
            "avg_discount_pct": ":.1f",
            "total_sales_3yr": ":,",
            "attention_conversion_index": ":.1f",
            "competitiveness_score": ":.1f",
            "size_bubble": False,
        },
        title="交互图 3：主流车系线上关注度 → 线下销量转化漏斗与 K-Means 四象限矩阵（悬停查看任意车型）",
        labels={
            "avg_daily_attention": "80 城平均日均线上关注度（对数轴）",
            "avg_monthly_sales": "月均全国零售销量 / 辆（对数轴）",
            "cluster_label": "K-Means 竞争象限",
        },
        template="plotly_white",
        height=620,
    )
    p3 = INTERACTIVE_FIG_DIR / "interactive_03_series_quadrant_explorer.html"
    fig3.write_html(p3, include_plotlyjs="cdn")
    paths.append(p3)

    # 4. TOP 25 品牌 3 年销量 × 终端折扣率 × 新能源化率交互气泡图
    top25 = brand_benchmark.head(25).copy()
    fig4 = px.scatter(
        top25,
        x="avg_discount_pct",
        y="nev_ratio_pct",
        size="total_sales_3yr",
        color="origin_type",
        text="brand_name",
        hover_name="brand_name",
        hover_data={"total_sales_3yr": ":,", "series_count": True, "avg_guide_price": ":.1f", "market_share_3yr_pct": ":.2f"},
        title="交互图 4：TOP 25 主流汽车品牌【终端折扣率 vs 新能源化率】战略定位图",
        labels={"avg_discount_pct": "品牌平均终端折扣率 (%)", "nev_ratio_pct": "3年销量新能源占比 (%)", "origin_type": "品牌属性"},
        template="plotly_white",
        height=560,
    )
    fig4.update_traces(textposition="top center")
    p4 = INTERACTIVE_FIG_DIR / "interactive_04_brand_strategy_map.html"
    fig4.write_html(p4, include_plotlyjs="cdn")
    paths.append(p4)

    logger.info("全部 %d 个 Plotly 交互式 HTML 图表生成完成 -> %s", len(paths), INTERACTIVE_FIG_DIR)
    return paths
