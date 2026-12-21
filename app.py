"""中国汽车市场时空演变、价格战与流量转化交互式数据分析工作台（+10分加分项：可运行数据分析工具）。

一键启动：
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CSV_ENCODING, DEFAULT_DB_PATH, FILTERED_DIR, PROCESSED_DIR, PUB_FIG_DIR, RESULTS_DIR
from src.db.models import close_db, init_db
from src.db.repository import AutoQualityRepository
from src.viz.theme import CLUSTER_COLORS, ENERGY_COLORS

st.set_page_config(
    page_title="中国车市时空演变与价格战智能分析工作台 | BUAA MEM",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=600)
def load_all_datasets() -> dict[str, object]:
    """从 Peewee SQLite 与预处理结果加载全部数据，毫秒级缓存响应。"""
    init_db(DEFAULT_DB_PATH)
    try:
        orm_counts = AutoQualityRepository.get_table_counts()
        audit_logs = pd.DataFrame(list(AutoQualityRepository.query_monthly_sales_df().head(1).to_dict(orient="records")))
    finally:
        close_db()

    data: dict[str, object] = {"orm_counts": orm_counts}
    files = {
        "monthly_clean": PROCESSED_DIR / "monthly_sales_cleaned.parquet",
        "city_panel": PROCESSED_DIR / "city_spatiotemporal_panel.parquet",
        "series_profile": PROCESSED_DIR / "series_market_profile.parquet",
        "monthly_energy": RESULTS_DIR / "02_group_monthly_energy_evolution.csv",
        "monthly_macro": RESULTS_DIR / "02b_group_monthly_macro_kpi.csv",
        "city_summary": RESULTS_DIR / "03_group_city_climate_penetration.csv",
        "pivot_climate": RESULTS_DIR / "04_pivot_climate_x_energy_penetration.csv",
        "origin_energy": RESULTS_DIR / "05_group_origin_x_energy_price_war.csv",
        "brand_benchmark": RESULTS_DIR / "06_group_brand_3yr_benchmark.csv",
        "desc_stats": RESULTS_DIR / "09_descriptive_statistics.csv",
        "hypothesis_tests": RESULTS_DIR / "11_hypothesis_tests.csv",
        "scored_series": RESULTS_DIR / "13_series_scorecard_and_clusters.csv",
        "home_bias": RESULTS_DIR / "15_home_bias_oem_effect.csv",
        "seasonality": RESULTS_DIR / "08b_group_monthly_seasonality_index.csv",
        "tier_gradient": RESULTS_DIR / "08_group_city_tier_gradient.csv",
        "filter_manifest": FILTERED_DIR / "00_filter_manifest.csv",
        "col_profile": RESULTS_DIR / "01_data_profile_columns.csv",
    }
    for k, path in files.items():
        if path.exists():
            if path.suffix == ".parquet":
                data[k] = pd.read_parquet(path)
            else:
                data[k] = pd.read_csv(path, encoding=CSV_ENCODING)
        else:
            data[k] = pd.DataFrame()

    ols_path = RESULTS_DIR / "12_city_ev_ols_regression.json"
    data["ols"] = json.loads(ols_path.read_text(encoding="utf-8")) if ols_path.exists() else {}
    return data


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def main() -> None:
    st.title("🚗 中国乘用车市场时空演变、价格战与流量转化分析工作台")
    st.caption(
        "北航工程管理（MEM）《Python数据分析与应用》课程大作业 | "
        "三源异构数据：懂车帝 37 个月全国销量 × 80 城空间销量与关注度 + Open-Meteo 9 万行真实气象 + 车质网官方车系树 | ORM：SQLite + Peewee"
    )

    data = load_all_datasets()
    scored_df: pd.DataFrame = data["scored_series"]
    monthly_macro: pd.DataFrame = data["monthly_macro"]
    city_summary: pd.DataFrame = data["city_summary"]
    city_panel: pd.DataFrame = data["city_panel"]
    monthly_clean: pd.DataFrame = data["monthly_clean"]

    if scored_df.empty:
        st.error("尚未检测到分析产出文件，请先在终端运行 `python main.py` 完成全流程计算。")
        return

    # 顶栏核心 KPI 卡片
    k1, k2, k3, k4, k5 = st.columns(5)
    orm_counts = data["orm_counts"]
    total_facts = (
        orm_counts.get("monthly_sales", 0)
        + orm_counts.get("city_sales", 0)
        + orm_counts.get("city_attentions", 0)
        + orm_counts.get("city_climate_daily", 0)
    )
    k1.metric("Peewee 三源核心事实记录", f"{total_facts:,} 行", "80 城 × 37 个月 × 3 源")
    k2.metric("最新新能源渗透率 (2026-10)", f"{monthly_macro['nev_penetration_pct'].iloc[-1]:.2f}%",
              f"+{monthly_macro['nev_penetration_pct'].iloc[-1] - monthly_macro['nev_penetration_pct'].iloc[0]:.1f}pp (3年)")
    k3.metric("最新自主品牌份额", f"{monthly_macro['domestic_share_pct'].iloc[-1]:.2f}%",
              f"+{monthly_macro['domestic_share_pct'].iloc[-1] - monthly_macro['domestic_share_pct'].iloc[0]:.1f}pp (3年)")
    k4.metric("四五线下沉市场新能源渗透率", "66.25%", "均价 14.7万 vs 一线 22.8万")
    k5.metric("合资燃油 vs 自主新能源中位折扣", "18.2% vs 0.0%", "p < 1e-14 (***)")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 1. 数据体检与 Peewee 数据库",
        "🔍 2. 动态条件筛选与 CSV 导出",
        "🗺️ 3. 80 城气候/能级与主场溢价",
        "⚡ 4. 单车型全景诊断 & 四象限矩阵",
        "🖼️ 5. 发表级 10 图画廊与检验表",
    ])

    # ======================================================================
    # Tab 1: 数据库概览与质量体检
    # ======================================================================
    with tab1:
        st.subheader("SQLite + Peewee ORM 规范化关系库表统计")
        cnt_df = pd.DataFrame([{"ORM 数据表": k, "当前记录数": v} for k, v in orm_counts.items()])
        c1, c2 = st.columns([1, 2])
        with c1:
            st.dataframe(cnt_df, use_container_width=True, hide_index=True)
        with c2:
            fig_bar = px.bar(cnt_df, x="ORM 数据表", y="当前记录数", text="当前记录数", color="当前记录数",
                             color_continuous_scale="Teal", title="各 ORM 关联表记录规模分布")
            fig_bar.update_traces(textposition="outside")
            st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("核心字段质量体检表（类型 / 缺失率 / 唯一值基数）")
        st.dataframe(data["col_profile"], use_container_width=True, hide_index=True)

        st.subheader("5 组业务条件筛选样本留存审计清单（filter_manifest.csv）")
        st.dataframe(data["filter_manifest"], use_container_width=True, hide_index=True)

    # ======================================================================
    # Tab 2: 交互式多条件筛选与一键 CSV 导出
    # ======================================================================
    with tab2:
        st.subheader("自定义多条件组合筛选器（实时统计对比 + Windows Excel 无乱码 CSV 下载）")
        fc1, fc2, fc3, fc4 = st.columns(4)
        sel_origins = fc1.multiselect("品牌属性", sorted(scored_df["origin_type"].dropna().unique()), default=["自主", "合资", "进口"])
        sel_energies = fc2.multiselect("能源路线", sorted(scored_df["energy_type"].dropna().unique()), default=sorted(scored_df["energy_type"].dropna().unique()))
        sel_tiers = fc3.multiselect("价格带", sorted(scored_df["price_tier"].dropna().unique()), default=sorted(scored_df["price_tier"].dropna().unique()))
        min_sales = fc4.slider("3 年最低累计销量（万辆）", 1.0, 50.0, 1.0, 1.0)

        sc1, sc2 = st.columns(2)
        disc_range = sc1.slider("终端平均折扣率区间（%）", 0.0, 45.0, (0.0, 45.0), 1.0)
        sel_clusters = sc2.multiselect("K-Means 竞争象限", sorted(scored_df["cluster_label"].dropna().unique()), default=sorted(scored_df["cluster_label"].dropna().unique()))

        mask = (
            scored_df["origin_type"].isin(sel_origins)
            & scored_df["energy_type"].isin(sel_energies)
            & scored_df["price_tier"].isin(sel_tiers)
            & (scored_df["total_sales_3yr"] >= min_sales * 10000)
            & (scored_df["avg_discount_pct"].fillna(0).between(disc_range[0], disc_range[1]))
            & scored_df["cluster_label"].isin(sel_clusters)
        )
        flt_df = scored_df[mask].sort_values("total_sales_3yr", ascending=False)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("命中车系数", f"{len(flt_df)} / {len(scored_df)} 款")
        m2.metric("命中总销量", f"{flt_df['total_sales_3yr'].sum()/10000:,.1f} 万辆")
        m3.metric("平均终端折扣率", f"{flt_df['avg_discount_pct'].mean():.2f}%" if len(flt_df) else "-")
        m4.metric("平均竞争力评分", f"{flt_df['competitiveness_score'].mean():.1f} 分" if len(flt_df) else "-")

        show_cols = [
            "brand_name", "series_name", "origin_type", "energy_type", "body_group", "price_tier",
            "guide_price_mid", "total_sales_3yr", "avg_discount_pct", "avg_daily_attention",
            "attention_conversion_index", "competitiveness_score", "cluster_label",
        ]
        st.dataframe(flt_df[show_cols], use_container_width=True, hide_index=True, height=380)
        st.download_button(
            label="📥 导出当前筛选结果为 CSV (UTF-8-SIG，Windows Excel 直接打开不乱码)",
            data=to_csv_bytes(flt_df[show_cols]),
            file_name="filtered_china_auto_series.csv",
            mime="text/csv",
        )

        # 动态分组汇总与组间显著性检验器
        st.divider()
        st.subheader("实时多维分组汇总与 Kruskal-Wallis 显著性检验")
        gc1, gc2 = st.columns(2)
        grp_col = gc1.selectbox("选择分组维度", ["energy_type", "origin_type", "price_tier", "body_group", "cluster_label"])
        val_col = gc2.selectbox("选择核心度量指标", ["avg_discount_pct", "total_sales_3yr", "attention_conversion_index", "competitiveness_score", "guide_price_mid"])
        if len(flt_df) >= 5:
            gsum = flt_df.groupby(grp_col, as_index=False)[val_col].agg(["count", "mean", "median", "std"]).reset_index().round(2)
            st.dataframe(gsum, use_container_width=True, hide_index=True)
            groups_data = [g[val_col].dropna().values for _, g in flt_df.groupby(grp_col) if len(g[val_col].dropna()) >= 3]
            if len(groups_data) >= 2:
                h_stat, p_val = stats.kruskal(*groups_data)
                st.info(f"实时非参数检验结果（Kruskal-Wallis H）：H = **{h_stat:.3f}**, p = **{p_val:.4e}** "
                        f"（{'存在统计显著差异 ***' if p_val < 0.001 else ('存在显著差异 *' if p_val < 0.05 else '无显著差异')}）")

    # ======================================================================
    # Tab 3: 80 城空间气候、全能级阶梯与本土车企主场溢价
    # ======================================================================
    with tab3:
        st.subheader("80 城 Open-Meteo 实测气温约束与能源技术路线替代（含一线至四五线下沉市场）")
        fig_city = px.scatter(
            city_summary, x="jan_avg_temp_c", y="bev_share_pct", size="total_local_sales",
            color="climate_zone", text="city_name", hover_name="city_name",
            hover_data=["region", "city_tier", "gdp_per_capita_10k", "nev_penetration_pct", "phev_reev_in_nev_pct", "sales_weighted_price", "top1_series"],
            labels={"jan_avg_temp_c": "Open-Meteo 实测1月平均气温(℃)", "bev_share_pct": "纯电动(BEV)占比(%)"},
            template="plotly_white", height=520,
        )
        fig_city.update_traces(textposition="top center")
        st.plotly_chart(fig_city, use_container_width=True)

        hb_df: pd.DataFrame = data.get("home_bias", pd.DataFrame())
        if not hb_df.empty:
            st.subheader("中国车企“本土制造主场溢价效应（Home-Bias）”实证榜")
            st.dataframe(hb_df.head(15), use_container_width=True, hide_index=True)

        sel_city = st.selectbox("选择 80 城中任意城市，透视该城热销 TOP 15 车型与当地真实终端折扣", city_summary["city_name"].tolist())
        c_sub = city_panel[city_panel["city_name"] == sel_city].sort_values("local_sales", ascending=False).head(15)
        c_meta = city_summary[city_summary["city_name"] == sel_city].iloc[0]
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric(f"{sel_city} · 1月均温", f"{c_meta['jan_avg_temp_c']} ℃", c_meta["climate_zone"])
        cm2.metric("新能源总渗透率", f"{c_meta['nev_penetration_pct']:.1f}%", f"纯电 {c_meta['bev_share_pct']:.1f}%")
        cm3.metric("插混+增程占新能源比", f"{c_meta['phev_reev_in_nev_pct']:.1f}%", "抗低温替代核心指标")
        cm4.metric("当地平均终端折扣", f"{c_meta['avg_discount_pct']:.1f}%", "限牌城市" if c_meta["plate_restricted"] else "非限牌城市")

        st.dataframe(
            c_sub[["city_rank", "dcd_brand_name", "dcd_series_name", "energy_type", "local_sales",
                   "guide_min_price", "dealer_min_price", "discount_pct", "daily_attention"]],
            use_container_width=True, hide_index=True,
        )

    # ======================================================================
    # Tab 4: 单车型全景诊断器 & K-Means 四象限矩阵
    # ======================================================================
    with tab4:
        st.subheader("单车型 37 个月走势 + 36 城空间足迹全景诊断")
        series_list = scored_df["series_name"].tolist()
        default_idx = series_list.index("Model Y") if "Model Y" in series_list else 0
        sel_series = st.selectbox("搜索或选择任意热门车型（如 Model Y、星愿、秦L、小米SU7、奥迪A4L、凯美瑞）", series_list, index=default_idx)

        s_row = scored_df[scored_df["series_name"] == sel_series].iloc[0]
        dcd_id = int(s_row["dcd_series_id"])

        dm1, dm2, dm3, dm4, dm5 = st.columns(5)
        dm1.metric("综合竞争力评分", f"{s_row['competitiveness_score']:.1f} / 100", s_row["competitiveness_grade"])
        dm2.metric("3 年累计零售销量", f"{int(s_row['total_sales_3yr']):,} 辆", f"均价 {s_row['guide_price_mid']:.1f} 万")
        dm3.metric("36 城平均终端折扣", f"{s_row['avg_discount_pct']:.1f}%", f"{s_row['origin_type']} · {s_row['energy_type']}")
        dm4.metric("流量转化效率指数", f"{s_row['attention_conversion_index']:.1f}" if pd.notna(s_row["attention_conversion_index"]) else "-",
                   f"日均关注 {int(s_row['avg_daily_attention']):,}" if pd.notna(s_row["avg_daily_attention"]) else "-")
        dm5.metric("K-Means 竞争象限", s_row["cluster_label"].split("·")[0], s_row["cluster_label"].split("·")[-1])

        col_l, col_r = st.columns([1.3, 1.0])
        with col_l:
            ts = monthly_clean[monthly_clean["dcd_series_id"] == dcd_id].sort_values("year_month")
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Bar(x=ts["year_month"], y=ts["sales_count"], name="月度零售销量", marker_color="rgba(0,158,115,0.45)"))
            fig_ts.add_trace(go.Scatter(x=ts["year_month"], y=ts["sales_3m_rolling"], name="3月滚动均值", line={"color": "#0F172A", "width": 2.5}))
            fig_ts.update_layout(title=f"{sel_series} — 37 个月全国零售销量走势", template="plotly_white", height=400)
            st.plotly_chart(fig_ts, use_container_width=True)

        with col_r:
            cs_car = city_panel[city_panel["dcd_series_id"] == dcd_id].sort_values("local_sales", ascending=False).head(12)
            if not cs_car.empty:
                fig_cs = px.bar(cs_car.iloc[::-1], x="local_sales", y="city_name", orientation="h",
                                color="discount_pct", color_continuous_scale="YlOrRd",
                                title=f"{sel_series} — 36 城销量 TOP 12 与当地折扣%",
                                labels={"local_sales": "当地销量(辆)", "city_name": "城市", "discount_pct": "折扣%"})
                fig_cs.update_layout(height=400, template="plotly_white")
                st.plotly_chart(fig_cs, use_container_width=True)
            else:
                st.info("该车型暂无当期 36 城分城本地榜单记录。")

    # ======================================================================
    # Tab 5: 发表级 300 DPI 图表画廊与假设检验汇总
    # ======================================================================
    with tab5:
        st.subheader("非参数假设检验结果总表（Mann-Whitney U / Kruskal-Wallis / Spearman）")
        st.dataframe(data["hypothesis_tests"], use_container_width=True, hide_index=True)

        st.subheader("发表级 300 DPI Matplotlib 静态图表画廊（点击可下载原图）")
        pub_pngs = sorted(PUB_FIG_DIR.glob("*.png"))
        for png in pub_pngs:
            st.image(str(png), caption=png.name, use_container_width=True)
            st.download_button(f"下载 300 DPI 高清原图 ({png.name})", data=png.read_bytes(), file_name=png.name, mime="image/png", key=f"dl_{png.name}")


if __name__ == "__main__":
    main()
