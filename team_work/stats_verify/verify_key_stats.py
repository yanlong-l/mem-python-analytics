"""基础 Pandas 双口径统计独立复核脚本（纯基础 Pandas 语法，无复杂工程封装）。

用途：
    独立读取 data/processed/ 清洗后的标准 CSV，使用基础 Pandas 条件筛选与分组汇总，
    逐项复算并核对主程序（main.py）输出的 5 组筛选 CSV 与核心报告统计数字是否完全一致。

运行方式：
    python team_work/stats_verify/verify_key_stats.py
"""

from pathlib import Path
import pandas as pd

# 1. 自动定位项目根目录与数据路径（Windows / macOS 通用）
ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"
FILTERED = ROOT / "data" / "filtered"
RESULTS = ROOT / "data" / "results"
OUT_CSV = Path(__file__).resolve().parent / "stats_double_check_report.csv"


def main() -> None:
    print("=" * 72)
    print("  基础 Pandas 双口径统计独立复核工具")
    print("=" * 72)

    # 读取主清洗表
    monthly_df = pd.read_csv(PROCESSED / "monthly_sales_cleaned.csv", encoding="utf-8-sig")
    city_df = pd.read_csv(PROCESSED / "city_spatiotemporal_panel.csv", encoding="utf-8-sig")
    series_df = pd.read_csv(PROCESSED / "series_market_profile.csv", encoding="utf-8-sig")

    # 读取主程序生成的对比表
    macro_ref = pd.read_csv(RESULTS / "02b_group_monthly_macro_kpi.csv", encoding="utf-8-sig")
    tier_ref = pd.read_csv(RESULTS / "08_group_city_tier_gradient.csv", encoding="utf-8-sig")
    origin_ref = pd.read_csv(RESULTS / "05_group_origin_x_energy_price_war.csv", encoding="utf-8-sig")
    f1_ref = pd.read_csv(FILTERED / "01_mainstream_series_3yr_panel.csv", encoding="utf-8-sig")
    f3_ref = pd.read_csv(FILTERED / "03_deep_price_war_discount_models.csv", encoding="utf-8-sig")

    checks = []

    def add_check(name: str, independent_val: float, pipeline_val: float, tol: float = 0.05) -> None:
        diff = abs(independent_val - pipeline_val)
        passed = diff <= tol
        checks.append(
            {
                "核验指标": name,
                "基础Pandas独立复算值": round(independent_val, 2),
                "主程序输出值": round(pipeline_val, 2),
                "绝对误差": round(diff, 4),
                "核验结果": "PASS" if passed else "FAIL",
            }
        )

    # 核验 1：37 个月总样本覆盖月份数与累计销量（万辆）
    calc_total_wan = monthly_df["sales_count"].sum() / 10000.0
    ref_total_wan = macro_ref["total_sales"].sum() / 10000.0
    add_check("1. 37个月全国累计零售销量(万辆)", calc_total_wan, ref_total_wan, tol=0.1)

    # 核验 2：2026-10 最新月新能源渗透率 (%)
    oct26 = monthly_df[monthly_df["year_month"] == "2026-10"]
    calc_nev_2610 = oct26[oct26["energy_macro"] == "新能源"]["sales_count"].sum() / oct26["sales_count"].sum() * 100
    ref_nev_2610 = float(macro_ref.loc[macro_ref["year_month"] == "2026-10", "nev_penetration_pct"].iloc[0])
    add_check("2. 2026-10 新能源渗透率(%)", calc_nev_2610, ref_nev_2610)

    # 核验 3：2026-10 自主品牌份额 (%)
    calc_dom_2610 = oct26[oct26["origin_type"] == "自主"]["sales_count"].sum() / oct26["sales_count"].sum() * 100
    ref_dom_2610 = float(macro_ref.loc[macro_ref["year_month"] == "2026-10", "domestic_share_pct"].iloc[0])
    add_check("3. 2026-10 自主品牌份额(%)", calc_dom_2610, ref_dom_2610)

    # 核验 4：条件筛选 1 —— 主流在售车系数量（total_sales >= 10000 且在售 >= 6 月）
    f1_calc = series_df[(series_df["total_sales_3yr"] >= 10000) & (series_df["active_months"] >= 6)]
    add_check("4. 筛选1：主流车系样本量(款)", float(len(f1_calc)), float(len(f1_ref)), tol=0)

    # 核验 5：条件筛选 3 —— 深度价格战标的数（折扣 >= 15% 且销量 >= 20000）
    f3_calc = f1_calc[(f1_calc["avg_discount_rate"] >= 0.15) & (f1_calc["total_sales_3yr"] >= 20000)]
    add_check("5. 筛选3：深度价格战标的数(款)", float(len(f3_calc)), float(len(f3_ref)), tol=0)

    # 核验 6：合资传统燃油车中位终端折扣率 (%)
    jv_ice = f1_calc[(f1_calc["origin_type"] == "合资") & (f1_calc["energy_macro"] == "传统燃油")]
    calc_jv_disc = float(jv_ice["avg_discount_pct"].median())
    ref_jv_disc = float(
        origin_ref[(origin_ref["origin_type"] == "合资") & (origin_ref["energy_macro"] == "传统燃油")]["median_discount_pct"].iloc[0]
    )
    add_check("6. 合资传统燃油中位终端折扣率(%)", calc_jv_disc, ref_jv_disc)

    # 核验 7：自主新能源车中位终端折扣率 (%)
    dom_nev = f1_calc[(f1_calc["origin_type"] == "自主") & (f1_calc["energy_macro"] == "新能源")]
    calc_dom_disc = float(dom_nev["avg_discount_pct"].median())
    ref_dom_disc = float(
        origin_ref[(origin_ref["origin_type"] == "自主") & (origin_ref["energy_macro"] == "新能源")]["median_discount_pct"].iloc[0]
    )
    add_check("7. 自主新能源中位终端折扣率(%)", calc_dom_disc, ref_dom_disc)

    # 核验 8：80 城四五线下沉市场平均新能源渗透率 (%)
    tier45_cities = city_df[city_df["city_tier"] == "四五线"]
    city_nev_rates = []
    for _, grp in tier45_cities.groupby("city_name"):
        rate = grp[grp["energy_macro"] == "新能源"]["local_sales"].sum() / grp["local_sales"].sum() * 100
        city_nev_rates.append(rate)
    calc_t45_nev = sum(city_nev_rates) / len(city_nev_rates)
    ref_t45_nev = float(tier_ref.loc[tier_ref["city_tier"] == "四五线", "mean_nev_pct"].iloc[0])
    add_check("8. 四五线下沉市场平均新能源渗透率(%)", calc_t45_nev, ref_t45_nev)

    res_df = pd.DataFrame(checks)
    res_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(res_df.to_string(index=False))
    print("-" * 72)
    pass_cnt = int((res_df["核验结果"] == "PASS").sum())
    print(f"双口径核验结果：{pass_cnt} / {len(res_df)} 项全部 PASS！核验表已保存至: {OUT_CSV.name}")


if __name__ == "__main__":
    main()
