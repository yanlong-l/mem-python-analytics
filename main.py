"""中国汽车市场时空演变、价格战与流量转化全流程一键复现入口（Windows / macOS 零报错）。

使用方式：
    # 1. 基于已入库的 Peewee SQLite 数据库一键运行全流程分析、CSV 导出与发表级/交互式出图
    python main.py

    # 2. 若需先重新在线爬取（sample=快速演示 ~15秒 / full=全量 37个月+36城 ~3分钟），可加 --crawl 参数
    python main.py --crawl sample
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.modeling import (
    analyze_home_bias_effect,
    build_competitiveness_scorecard_and_clusters,
    fit_city_ev_penetration_ols,
)
from src.analysis.statistics import run_statistical_tests
from src.config import DEFAULT_DB_PATH, RESULTS_DIR, ensure_directories
from src.crawler.auto12365 import crawl_official_dictionaries
from src.crawler.dongchedi import crawl_city_sales_and_attention, crawl_monthly_sales
from src.crawler.http_client import PoliteHttpClient
from src.crawler.open_meteo import crawl_city_climate_history
from src.db.models import close_db, init_db
from src.db.repository import AutoQualityRepository
from src.processing.aggregations import run_multidim_aggregations
from src.processing.cleaner import run_cleaning_and_feature_engineering
from src.processing.filters import run_business_filters
from src.processing.profiler import run_data_profiling
from src.utils.logging_setup import setup_logger
from src.viz.interactive_charts import generate_all_interactive_charts
from src.viz.pub_charts import generate_all_publication_figures

logger = setup_logger("main_pipeline", log_file="main_pipeline.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中国汽车市场多源时空数据分析全流程一键复现脚本")
    parser.add_argument("--db-path", type=str, default=str(DEFAULT_DB_PATH), help="SQLite 数据库文件路径")
    parser.add_argument(
        "--crawl",
        choices=["none", "sample", "full"],
        default="none",
        help="none=直接读取现有 Peewee SQLite 离线复现；sample/full=先在线爬取再分析",
    )
    parser.add_argument("--skip-charts", action="store_true", help="跳过出图阶段（仅跑数据与统计）")
    return parser.parse_args()


def run_pipeline(db_path: str | Path = DEFAULT_DB_PATH, crawl_mode: str = "none", skip_charts: bool = False) -> dict:
    t0 = time.perf_counter()
    ensure_directories()
    init_db(db_path)

    try:
        if crawl_mode in ("sample", "full"):
            logger.info("步骤 0/6：启动多源爬虫采集 (mode=%s)...", crawl_mode)
            client = PoliteHttpClient(min_interval=0.15, jitter=0.08)
            try:
                crawl_official_dictionaries(client)
                crawl_monthly_sales(client, mode=crawl_mode)
                crawl_city_sales_and_attention(client, mode=crawl_mode)
            finally:
                client.close()

        logger.info("步骤 1/6：从 Peewee ORM 数据库读取多源事实表与维度表...")
        monthly_raw = AutoQualityRepository.query_monthly_sales_df()
        city_sales_raw = AutoQualityRepository.query_city_sales_df()
        city_attn_raw = AutoQualityRepository.query_city_attention_df()

        if monthly_raw.empty or city_sales_raw.empty:
            raise RuntimeError(
                "数据库尚无足够数据！请先运行 `python -m src.crawler.run_crawler --mode full` 或 `python main.py --crawl full`。"
            )

        logger.info("步骤 2/6：执行数据质量体检（基础信息输出）...")
        profile_overview = run_data_profiling(monthly_raw, city_sales_raw, city_attn_raw)

        logger.info("步骤 3/6：执行 12+ 类 Pandas 数据清洗、特征工程与时空融合...")
        monthly_clean, city_panel, series_profile = run_cleaning_and_feature_engineering(
            monthly_raw, city_sales_raw, city_attn_raw
        )

        logger.info("步骤 4/6：执行 5 组业务多条件筛选并导出 CSV + 留存审计清单...")
        filtered = run_business_filters(monthly_clean, city_panel, series_profile)
        mainstream = filtered["mainstream_series"]

        logger.info("步骤 5/6：执行 8 组多维分组汇总、统计检验、80城 OLS、本土主场溢价与均衡 K-Means 聚类...")
        aggs = run_multidim_aggregations(monthly_clean, city_panel, mainstream)
        stats_res = run_statistical_tests(mainstream, aggs["city_summary"])
        ols_res = fit_city_ev_penetration_ols(aggs["city_summary"])
        home_bias_df, hb_summary = analyze_home_bias_effect(city_panel, aggs["city_summary"])
        scored_df, model_meta = build_competitiveness_scorecard_and_clusters(mainstream)

        pub_paths, inter_paths = [], []
        if not skip_charts:
            logger.info("步骤 6/6：生成 10 幅 300 DPI 发表级 Matplotlib 图表 + 4 个 Plotly 交互图表...")
            pub_paths = generate_all_publication_figures(
                monthly_energy=aggs["monthly_energy"],
                monthly_macro=aggs["monthly_macro"],
                city_summary=aggs["city_summary"],
                pivot_climate=aggs["pivot_climate"],
                mainstream_series=mainstream,
                brand_benchmark=aggs["brand_benchmark"],
                scored_df=scored_df,
                model_meta=model_meta,
                seasonality=aggs["seasonality"],
                home_bias_df=home_bias_df,
                hb_summary=hb_summary,
                tier_gradient=aggs["tier_gradient"],
            )
            inter_paths = generate_all_interactive_charts(
                monthly_macro=aggs["monthly_macro"],
                city_summary=aggs["city_summary"],
                scored_df=scored_df,
                brand_benchmark=aggs["brand_benchmark"],
            )

        elapsed = round(time.perf_counter() - t0, 2)
        run_summary = {
            "elapsed_seconds": elapsed,
            "total_fact_records": profile_overview["total_fact_records"],
            "cities_covered": int(len(aggs["city_summary"])),
            "mainstream_series_count": int(len(mainstream)),
            "hypothesis_tests_count": int(len(stats_res["hypothesis_tests"])),
            "bev_ols_r2": ols_res["bev_share_pct"]["r2"],
            "price_tier_ols_r2": ols_res["sales_weighted_price"]["r2"],
            "home_bias_median_multiplier": hb_summary.get("median_multiplier"),
            "home_bias_wilcoxon_p": hb_summary.get("wilcoxon_p_value"),
            "kmeans_silhouette": model_meta.get("silhouette_score"),
            "publication_figures": [p.name for p in pub_paths],
            "interactive_figures": [p.name for p in inter_paths],
        }
        (RESULTS_DIR / "00_pipeline_run_summary.json").write_text(
            json.dumps(run_summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("全流程复现成功！耗时 %.2f 秒。汇总:\n%s", elapsed, json.dumps(run_summary, ensure_ascii=False, indent=2))
        return run_summary
    finally:
        close_db()


def main() -> int:
    args = parse_args()
    run_pipeline(db_path=args.db_path, crawl_mode=args.crawl, skip_charts=args.skip_charts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
