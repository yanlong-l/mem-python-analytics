"""多源汽车数据采集统一命令行入口（支持快速演示模式 / 全量断点续传模式 / 离线重入库）。

使用示例：
    # 1. 快速验收演示模式（约 15 秒：抓全量官方字典 + 近 2 个月销量 + 10 页 300 条投诉并入库）
    python -m src.crawler.run_crawler --mode sample

    # 2. 全量数据采集模式（近 3 年 2023-10 ~ 2026-11，约 35 万条投诉 + 2.2 万条月销量）
    python -m src.crawler.run_crawler --mode full --workers 6

    # 3. 仅抓取某一数据源
    python -m src.crawler.run_crawler --mode full --source sales
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ANALYSIS_END_MONTH,
    ANALYSIS_START_MONTH,
    COMPLAINT_START_DATE,
    DEFAULT_DB_PATH,
    ensure_directories,
)
from src.crawler.auto12365 import crawl_complaints, crawl_official_dictionaries
from src.crawler.dongchedi import crawl_city_sales_and_attention, crawl_monthly_sales
from src.crawler.http_client import PoliteHttpClient
from src.crawler.open_meteo import crawl_city_climate_history
from src.db.models import close_db, init_db
from src.db.repository import AutoQualityRepository
from src.utils.logging_setup import setup_logger

logger = setup_logger("crawler_cli", log_file="crawler_main.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多源汽车质量与销量爬虫（车质网 + 懂车帝）")
    parser.add_argument(
        "--mode",
        choices=["sample", "full"],
        default="sample",
        help="sample=快速演示模式(~15秒), full=全量3年采集模式(支持断点续传)",
    )
    parser.add_argument(
        "--source",
        choices=["all", "dict", "sales", "city", "climate", "complaints"],
        default="all",
        help="指定采集的数据源模块（all=字典+37月全国销量+80城空间销量关注度+80城Open-Meteo气象）",
    )
    parser.add_argument("--db-path", type=str, default=str(DEFAULT_DB_PATH), help="SQLite 数据库文件路径")
    parser.add_argument("--max-pages", type=int, default=None, help="限制车质网最大抓取页数（调试用）")
    parser.add_argument("--cutoff-date", type=str, default=COMPLAINT_START_DATE, help="车质网投诉最早截止日期 YYYY-MM-DD")
    parser.add_argument("--start-month", type=str, default=ANALYSIS_START_MONTH, help="懂车帝销量起始月 YYYY-MM")
    parser.add_argument("--end-month", type=str, default=ANALYSIS_END_MONTH, help="懂车帝销量结束月 YYYY-MM")
    parser.add_argument("--workers", type=int, default=4, help="车质网并发线程数（建议 2~6，礼貌抓取）")
    parser.add_argument("--interval", type=float, default=0.12, help="全局最小请求间隔(秒)")
    parser.add_argument("--no-resume", action="store_true", help="忽略断点文件，从第 1 页重新开始")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()
    init_db(args.db_path)

    client = PoliteHttpClient(min_interval=args.interval, jitter=0.08)
    summary: dict[str, object] = {"mode": args.mode, "db_path": args.db_path}

    try:
        # 必须先拉取官方字典，再入库销量（以便跨源车系对齐与能源回写），最后入库投诉
        if args.source in ("all", "dict"):
            summary["dict"] = crawl_official_dictionaries(client)

        if args.source in ("all", "sales"):
            summary["sales"] = crawl_monthly_sales(
                client,
                mode=args.mode,
                start_month=args.start_month,
                end_month=args.end_month,
            )

        if args.source in ("all", "city"):
            summary["city"] = crawl_city_sales_and_attention(
                client,
                mode=args.mode,
            )

        if args.source in ("all", "climate"):
            summary["climate"] = crawl_city_climate_history(
                client,
                mode=args.mode,
            )

        if args.source == "complaints":
            summary["complaints"] = crawl_complaints(
                client,
                mode=args.mode,
                max_pages=args.max_pages,
                cutoff_date=args.cutoff_date,
                workers=args.workers,
                resume=not args.no_resume,
            )

        summary["db_table_counts"] = AutoQualityRepository.get_table_counts()
        logger.info("全部采集任务完成，汇总如下:\n%s", json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    finally:
        client.close()
        close_db()


if __name__ == "__main__":
    raise SystemExit(main())
