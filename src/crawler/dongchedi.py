"""懂车帝公开月度销量、指导价/终端价与新能源分类爬虫（2023-10 ~ 2026-10）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.config import (
    ANALYSIS_END_MONTH,
    ANALYSIS_START_MONTH,
    CHINA_CITY_PROFILES,
    DCD_ENERGY_TYPE_MAP,
    DCD_OUTTER_TYPE_MAP,
    RAW_DIR,
)
from src.crawler.http_client import PoliteHttpClient
from src.db.repository import AutoQualityRepository
from src.utils.logging_setup import setup_logger
from src.utils.text_normalizer import energy_macro_group, infer_energy_type, parse_price_range

logger = setup_logger(__name__, log_file="crawler_dongchedi.log")

DCD_RANK_API = "https://www.dongchedi.com/motor/pc/car/rank_data"
RAW_SALES_FILE = RAW_DIR / "dongchedi_monthly_sales_raw.jsonl"


def generate_month_list(start_ym: str, end_ym: str) -> list[str]:
    """生成闭区间年月列表，如 ['2023-10', '2023-11', ..., '2026-10']。"""
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    months: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _fetch_rank_pages(
    client: PoliteHttpClient,
    month_compact: str,
    new_energy_type: str = "",
    page_size: int = 100,
    max_items: int = 1200,
) -> list[dict[str, Any]]:
    """分页抓取指定月份与能源过滤条件下的全部榜单记录。"""
    items: list[dict[str, Any]] = []
    offset = 0
    while offset < max_items:
        params = {
            "aid": 1839,
            "app_name": "auto_web_pc",
            "city_name": "北京",
            "count": page_size,
            "offset": offset,
            "month": month_compact,
            "new_energy_type": new_energy_type,
            "rank_data_type": 11,
            "brand_id": "",
            "price": "",
            "manufacturer": "",
            "outter_detail_type": "",
            "nation": 0,
        }
        payload = client.get_json(DCD_RANK_API, params=params)
        data = payload.get("data") or {}
        batch = data.get("list") or []
        if not batch:
            break
        items.extend(batch)
        paging = data.get("paging") or {}
        if not paging.get("has_more"):
            break
        offset += page_size
    # 按 series_id 去重（防止翻页边界重复）
    deduped: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for it in items:
        sid = it.get("series_id")
        if sid is not None and int(sid) not in seen_ids:
            seen_ids.add(int(sid))
            deduped.append(it)
    return deduped


def _fetch_energy_lookup_for_month(client: PoliteHttpClient, month_compact: str) -> dict[int, str]:
    """按懂车帝官方 new_energy_type (1/2/3/4) 精确标注该月各车系的新能源分类。"""
    lookup: dict[int, str] = {}
    # 顺序：纯电动(1) -> 插电混动(2) -> 增程式(3) -> 油电混动(4)
    for code, label in DCD_ENERGY_TYPE_MAP.items():
        rows = _fetch_rank_pages(client, month_compact, new_energy_type=code, page_size=100, max_items=600)
        for item in rows:
            sid = item.get("series_id")
            if sid is not None and int(sid) not in lookup:
                lookup[int(sid)] = label
    return lookup


def crawl_monthly_sales(
    client: PoliteHttpClient,
    *,
    mode: str = "sample",
    start_month: str = ANALYSIS_START_MONTH,
    end_month: str = ANALYSIS_END_MONTH,
    raw_file: Path = RAW_SALES_FILE,
) -> dict[str, Any]:
    """抓取懂车帝连续月度销量、终端经销商报价及新能源分类，并入库 Peewee。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    audit = AutoQualityRepository.start_audit_log("dongchedi_sales", mode)

    months = generate_month_list(start_month, end_month)
    if mode == "sample":
        # 演示模式抓取最近 2 个月（约 1,200 条记录，仅需 ~8 秒）
        months = months[-2:]

    target_jsonl = raw_file if mode == "full" else (RAW_DIR / "dongchedi_monthly_sales_sample.jsonl")
    logger.info("启动懂车帝月度销量爬虫 | mode=%s | 月份数=%d (%s ~ %s)", mode, len(months), months[0], months[-1])

    all_records: list[dict[str, Any]] = []
    global_energy_cache: dict[int, str] = {}
    pages_fetched = 0
    failed_months = 0

    try:
        # 选取 5 个均匀分布的历史锚点月份（含首尾）构建高覆盖率能源类型字典
        if len(months) <= 5:
            anchor_indices = list(range(len(months)))
        else:
            step = (len(months) - 1) / 4
            anchor_indices = sorted({round(i * step) for i in range(5)})
        for idx in anchor_indices:
            ym_compact = months[idx].replace("-", "")
            try:
                month_energy = _fetch_energy_lookup_for_month(client, ym_compact)
                global_energy_cache.update(month_energy)
                pages_fetched += 8
            except Exception as exc:
                logger.warning("锚点月份 %s 能源分类获取失败: %s", months[idx], exc)

        logger.info("能源类型锚点字典构建完成，已覆盖 %d 个新能源/混动车系", len(global_energy_cache))

        with target_jsonl.open("w", encoding="utf-8") as fout:
            for ym in tqdm(months, desc=f"Dongchedi sales ({mode})", unit="month"):
                ym_compact = ym.replace("-", "")
                try:
                    raw_list = _fetch_rank_pages(client, ym_compact, new_energy_type="", page_size=100, max_items=1200)
                    pages_fetched += max(1, (len(raw_list) + 99) // 100)
                except Exception as exc:
                    failed_months += 1
                    logger.warning("月份 %s 销量抓取失败: %s", ym, exc)
                    continue

                month_records: list[dict[str, Any]] = []
                for item in raw_list:
                    dcd_sid = item.get("series_id")
                    if dcd_sid is None:
                        continue
                    dcd_sid = int(dcd_sid)
                    sname = str(item.get("series_name", "")).strip()
                    bname = str(item.get("brand_name", "")).strip()
                    sbname = str(item.get("sub_brand_name", bname)).strip()

                    g_min = item.get("min_price")
                    g_max = item.get("max_price")
                    g_min = float(g_min) if g_min not in (None, "", 0) else None
                    g_max = float(g_max) if g_max not in (None, "", 0) else None

                    d_min, d_max = parse_price_range(item.get("dealer_price"))
                    if g_min is None:
                        g_min, g_max = parse_price_range(item.get("price"))

                    # 计算终端降价金额与折扣率（过滤异常负折扣/极端畸变值）
                    discount_amt: float | None = None
                    discount_rate: float | None = None
                    if g_min and d_min and g_min > 0:
                        diff = round(g_min - d_min, 3)
                        rate = round(diff / g_min, 4)
                        if -0.2 <= rate <= 0.65:
                            discount_amt = diff
                            discount_rate = rate

                    dcd_tag = global_energy_cache.get(dcd_sid)
                    etype = infer_energy_type(series_name=sname, brand_name=bname, dcd_energy_tag=dcd_tag)
                    emacro = energy_macro_group(etype)

                    odt = item.get("outter_detail_type")
                    odt_int = int(odt) if odt is not None else None
                    body_class = DCD_OUTTER_TYPE_MAP.get(odt_int, "其他") if odt_int is not None else "未知"

                    rec = {
                        "dcd_series_id": dcd_sid,
                        "year_month": ym,
                        "dcd_brand_name": bname,
                        "dcd_sub_brand_name": sbname,
                        "dcd_series_name": sname,
                        "sales_count": int(item.get("count", 0) or 0),
                        "rank": item.get("rank"),
                        "last_rank": item.get("last_rank"),
                        "guide_min_price": g_min,
                        "guide_max_price": g_max,
                        "dealer_min_price": d_min,
                        "dealer_max_price": d_max,
                        "discount_amount": discount_amt,
                        "discount_rate": discount_rate,
                        "energy_type": etype,
                        "energy_macro": emacro,
                        "outter_detail_type": odt_int,
                        "body_class": body_class,
                        "car_review_count": int(item.get("car_review_count", 0) or 0),
                    }
                    month_records.append(rec)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

                fout.flush()
                all_records.extend(month_records)

        ingest_stats = AutoQualityRepository.upsert_monthly_sales(all_records)
        match_rate = (ingest_stats["matched"] / ingest_stats["inserted"] * 100) if ingest_stats["inserted"] else 0.0

        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=pages_fetched,
            records_collected=ingest_stats["inserted"],
            records_failed=failed_months,
            status="success" if failed_months == 0 else "partial",
            notes=f"months={len(months)}, matched={ingest_stats['matched']}, match_rate={match_rate:.1f}%",
        )
        logger.info(
            "懂车帝销量抓取并入库完成 | 记录=%d | 跨源匹配=%d (%.1f%%) | 失败月=%d",
            ingest_stats["inserted"], ingest_stats["matched"], match_rate, failed_months,
        )
        return {
            "months_crawled": len(months) - failed_months,
            "records_collected": ingest_stats["inserted"],
            "matched": ingest_stats["matched"],
            "match_rate_pct": round(match_rate, 2),
            "raw_file": str(target_jsonl),
        }
    except Exception as exc:
        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=pages_fetched,
            records_collected=len(all_records),
            records_failed=failed_months + 1,
            status="failed",
            notes=str(exc),
        )
        raise


def _fetch_city_rank_pages(
    client: PoliteHttpClient,
    city_name: str,
    rank_data_type: int,
    month_compact: str = "202610",
    page_size: int = 100,
    max_items: int = 600,
) -> list[dict[str, Any]]:
    """分页抓取指定城市的本地销量(rdt=64)或日均关注度(rdt=1)榜单。"""
    items: list[dict[str, Any]] = []
    offset = 0
    while offset < max_items:
        params = {
            "aid": 1839,
            "app_name": "auto_web_pc",
            "city_name": city_name,
            "count": page_size,
            "offset": offset,
            "month": month_compact,
            "new_energy_type": "",
            "rank_data_type": rank_data_type,
            "brand_id": "",
            "price": "",
            "manufacturer": "",
            "outter_detail_type": "",
            "nation": 0,
        }
        payload = client.get_json(DCD_RANK_API, params=params)
        data = payload.get("data") or {}
        batch = data.get("list") or []
        if not batch:
            break
        items.extend(batch)
        paging = data.get("paging") or {}
        if not paging.get("has_more"):
            break
        offset += page_size
    # 按 series_id 去重（防止翻页边界重复）
    deduped: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for it in items:
        sid = it.get("series_id")
        if sid is not None and int(sid) not in seen_ids:
            seen_ids.add(int(sid))
            deduped.append(it)
    return deduped


def _build_energy_cache_from_db_or_api(client: PoliteHttpClient) -> dict[int, str]:
    """优先复用数据库已标注的懂车帝能源类型字典，避免重复请求。"""
    from src.db.models import MonthlySale

    cache: dict[int, str] = {
        r.dcd_series_id: r.energy_type
        for r in MonthlySale.select(MonthlySale.dcd_series_id, MonthlySale.energy_type).distinct()
        if r.energy_type
    }
    if len(cache) < 200:
        cache.update(_fetch_energy_lookup_for_month(client, "202610"))
    return cache


def _compute_price_and_discount(item: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    g_min = item.get("min_price")
    g_max = item.get("max_price")
    g_min = float(g_min) if g_min not in (None, "", 0) else None
    g_max = float(g_max) if g_max not in (None, "", 0) else None
    d_min, d_max = parse_price_range(item.get("dealer_price"))
    if g_min is None:
        g_min, g_max = parse_price_range(item.get("price"))

    disc_amt: float | None = None
    disc_rate: float | None = None
    if g_min and d_min and g_min > 0:
        diff = round(g_min - d_min, 3)
        rate = round(diff / g_min, 4)
        if -0.2 <= rate <= 0.65:
            disc_amt = diff
            disc_rate = rate
    return g_min, g_max, d_min, d_max, disc_amt, disc_rate


def crawl_city_sales_and_attention(
    client: PoliteHttpClient,
    *,
    mode: str = "sample",
    month_compact: str = "202610",
) -> dict[str, Any]:
    """礼貌抓取中国 36 个代表性城市的本地零售销量(rdt=64)与日均关注度(rdt=1)并入库。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    AutoQualityRepository.upsert_city_profiles(CHINA_CITY_PROFILES)

    cities = [str(c["city_name"]) for c in CHINA_CITY_PROFILES]
    if mode == "sample":
        cities = ["北京", "上海", "广州", "哈尔滨"]

    audit = AutoQualityRepository.start_audit_log("dongchedi_city_spatiotemporal", mode)
    energy_cache = _build_energy_cache_from_db_or_api(client)

    sales_file = RAW_DIR / ("dongchedi_city_sales_raw.jsonl" if mode == "full" else "dongchedi_city_sales_sample.jsonl")
    attn_file = RAW_DIR / ("dongchedi_city_attention_raw.jsonl" if mode == "full" else "dongchedi_city_attention_sample.jsonl")

    all_city_sales: list[dict[str, Any]] = []
    all_city_attn: list[dict[str, Any]] = []
    pages_fetched = 0
    failed = 0

    logger.info("启动懂车帝 36 城空间销量与关注度爬虫 | mode=%s | 城市数=%d", mode, len(cities))

    try:
        with sales_file.open("w", encoding="utf-8") as fs, attn_file.open("w", encoding="utf-8") as fa:
            for city in tqdm(cities, desc=f"Dongchedi cities ({mode})", unit="city"):
                # 1. 本地零售销量 (rdt=64，修复截断后可抓全城全部上榜车系)
                try:
                    raw_s = _fetch_city_rank_pages(client, city, rank_data_type=64, month_compact=month_compact, page_size=100, max_items=600)
                    pages_fetched += max(1, (len(raw_s) + 99) // 100)
                    for idx, item in enumerate(raw_s, start=1):
                        dcd_sid = item.get("series_id")
                        if dcd_sid is None:
                            continue
                        dcd_sid = int(dcd_sid)
                        sname = str(item.get("series_name", "")).strip()
                        bname = str(item.get("brand_name", "")).strip()
                        g_min, g_max, d_min, d_max, disc_amt, disc_rate = _compute_price_and_discount(item)
                        etype = infer_energy_type(series_name=sname, brand_name=bname, dcd_energy_tag=energy_cache.get(dcd_sid))
                        odt = item.get("outter_detail_type")
                        body_class = DCD_OUTTER_TYPE_MAP.get(int(odt), "其他") if odt is not None else "未知"
                        rec = {
                            "city_name": city,
                            "dcd_series_id": dcd_sid,
                            "dcd_brand_name": bname,
                            "dcd_series_name": sname,
                            "local_sales": int(item.get("count", 0) or 0),
                            "city_rank": item.get("rank") or idx,
                            "guide_min_price": g_min,
                            "guide_max_price": g_max,
                            "dealer_min_price": d_min,
                            "dealer_max_price": d_max,
                            "discount_amount": disc_amt,
                            "discount_rate": disc_rate,
                            "energy_type": etype,
                            "energy_macro": energy_macro_group(etype),
                            "body_class": body_class,
                        }
                        all_city_sales.append(rec)
                        fs.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except Exception as exc:
                    failed += 1
                    logger.warning("城市 %s 本地销量抓取失败: %s", city, exc)

                # 2. 城市线上日均关注度 (rdt=1)
                try:
                    raw_a = _fetch_city_rank_pages(client, city, rank_data_type=1, month_compact=month_compact, page_size=100, max_items=600)
                    pages_fetched += max(1, (len(raw_a) + 99) // 100)
                    for idx, item in enumerate(raw_a, start=1):
                        dcd_sid = item.get("series_id")
                        if dcd_sid is None:
                            continue
                        dcd_sid = int(dcd_sid)
                        sname = str(item.get("series_name", "")).strip()
                        bname = str(item.get("brand_name", "")).strip()
                        g_min, _, d_min, _, _, disc_rate = _compute_price_and_discount(item)
                        etype = infer_energy_type(series_name=sname, brand_name=bname, dcd_energy_tag=energy_cache.get(dcd_sid))
                        rec = {
                            "city_name": city,
                            "dcd_series_id": dcd_sid,
                            "dcd_brand_name": bname,
                            "dcd_series_name": sname,
                            "daily_attention": int(item.get("count", 0) or 0),
                            "attention_rank": item.get("rank") or idx,
                            "energy_type": etype,
                            "energy_macro": energy_macro_group(etype),
                            "guide_min_price": g_min,
                            "dealer_min_price": d_min,
                            "discount_rate": disc_rate,
                        }
                        all_city_attn.append(rec)
                        fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except Exception as exc:
                    failed += 1
                    logger.warning("城市 %s 日均关注度抓取失败: %s", city, exc)

        s_res = AutoQualityRepository.upsert_city_sales(all_city_sales)
        a_res = AutoQualityRepository.upsert_city_attentions(all_city_attn)

        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=pages_fetched,
            records_collected=s_res["inserted"] + a_res["inserted"],
            records_failed=failed,
            status="success" if failed == 0 else "partial",
            notes=f"cities={len(cities)}, city_sales={s_res['inserted']}, city_attention={a_res['inserted']}",
        )
        logger.info(
            "懂车帝 36 城空间数据入库完成 | 城市销量=%d (匹配%d) | 城市关注度=%d (匹配%d) | 失败=%d",
            s_res["inserted"], s_res["matched"], a_res["inserted"], a_res["matched"], failed,
        )
        return {
            "cities": len(cities),
            "city_sales": s_res,
            "city_attention": a_res,
            "failed": failed,
        }
    except Exception as exc:
        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=pages_fetched,
            records_collected=len(all_city_sales) + len(all_city_attn),
            records_failed=failed + 1,
            status="failed",
            notes=str(exc),
        )
        raise
