"""车质网（12365auto.com）官方字典与多页投诉断点续传爬虫。"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from tqdm import tqdm

from src.config import (
    BRAND_ORIGIN_MAP,
    COMPLAINT_START_DATE,
    DEFECT_DOMAIN_MAP,
    RAW_DIR,
    SERIES_BODY_GROUP_MAP,
    SERIES_CLASS_MAP,
)
from src.crawler.http_client import PoliteHttpClient
from src.db.repository import AutoQualityRepository
from src.utils.logging_setup import setup_logger
from src.utils.text_normalizer import (
    energy_macro_group,
    infer_energy_type,
    normalize_brand,
    normalize_series_key,
    strip_energy_suffix,
)

logger = setup_logger(__name__, log_file="crawler_12365auto.log")

DEFECT_JS_URL = "https://www.12365auto.com/js/cTypeInfo.js"
BRANDS_JS_URL = "https://www.12365auto.com/js/brandsHaveSeries.js"
LIST_URL_TEMPLATE = "https://www.12365auto.com/zlts/0-0-0-0-0-0_0-0-0-0-0-0-0-{page}.shtml"

RAW_DEFECT_FILE = RAW_DIR / "12365auto_defect_taxonomy.json"
RAW_BRANDS_FILE = RAW_DIR / "12365auto_brands_series.json"
RAW_COMPLAINTS_FILE = RAW_DIR / "12365auto_complaints_raw.jsonl"
CHECKPOINT_FILE = RAW_DIR / "12365auto_checkpoint.json"


def _extract_js_array(js_text: str) -> list[dict[str, Any]]:
    """从 `var xxx = [...];` 形式的官方 JS 字典中提取 JSON 数组。"""
    match = re.search(r"=\s*(\[.*\])\s*;?\s*$", js_text.strip(), re.S)
    if not match:
        raise ValueError("无法从官方 JS 文件解析 JSON 数组结构")
    return json.loads(match.group(1))


def crawl_official_dictionaries(client: PoliteHttpClient) -> dict[str, int]:
    """抓取车质网官方故障码字典（282项）与品牌车系树（4,100+车系）并入库。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    audit = AutoQualityRepository.start_audit_log("12365auto_dict", "full")

    try:
        # 1. 官方两级故障码字典 (UTF-8)
        logger.info("抓取官方故障码字典: %s", DEFECT_JS_URL)
        cti_text = client.get_text(DEFECT_JS_URL, encodings=("utf-8", "gb18030"))
        cti_data = _extract_js_array(cti_text)
        RAW_DEFECT_FILE.write_text(json.dumps(cti_data, ensure_ascii=False, indent=2), encoding="utf-8")

        defect_rows: list[dict[str, Any]] = []
        for cat in cti_data:
            cat_code = str(cat.get("value", "")).strip().upper()
            cat_name = str(cat.get("name", "")).strip()
            domain_code = str(cat.get("zf", "q")).strip().lower()
            domain_name = DEFECT_DOMAIN_MAP.get(domain_code, "综合/其他")
            for item in cat.get("items", []):
                item_id = int(item["id"])
                defect_rows.append(
                    {
                        "code": f"{cat_code}{item_id}",
                        "category_code": cat_code,
                        "category_name": cat_name,
                        "domain_code": domain_code,
                        "domain_name": domain_name,
                        "item_id": item_id,
                        "item_title": str(item.get("title", "")).strip(),
                    }
                )
        n_defects = AutoQualityRepository.upsert_defect_taxonomy(defect_rows)

        # 2. 官方品牌 -> 厂商 -> 车系树 (GB18030 优先，防止中文乱码)
        logger.info("抓取官方品牌与车系字典: %s", BRANDS_JS_URL)
        bhs_text = client.get_text(BRANDS_JS_URL, encodings=("gb18030", "utf-8"))
        bhs_data = _extract_js_array(bhs_text)
        RAW_BRANDS_FILE.write_text(json.dumps(bhs_data, ensure_ascii=False, indent=2), encoding="utf-8")

        brand_rows: dict[int, dict[str, Any]] = {}
        series_rows: dict[int, dict[str, Any]] = {}

        for top_brand in bhs_data:
            parent_id = int(top_brand["id"])
            parent_name = str(top_brand.get("name", "")).strip()
            for sub in top_brand.get("config", []):
                bid = int(sub["brandsId"])
                bname = str(sub.get("brandsName", parent_name)).strip()
                origin_code = sub.get("brandsIsInlet")
                origin_type = BRAND_ORIGIN_MAP.get(origin_code, "未知")
                norm_brand = normalize_brand(parent_name or bname)
                if norm_brand == "特斯拉" and "中国" in bname:
                    origin_type = "外资独资"
                elif norm_brand == "特斯拉" and origin_type == "进口":
                    origin_type = "外资独资"

                brand_rows[bid] = {
                    "brand_id": bid,
                    "brand_name": bname,
                    "parent_brand_id": parent_id,
                    "parent_brand_name": parent_name,
                    "normalized_brand": norm_brand,
                    "origin_code": origin_code,
                    "origin_type": origin_type,
                }

                for ser in sub.get("config", []):
                    sid = int(ser["seriesId"])
                    sname = str(ser.get("seriesName", "")).strip()
                    body_code = ser.get("seriesBelongAttr")
                    class_code = ser.get("seriesAttribute")
                    min_p = ser.get("minP")
                    max_p = ser.get("maxP")
                    try:
                        min_p_val = float(min_p) if min_p not in (None, "", 0, "0") else None
                    except (TypeError, ValueError):
                        min_p_val = None
                    try:
                        max_p_val = float(max_p) if max_p not in (None, "", 0, "0") else None
                    except (TypeError, ValueError):
                        max_p_val = None

                    nk = normalize_series_key(sname, parent_name)
                    fk = strip_energy_suffix(nk)
                    etype = infer_energy_type(series_name=sname, brand_name=parent_name)

                    series_rows[sid] = {
                        "series_id": sid,
                        "brand": bid,
                        "series_name": sname,
                        "normalized_key": nk,
                        "fallback_key": fk,
                        "body_group_code": body_code,
                        "body_group": SERIES_BODY_GROUP_MAP.get(body_code, "其他"),
                        "vehicle_class_code": class_code,
                        "vehicle_class": SERIES_CLASS_MAP.get(class_code, "其他"),
                        "energy_type": etype,
                        "energy_macro": energy_macro_group(etype),
                        "guide_min_price": min_p_val,
                        "guide_max_price": max_p_val,
                    }

        n_brands, n_series = AutoQualityRepository.upsert_brands_and_series(
            list(brand_rows.values()),
            list(series_rows.values()),
        )

        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=2,
            records_collected=n_defects + n_brands + n_series,
            status="success",
            notes=f"defects={n_defects}, brands={n_brands}, series={n_series}",
        )
        logger.info("官方字典入库完成: 故障码=%d, 厂商=%d, 车系=%d", n_defects, n_brands, n_series)
        return {"defects": n_defects, "brands": n_brands, "series": n_series}
    except Exception as exc:
        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=0,
            records_collected=0,
            records_failed=1,
            status="failed",
            notes=str(exc),
        )
        raise


def parse_complaint_list_html(html: str) -> list[dict[str, Any]]:
    """解析车质网单页投诉 HTML 表格（每页30条结构化记录）。"""
    soup = BeautifulSoup(html, "lxml")
    rows: list[dict[str, Any]] = []

    for tr in soup.select("div.tslb_b table tr")[1:]:
        tds = tr.find_all("td")
        if len(tds) < 8:
            continue

        cid_txt = tds[0].get_text(strip=True)
        if not cid_txt.isdigit():
            continue

        brand_name = tds[1].get_text(strip=True)
        series_td = tds[2]
        series_name = series_td.get_text(strip=True)

        def _to_int(val: Any) -> int | None:
            try:
                return int(val) if val is not None and str(val).isdigit() else None
            except ValueError:
                return None

        raw_brand_id = _to_int(series_td.get("bid"))
        raw_series_id = _to_int(series_td.get("sid"))
        model_id = _to_int(series_td.get("mid"))

        model_name = tds[3].get_text(" ", strip=True)
        summary_td = tds[4]
        summary_link = summary_td.find("a")
        summary = summary_link.get_text(" ", strip=True) if summary_link else summary_td.get_text(" ", strip=True)
        href = summary_link.get("href", "") if summary_link else ""
        if href.startswith("//"):
            href = "https:" + href
        elif href.startswith("/"):
            href = "https://www.12365auto.com" + href
        has_pic = summary_td.find("span", class_="pic_flag") is not None

        issue_codes_raw = (tds[5].get("data-cti") or "").strip()
        complaint_date = tds[6].get_text(strip=True)[:10]

        status_em = tds[7].find("em")
        status_img = tds[7].find("img")
        status = (
            status_em.get_text(strip=True)
            if status_em
            else (status_img.get("title", "").strip() if status_img else tds[7].get_text(strip=True))
        )

        rows.append(
            {
                "complaint_id": int(cid_txt),
                "raw_brand_id": raw_brand_id,
                "raw_brand_name": brand_name,
                "raw_series_id": raw_series_id,
                "raw_series_name": series_name,
                "model_id": model_id,
                "model_name": model_name,
                "summary": summary,
                "issue_codes_raw": issue_codes_raw,
                "has_pic": has_pic,
                "complaint_date": complaint_date,
                "status": status,
                "detail_url": href,
            }
        )
    return rows


def _load_checkpoint() -> dict[str, Any]:
    if CHECKPOINT_FILE.exists():
        try:
            return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_page": 0, "total_rows": 0, "oldest_date": None}


def _save_checkpoint(last_page: int, total_rows: int, oldest_date: str | None) -> None:
    CHECKPOINT_FILE.write_text(
        json.dumps({"last_page": last_page, "total_rows": total_rows, "oldest_date": oldest_date}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def crawl_complaints(
    client: PoliteHttpClient,
    *,
    mode: str = "sample",
    start_page: int = 1,
    max_pages: int | None = None,
    cutoff_date: str = COMPLAINT_START_DATE,
    workers: int = 4,
    batch_pages: int = 20,
    resume: bool = True,
    raw_file: Path = RAW_COMPLAINTS_FILE,
) -> dict[str, Any]:
    """分批并发抓取车质网投诉列表，支持断点续传、原始 JSONL 留档与增量入库。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    audit = AutoQualityRepository.start_audit_log("12365auto_complaints", mode)

    if mode == "sample" and max_pages is None:
        max_pages = 10  # 演示模式默认 10 页 = 300 条，约 3~5 秒完成
        resume = False

    ckpt = _load_checkpoint() if (resume and mode == "full") else {"last_page": 0, "total_rows": 0, "oldest_date": None}
    current_page = max(start_page, int(ckpt["last_page"]) + 1) if resume and mode == "full" else start_page
    end_page = (start_page + max_pages - 1) if max_pages is not None else 15000

    total_fetched_pages = 0
    total_records = 0
    total_failed_pages = 0
    oldest_date_seen: str | None = ckpt.get("oldest_date")
    reached_cutoff = False

    # 演示模式写入独立样本文件，不污染全量断点文件
    target_jsonl = raw_file if mode == "full" else (RAW_DIR / "12365auto_complaints_sample.jsonl")
    open_mode = "a" if (mode == "full" and resume and current_page > 1 and target_jsonl.exists()) else "w"

    logger.info(
        "启动车质网投诉爬虫 | mode=%s | pages=%d..%d | cutoff=%s | workers=%d",
        mode, current_page, end_page, cutoff_date, workers,
    )

    def _fetch_one(page_num: int) -> tuple[int, list[dict[str, Any]] | None, str | None]:
        url = LIST_URL_TEMPLATE.format(page=page_num)
        try:
            html = client.get_text(url, encodings=("utf-8", "gb18030"))
            parsed = parse_complaint_list_html(html)
            return page_num, parsed, None
        except Exception as exc:
            return page_num, None, str(exc)

    try:
        pbar = tqdm(desc=f"12365auto ({mode})", unit="page")
        with target_jsonl.open(open_mode, encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                while current_page <= end_page and not reached_cutoff:
                    batch_end = min(current_page + batch_pages - 1, end_page)
                    page_nums = list(range(current_page, batch_end + 1))

                    futures = {executor.submit(_fetch_one, p): p for p in page_nums}
                    page_results: dict[int, list[dict[str, Any]]] = {}

                    for fut in as_completed(futures):
                        pnum, rows, err = fut.result()
                        if err is not None or rows is None:
                            total_failed_pages += 1
                            logger.warning("第 %d 页抓取失败: %s", pnum, err)
                        else:
                            page_results[pnum] = rows
                            total_fetched_pages += 1
                        pbar.update(1)

                    batch_records: list[dict[str, Any]] = []
                    last_ok_page = current_page - 1

                    for pnum in page_nums:
                        rows = page_results.get(pnum, [])
                        if not rows:
                            continue
                        last_ok_page = pnum
                        dates = [r["complaint_date"] for r in rows if r.get("complaint_date")]
                        if dates:
                            min_d = min(dates)
                            if oldest_date_seen is None or min_d < oldest_date_seen:
                                oldest_date_seen = min_d

                        # 过滤超出截止时间之前的记录
                        in_range = [r for r in rows if not cutoff_date or r["complaint_date"] >= cutoff_date]
                        batch_records.extend(in_range)

                        # 若整页最大日期已早于截止日期，则停止继续翻页
                        if cutoff_date and dates and max(dates) < cutoff_date:
                            reached_cutoff = True
                            break

                    if batch_records:
                        for rec in batch_records:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        AutoQualityRepository.upsert_complaints(batch_records)
                        total_records += len(batch_records)

                    if mode == "full" and last_ok_page >= current_page:
                        _save_checkpoint(
                            last_ok_page,
                            int(ckpt.get("total_rows", 0)) + total_records,
                            oldest_date_seen,
                        )

                    pbar.set_postfix(records=total_records, oldest=oldest_date_seen or "-")
                    current_page = batch_end + 1
        pbar.close()

        status = "success" if total_failed_pages == 0 else "partial"
        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=total_fetched_pages,
            records_collected=total_records,
            records_failed=total_failed_pages,
            status=status,
            notes=f"oldest_date={oldest_date_seen}, cutoff={cutoff_date}, reached_cutoff={reached_cutoff}",
        )
        logger.info(
            "车质网投诉抓取完成 | 页数=%d | 记录=%d | 失败页=%d | 最早日期=%s",
            total_fetched_pages, total_records, total_failed_pages, oldest_date_seen,
        )
        return {
            "pages_fetched": total_fetched_pages,
            "records_collected": total_records,
            "failed_pages": total_failed_pages,
            "oldest_date": oldest_date_seen,
            "raw_file": str(target_jsonl),
        }
    except Exception as exc:
        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=total_fetched_pages,
            records_collected=total_records,
            records_failed=total_failed_pages + 1,
            status="failed",
            notes=str(exc),
        )
        raise
