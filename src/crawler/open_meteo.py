"""Open-Meteo 官方历史气象开放 API 批量爬虫（80 城 × 近 3 年逐日真实气温/极低温/日照，约 9 万行）。

使用 Open-Meteo 官方文档支持的多坐标批量查询接口（每次 10 城，仅需 8 次礼貌请求即可零 429 完成全部 80 城采集）。
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from tqdm import tqdm

from src.city_catalog import CHINA_80_CITIES
from src.config import RAW_DIR
from src.crawler.http_client import PoliteHttpClient
from src.db.models import CityClimateDaily, CityProfile, db
from src.db.repository import AutoQualityRepository
from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__, log_file="crawler_open_meteo.log")

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _classify_climate_zone(jan_mean_temp: float) -> str:
    if jan_mean_temp <= -10.0:
        return "严寒区"
    if jan_mean_temp <= 1.0:
        return "寒冷区"
    if jan_mean_temp <= 8.0:
        return "温和区"
    return "温暖区"


def crawl_city_climate_history(
    client: PoliteHttpClient,
    *,
    mode: str = "full",
    start_date: str = "2023-10-01",
    end_date: str = "2026-10-31",
    batch_size: int = 10,
) -> dict[str, Any]:
    """通过 Open-Meteo 官方批量坐标接口抓取 80 城近 3 年逐日气象数据并校准回写 CityProfile。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    AutoQualityRepository.upsert_city_profiles(CHINA_80_CITIES)

    cities = CHINA_80_CITIES if mode == "full" else CHINA_80_CITIES[:4]
    # 增量断点续传：跳过数据库中已完整入库 (>=1000天) 的城市
    if mode == "full":
        from peewee import fn

        done_cities = {
            row.city_id
            for row in CityClimateDaily.select(CityClimateDaily.city_id)
            .group_by(CityClimateDaily.city_id)
            .having(fn.COUNT(CityClimateDaily.id) >= 1000)
        }
        cities = [c for c in cities if str(c["city_name"]) not in done_cities]
        if not cities:
            logger.info("80 城 Open-Meteo 气象数据已全部完整入库，无需重复采集。")
            return {"cities": 80, "daily_rows": CityClimateDaily.select().count(), "failed_batches": 0}

    audit = AutoQualityRepository.start_audit_log("open_meteo_climate", mode)
    out_file = RAW_DIR / ("open_meteo_80cities_daily.jsonl" if mode == "full" else "open_meteo_sample_daily.jsonl")

    total_rows = 0
    failed_batches = 0
    batches = [cities[i : i + batch_size] for i in range(0, len(cities), batch_size)]
    logger.info(
        "启动 Open-Meteo 批量历史气象爬虫 | mode=%s | 待抓城市=%d (%d 批次) | 区间=%s~%s",
        mode, len(cities), len(batches), start_date, end_date,
    )

    try:
        open_mode = "a" if (mode == "full" and out_file.exists()) else "w"
        with out_file.open(open_mode, encoding="utf-8") as fout:
            for batch in tqdm(batches, desc=f"Open-Meteo ({mode})", unit="batch"):
                lats = ",".join(str(c["latitude"]) for c in batch)
                lons = ",".join(str(c["longitude"]) for c in batch)
                params = {
                    "latitude": lats,
                    "longitude": lons,
                    "start_date": start_date,
                    "end_date": end_date,
                    "daily": "temperature_2m_mean,temperature_2m_min,temperature_2m_max,sunshine_duration",
                    "timezone": "Asia/Shanghai",
                }
                try:
                    raw_payload = client.get_json(OPEN_METEO_ARCHIVE_URL, params=params)
                    # 单城市返回 dict，多城市返回 list[dict]
                    payload_list = raw_payload if isinstance(raw_payload, list) else [raw_payload]
                except Exception as exc:
                    failed_batches += 1
                    logger.warning("Open-Meteo 批次抓取失败 (%s): %s", [c["city_name"] for c in batch], exc)
                    continue

                for c, payload in zip(batch, payload_list):
                    cname = str(c["city_name"])
                    daily = payload.get("daily") or {}
                    times = daily.get("time") or []
                    t_mean = daily.get("temperature_2m_mean") or []
                    t_min = daily.get("temperature_2m_min") or []
                    t_max = daily.get("temperature_2m_max") or []
                    sun_sec = daily.get("sunshine_duration") or []

                    records: list[dict[str, Any]] = []
                    jan_temps: list[float] = []
                    all_mins: list[float] = []
                    all_sun_h: list[float] = []
                    severe_cold_days = 0

                    for dt_str, tm, tn, tx, ss in zip(times, t_mean, t_min, t_max, sun_sec):
                        if tm is None or tn is None:
                            continue
                        tm_f = round(float(tm), 2)
                        tn_f = round(float(tn), 2)
                        tx_f = round(float(tx), 2) if tx is not None else tm_f
                        sun_h = round(float(ss) / 3600.0, 2) if ss is not None else 0.0

                        if dt_str[5:7] == "01":
                            jan_temps.append(tm_f)
                        all_mins.append(tn_f)
                        all_sun_h.append(sun_h)
                        if tn_f <= -10.0:
                            severe_cold_days += 1

                        records.append(
                            {
                                "city": cname,
                                "obs_date": date.fromisoformat(dt_str),
                                "year_month": dt_str[:7],
                                "temp_mean_c": tm_f,
                                "temp_min_c": tn_f,
                                "temp_max_c": tx_f,
                                "sunshine_hours": sun_h,
                            }
                        )
                        fout.write(
                            json.dumps(
                                {
                                    "city_name": cname,
                                    "obs_date": dt_str,
                                    "temp_mean_c": tm_f,
                                    "temp_min_c": tn_f,
                                    "temp_max_c": tx_f,
                                    "sunshine_hours": sun_h,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                    fout.flush()
                    if records:
                        with db.atomic():
                            for i in range(0, len(records), 500):
                                CityClimateDaily.insert_many(records[i : i + 500]).on_conflict_replace().execute()

                            jan_avg = round(sum(jan_temps) / len(jan_temps), 2) if jan_temps else float(c["jan_avg_temp_c"])
                            winter_min = round(min(all_mins), 2) if all_mins else jan_avg - 5.0
                            years_span = max(1.0, len(records) / 365.25)
                            annual_cold_days = round(severe_cold_days / years_span, 1)
                            annual_sun = round(sum(all_sun_h) / years_span, 1)

                            CityProfile.update(
                                jan_avg_temp_c=jan_avg,
                                winter_min_temp_c=winter_min,
                                days_below_minus10c=annual_cold_days,
                                annual_sunshine_hours=annual_sun,
                                climate_zone=_classify_climate_zone(jan_avg),
                            ).where(CityProfile.city_name == cname).execute()

                        total_rows += len(records)

        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=len(batches) - failed_batches,
            records_collected=total_rows,
            records_failed=failed_batches,
            status="success" if failed_batches == 0 else "partial",
            notes=f"cities={len(cities)}, daily_rows={total_rows}, range={start_date}~{end_date}",
        )
        logger.info("Open-Meteo 气象爬虫完成 | 城市=%d | 逐日记录=%d | 失败批=%d", len(cities), total_rows, failed_batches)
        return {"cities": len(cities), "daily_rows": total_rows, "failed_batches": failed_batches}
    except Exception as exc:
        AutoQualityRepository.finish_audit_log(
            audit,
            pages_fetched=0,
            records_collected=total_rows,
            records_failed=failed_batches + 1,
            status="failed",
            notes=str(exc),
        )
        raise
