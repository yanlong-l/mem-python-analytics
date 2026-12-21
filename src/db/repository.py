"""Peewee ORM 数据仓库与 ETL 入库/跨源匹配/分析查询层。"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Iterable

import pandas as pd
import peewee as pw

from src.config import CHINA_CITY_PROFILES, COMPLAINT_STATUS_STAGE
from src.db.models import (
    Brand,
    CarSeries,
    CityAttention,
    CityClimateDaily,
    CityProfile,
    CitySale,
    Complaint,
    ComplaintDefect,
    CrawlAuditLog,
    DefectTaxonomy,
    MonthlySale,
    db,
)
from src.utils.logging_setup import setup_logger
from src.utils.text_normalizer import (
    energy_macro_group,
    extract_model_year,
    infer_energy_type,
    normalize_brand,
    normalize_series_key,
    strip_energy_suffix,
)

logger = setup_logger(__name__)


def _chunked(items: list[dict[str, Any]], size: int = 500) -> Iterable[list[dict[str, Any]]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class AutoQualityRepository:
    """封装所有 Peewee ORM 批量写入、跨源车系对齐与 Pandas 桥接查询。"""

    # ------------------------------------------------------------------
    # 1. 字典与基础维度表入库
    # ------------------------------------------------------------------
    @staticmethod
    def upsert_defect_taxonomy(rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with db.atomic():
            for batch in _chunked(rows, 200):
                DefectTaxonomy.insert_many(batch).on_conflict_replace().execute()
        return len(rows)

    @staticmethod
    def upsert_brands_and_series(
        brand_rows: list[dict[str, Any]],
        series_rows: list[dict[str, Any]],
    ) -> tuple[int, int]:
        with db.atomic():
            for batch in _chunked(brand_rows, 300):
                Brand.insert_many(batch).on_conflict_replace().execute()
            for batch in _chunked(series_rows, 300):
                CarSeries.insert_many(batch).on_conflict_replace().execute()
        return len(brand_rows), len(series_rows)

    # ------------------------------------------------------------------
    # 2. 懂车帝月度销量入库 + 跨源车系智能匹配 + 能源类型回写
    # ------------------------------------------------------------------
    @staticmethod
    def build_series_lookup() -> tuple[
        dict[tuple[str, str], int],
        dict[str, list[int]],
        dict[tuple[str, str], int],
        dict[str, list[tuple[str, int]]],
    ]:
        """构建四级内存索引，加速 懂车帝 <-> 车质网 跨源车系关联。"""
        brand_key_map: dict[tuple[str, str], int] = {}
        global_key_map: dict[str, list[int]] = {}
        brand_fallback_map: dict[tuple[str, str], int] = {}
        brand_series_list: dict[str, list[tuple[str, int]]] = {}

        query = CarSeries.select(
            CarSeries.series_id,
            CarSeries.normalized_key,
            CarSeries.fallback_key,
            Brand.normalized_brand,
            Brand.origin_code,
        ).join(Brand)

        # 按 origin_code 降序排列：优先匹配 自主(4) > 合资(3) > 进口(0)，
        # 防止华晨宝马3系/5系等国产合资主力车系被误关联到宝马(进口)同名条目！
        rows_sorted = sorted(query.namedtuples(), key=lambda x: (x.origin_code if x.origin_code is not None else -1), reverse=True)

        for s in rows_sorted:
            nb = s.normalized_brand
            nk = s.normalized_key
            fk = s.fallback_key
            if nb and nk:
                brand_key_map.setdefault((nb, nk), s.series_id)
                brand_series_list.setdefault(nb, []).append((nk, s.series_id))
            if nk:
                global_key_map.setdefault(nk, []).append(s.series_id)
            if nb and fk:
                brand_fallback_map.setdefault((nb, fk), s.series_id)

        return brand_key_map, global_key_map, brand_fallback_map, brand_series_list

    @classmethod
    def upsert_monthly_sales(cls, raw_sales: list[dict[str, Any]]) -> dict[str, int]:
        """批量写入懂车帝月度销量，并自动关联 CarSeries 外键与回写能源类型。"""
        if not raw_sales:
            return {"inserted": 0, "matched": 0, "unmatched": 0}

        brand_key_map, global_key_map, brand_fallback_map, brand_series_list = cls.build_series_lookup()

        records: list[dict[str, Any]] = []
        series_energy_updates: dict[int, tuple[str, int]] = {}
        matched_cnt = 0
        unmatched_cnt = 0

        for row in raw_sales:
            nb = normalize_brand(row.get("dcd_brand_name") or row.get("dcd_sub_brand_name"))
            nk = normalize_series_key(row.get("dcd_series_name"), row.get("dcd_brand_name"))
            fk = strip_energy_suffix(nk)

            # 四级匹配优先级：
            # 1.(标准品牌+标准车系键) 2.(标准品牌+去能源后缀键)
            # 3.(同品牌前缀包含，如 赛那 -> 赛那sienna) 4.(全库唯一车系键)
            matched_sid = brand_key_map.get((nb, nk))
            if matched_sid is None and fk:
                matched_sid = brand_fallback_map.get((nb, fk))
            if matched_sid is None and nb and len(fk) >= 2:
                candidates = [
                    (cand_k, cand_sid)
                    for cand_k, cand_sid in brand_series_list.get(nb, [])
                    if cand_k.startswith(fk) or fk.startswith(cand_k)
                ]
                if candidates:
                    # 优先选键长度最接近的车系
                    candidates.sort(key=lambda item: abs(len(item[0]) - len(fk)))
                    matched_sid = candidates[0][1]
            if matched_sid is None and nk and len(global_key_map.get(nk, [])) == 1:
                matched_sid = global_key_map[nk][0]

            if matched_sid is not None:
                matched_cnt += 1
                # 记录车系与懂车帝ID及能源类型映射（用于增强 CarSeries 维度表）
                series_energy_updates[matched_sid] = (
                    row.get("energy_type", "传统燃油"),
                    int(row["dcd_series_id"]),
                )
            else:
                unmatched_cnt += 1

            records.append(
                {
                    "dcd_series_id": int(row["dcd_series_id"]),
                    "series": matched_sid,
                    "year_month": row["year_month"],
                    "dcd_brand_name": row.get("dcd_brand_name", ""),
                    "dcd_sub_brand_name": row.get("dcd_sub_brand_name", ""),
                    "dcd_series_name": row.get("dcd_series_name", ""),
                    "normalized_brand": nb,
                    "normalized_key": nk,
                    "sales_count": int(row.get("sales_count", 0)),
                    "rank": row.get("rank"),
                    "last_rank": row.get("last_rank"),
                    "guide_min_price": row.get("guide_min_price"),
                    "guide_max_price": row.get("guide_max_price"),
                    "dealer_min_price": row.get("dealer_min_price"),
                    "dealer_max_price": row.get("dealer_max_price"),
                    "discount_amount": row.get("discount_amount"),
                    "discount_rate": row.get("discount_rate"),
                    "energy_type": row.get("energy_type", "传统燃油"),
                    "energy_macro": row.get("energy_macro", "传统燃油"),
                    "outter_detail_type": row.get("outter_detail_type"),
                    "body_class": row.get("body_class", "未知"),
                    "car_review_count": int(row.get("car_review_count", 0) or 0),
                }
            )

        with db.atomic():
            for batch in _chunked(records, 500):
                MonthlySale.insert_many(batch).on_conflict_replace().execute()

            # 将懂车帝权威能源类型与 dcd_series_id 回写到 CarSeries 维度表
            for sid, (etype, dcd_id) in series_energy_updates.items():
                CarSeries.update(
                    energy_type=etype,
                    energy_macro=energy_macro_group(etype),
                    dcd_series_id=dcd_id,
                ).where(CarSeries.series_id == sid).execute()

        return {"inserted": len(records), "matched": matched_cnt, "unmatched": unmatched_cnt}

    # ------------------------------------------------------------------
    # 3. 车质网投诉明细与多对多故障码桥表批量入库
    # ------------------------------------------------------------------
    @staticmethod
    def upsert_complaints(raw_complaints: list[dict[str, Any]]) -> dict[str, int]:
        """批量写入投诉事实表及 ComplaintDefect 桥表。"""
        if not raw_complaints:
            return {"complaints": 0, "defect_links": 0}

        # 预加载已存在的 CarSeries 与 DefectTaxonomy，避免外键冲突与重复查询
        existing_series: dict[int, tuple[str, str]] = {
            s.series_id: (s.energy_type, s.series_name)
            for s in CarSeries.select(CarSeries.series_id, CarSeries.energy_type, CarSeries.series_name)
        }
        defect_domains: dict[str, str] = {
            d.code: d.domain_code
            for d in DefectTaxonomy.select(DefectTaxonomy.code, DefectTaxonomy.domain_code)
        }

        complaint_rows: list[dict[str, Any]] = []
        defect_link_rows: list[dict[str, Any]] = []

        for row in raw_complaints:
            cid = int(row["complaint_id"])
            raw_sid = row.get("raw_series_id")
            sid_fk = raw_sid if (raw_sid in existing_series) else None
            series_energy = existing_series[sid_fk][0] if sid_fk is not None else None

            model_name = row.get("model_name", "") or ""
            raw_series_name = row.get("raw_series_name", "") or ""
            raw_brand_name = row.get("raw_brand_name", "") or ""
            model_year = extract_model_year(model_name)

            # 车型级细粒度能源判定（解决同一车系既有燃油又有插混/纯电的精度问题）
            inferred_energy = infer_energy_type(
                series_name=raw_series_name,
                model_name=model_name,
                brand_name=raw_brand_name,
                dcd_energy_tag=series_energy,
            )
            inferred_macro = energy_macro_group(inferred_energy)

            # 解析逗号分隔的官方故障码（如 "H343,I295,I293"）
            codes_raw = (row.get("issue_codes_raw") or "").strip()
            codes = [c.strip().upper() for c in codes_raw.split(",") if c.strip()]
            valid_codes = [c for c in dict.fromkeys(codes) if c in defect_domains]

            has_q = any(defect_domains[c] == "z" for c in valid_codes)
            has_s = any(defect_domains[c] == "f" for c in valid_codes)
            has_o = any(defect_domains[c] == "q" for c in valid_codes)

            cdate_str = (row.get("complaint_date") or "").strip()[:10]
            try:
                cdate = date.fromisoformat(cdate_str)
            except ValueError:
                continue
            ym = cdate_str[:7]

            status = (row.get("status") or "未知").strip()
            stage = COMPLAINT_STATUS_STAGE.get(status, 1)

            complaint_rows.append(
                {
                    "complaint_id": cid,
                    "series": sid_fk,
                    "raw_brand_id": row.get("raw_brand_id"),
                    "raw_brand_name": raw_brand_name,
                    "raw_series_id": raw_sid,
                    "raw_series_name": raw_series_name,
                    "model_id": row.get("model_id"),
                    "model_name": model_name,
                    "model_year": model_year,
                    "energy_type": inferred_energy,
                    "energy_macro": inferred_macro,
                    "summary": row.get("summary", ""),
                    "issue_codes_raw": codes_raw,
                    "issue_count": len(valid_codes),
                    "has_quality_issue": has_q,
                    "has_service_issue": has_s,
                    "has_other_issue": has_o,
                    "has_pic": bool(row.get("has_pic", False)),
                    "complaint_date": cdate,
                    "year_month": ym,
                    "status": status,
                    "status_stage": stage,
                    "detail_url": row.get("detail_url", ""),
                }
            )

            for code in valid_codes:
                defect_link_rows.append(
                    {
                        "complaint": cid,
                        "defect": code,
                        "year_month": ym,
                        "energy_macro": inferred_macro,
                    }
                )

        with db.atomic():
            for batch in _chunked(complaint_rows, 500):
                Complaint.insert_many(batch).on_conflict_replace().execute()
            for batch in _chunked(defect_link_rows, 800):
                ComplaintDefect.insert_many(batch).on_conflict_ignore().execute()

        return {"complaints": len(complaint_rows), "defect_links": len(defect_link_rows)}

    # ------------------------------------------------------------------
    # 4. 审计日志与 ORM 统计查询接口（供分析管线与 Streamlit 工作台调用）
    # ------------------------------------------------------------------
    @staticmethod
    def start_audit_log(source_name: str, run_mode: str) -> CrawlAuditLog:
        return CrawlAuditLog.create(
            source_name=source_name,
            run_mode=run_mode,
            started_at=datetime.now(),
            status="running",
        )

    @staticmethod
    def finish_audit_log(
        log: CrawlAuditLog,
        *,
        pages_fetched: int,
        records_collected: int,
        records_failed: int = 0,
        status: str = "success",
        notes: str = "",
    ) -> None:
        log.finished_at = datetime.now()
        log.pages_fetched = pages_fetched
        log.records_collected = records_collected
        log.records_failed = records_failed
        log.status = status
        log.notes = notes
        log.save()

    @staticmethod
    def get_table_counts() -> dict[str, int]:
        """使用 Peewee ORM 返回各核心表当前记录数。"""
        return {
            "brands": Brand.select().count(),
            "car_series": CarSeries.select().count(),
            "city_profiles": CityProfile.select().count(),
            "city_climate_daily": CityClimateDaily.select().count(),
            "monthly_sales": MonthlySale.select().count(),
            "city_sales": CitySale.select().count(),
            "city_attentions": CityAttention.select().count(),
            "defect_taxonomy": DefectTaxonomy.select().count(),
            "complaints": Complaint.select().count(),
            "complaint_defects": ComplaintDefect.select().count(),
            "crawl_audit_logs": CrawlAuditLog.select().count(),
        }

    @staticmethod
    def upsert_city_profiles(profiles: list[dict[str, Any]] | None = None) -> int:
        """初始化/更新中国 80 城地理气候与限牌档案表（使用 ON CONFLICT DO UPDATE 避免触发子表 CASCADE 级联删除）。"""
        rows = profiles if profiles is not None else CHINA_CITY_PROFILES
        with db.atomic():
            for row in rows:
                CityProfile.insert(**row).on_conflict(
                    conflict_target=[CityProfile.city_name],
                    preserve=[
                        CityProfile.province,
                        CityProfile.region,
                        CityProfile.city_tier,
                        CityProfile.latitude,
                        CityProfile.longitude,
                        CityProfile.pop_10k,
                        CityProfile.gdp_per_capita_10k,
                        CityProfile.plate_restricted,
                        CityProfile.local_oem_brands,
                    ],
                ).execute()
        return len(rows)

    @classmethod
    def upsert_city_sales(cls, raw_rows: list[dict[str, Any]]) -> dict[str, int]:
        """批量写入 36 城本地零售销量与当地经销商报价，并关联 CarSeries 外键。"""
        if not raw_rows:
            return {"inserted": 0, "matched": 0}
        brand_key_map, global_key_map, brand_fallback_map, brand_series_list = cls.build_series_lookup()
        # 优先复用 MonthlySale 已建立的 dcd_series_id -> series_id 映射
        dcd_sid_map: dict[int, int] = {
            r.dcd_series_id: r.series_id
            for r in MonthlySale.select(MonthlySale.dcd_series_id, MonthlySale.series_id)
            .where(MonthlySale.series.is_null(False))
            .distinct()
        }

        records: list[dict[str, Any]] = []
        matched = 0
        for row in raw_rows:
            dcd_sid = int(row["dcd_series_id"])
            nb = normalize_brand(row.get("dcd_brand_name"))
            nk = normalize_series_key(row.get("dcd_series_name"), row.get("dcd_brand_name"))
            fk = strip_energy_suffix(nk)

            sid = dcd_sid_map.get(dcd_sid) or brand_key_map.get((nb, nk))
            if sid is None and fk:
                sid = brand_fallback_map.get((nb, fk))
            if sid is None and nb and len(fk) >= 2:
                cands = [
                    (ck, csid)
                    for ck, csid in brand_series_list.get(nb, [])
                    if ck.startswith(fk) or fk.startswith(ck)
                ]
                if cands:
                    cands.sort(key=lambda item: abs(len(item[0]) - len(fk)))
                    sid = cands[0][1]
            if sid is None and nk and len(global_key_map.get(nk, [])) == 1:
                sid = global_key_map[nk][0]

            if sid is not None:
                matched += 1

            records.append(
                {
                    "city": row["city_name"],
                    "dcd_series_id": dcd_sid,
                    "series": sid,
                    "dcd_brand_name": row.get("dcd_brand_name", ""),
                    "dcd_series_name": row.get("dcd_series_name", ""),
                    "normalized_brand": nb,
                    "local_sales": int(row.get("local_sales", 0) or 0),
                    "city_rank": row.get("city_rank"),
                    "guide_min_price": row.get("guide_min_price"),
                    "guide_max_price": row.get("guide_max_price"),
                    "dealer_min_price": row.get("dealer_min_price"),
                    "dealer_max_price": row.get("dealer_max_price"),
                    "discount_amount": row.get("discount_amount"),
                    "discount_rate": row.get("discount_rate"),
                    "energy_type": row.get("energy_type", "传统燃油"),
                    "energy_macro": row.get("energy_macro", "传统燃油"),
                    "body_class": row.get("body_class", "未知"),
                }
            )

        with db.atomic():
            for batch in _chunked(records, 500):
                CitySale.insert_many(batch).on_conflict_replace().execute()
        return {"inserted": len(records), "matched": matched}

    @classmethod
    def upsert_city_attentions(cls, raw_rows: list[dict[str, Any]]) -> dict[str, int]:
        """批量写入 36 城线上日均关注度数据，并关联 CarSeries 外键。"""
        if not raw_rows:
            return {"inserted": 0, "matched": 0}
        brand_key_map, global_key_map, brand_fallback_map, brand_series_list = cls.build_series_lookup()
        dcd_sid_map: dict[int, int] = {
            r.dcd_series_id: r.series_id
            for r in MonthlySale.select(MonthlySale.dcd_series_id, MonthlySale.series_id)
            .where(MonthlySale.series.is_null(False))
            .distinct()
        }

        records: list[dict[str, Any]] = []
        matched = 0
        for row in raw_rows:
            dcd_sid = int(row["dcd_series_id"])
            nb = normalize_brand(row.get("dcd_brand_name"))
            nk = normalize_series_key(row.get("dcd_series_name"), row.get("dcd_brand_name"))
            fk = strip_energy_suffix(nk)

            sid = dcd_sid_map.get(dcd_sid) or brand_key_map.get((nb, nk))
            if sid is None and fk:
                sid = brand_fallback_map.get((nb, fk))
            if sid is None and nb and len(fk) >= 2:
                cands = [
                    (ck, csid)
                    for ck, csid in brand_series_list.get(nb, [])
                    if ck.startswith(fk) or fk.startswith(ck)
                ]
                if cands:
                    cands.sort(key=lambda item: abs(len(item[0]) - len(fk)))
                    sid = cands[0][1]
            if sid is None and nk and len(global_key_map.get(nk, [])) == 1:
                sid = global_key_map[nk][0]

            if sid is not None:
                matched += 1

            records.append(
                {
                    "city": row["city_name"],
                    "dcd_series_id": dcd_sid,
                    "series": sid,
                    "dcd_brand_name": row.get("dcd_brand_name", ""),
                    "dcd_series_name": row.get("dcd_series_name", ""),
                    "normalized_brand": nb,
                    "daily_attention": int(row.get("daily_attention", 0) or 0),
                    "attention_rank": row.get("attention_rank"),
                    "energy_type": row.get("energy_type", "传统燃油"),
                    "energy_macro": row.get("energy_macro", "传统燃油"),
                    "guide_min_price": row.get("guide_min_price"),
                    "dealer_min_price": row.get("dealer_min_price"),
                    "discount_rate": row.get("discount_rate"),
                }
            )

        with db.atomic():
            for batch in _chunked(records, 500):
                CityAttention.insert_many(batch).on_conflict_replace().execute()
        return {"inserted": len(records), "matched": matched}

    @staticmethod
    def query_city_sales_df() -> pd.DataFrame:
        """通过 Peewee ORM 关联 CitySale + CityProfile + CarSeries + Brand 导出 80 城空间销量宽表。"""
        query = (
            CitySale.select(
                CitySale.city_id.alias("city_name"),
                CityProfile.province,
                CityProfile.region,
                CityProfile.city_tier,
                CityProfile.latitude,
                CityProfile.longitude,
                CityProfile.pop_10k,
                CityProfile.gdp_per_capita_10k,
                CityProfile.jan_avg_temp_c,
                CityProfile.winter_min_temp_c,
                CityProfile.days_below_minus10c,
                CityProfile.annual_sunshine_hours,
                CityProfile.climate_zone,
                CityProfile.plate_restricted,
                CityProfile.local_oem_brands,
                CitySale.dcd_series_id,
                CitySale.series_id.alias("series_id"),
                CitySale.dcd_brand_name,
                CitySale.dcd_series_name,
                CitySale.normalized_brand,
                CitySale.local_sales,
                CitySale.city_rank,
                CitySale.guide_min_price,
                CitySale.guide_max_price,
                CitySale.dealer_min_price,
                CitySale.dealer_max_price,
                CitySale.discount_amount,
                CitySale.discount_rate,
                CitySale.energy_type,
                CitySale.energy_macro,
                CitySale.body_class,
                Brand.origin_type.alias("origin_type"),
                CarSeries.body_group.alias("body_group"),
            )
            .join(CityProfile)
            .switch(CitySale)
            .join(CarSeries, pw.JOIN.LEFT_OUTER)
            .join(Brand, pw.JOIN.LEFT_OUTER)
        )
        return pd.DataFrame(list(query.dicts()))

    @staticmethod
    def query_city_attention_df() -> pd.DataFrame:
        """通过 Peewee ORM 关联 CityAttention + CityProfile + CarSeries + Brand 导出空间关注度宽表。"""
        query = (
            CityAttention.select(
                CityAttention.city_id.alias("city_name"),
                CityProfile.province,
                CityProfile.region,
                CityProfile.city_tier,
                CityProfile.jan_avg_temp_c,
                CityProfile.climate_zone,
                CityProfile.plate_restricted,
                CityAttention.dcd_series_id,
                CityAttention.series_id.alias("series_id"),
                CityAttention.dcd_brand_name,
                CityAttention.dcd_series_name,
                CityAttention.normalized_brand,
                CityAttention.daily_attention,
                CityAttention.attention_rank,
                CityAttention.energy_type,
                CityAttention.energy_macro,
                CityAttention.guide_min_price,
                CityAttention.dealer_min_price,
                CityAttention.discount_rate,
                Brand.origin_type.alias("origin_type"),
                CarSeries.body_group.alias("body_group"),
            )
            .join(CityProfile)
            .switch(CityAttention)
            .join(CarSeries, pw.JOIN.LEFT_OUTER)
            .join(Brand, pw.JOIN.LEFT_OUTER)
        )
        return pd.DataFrame(list(query.dicts()))

    @staticmethod
    def query_complaints_df(
        start_month: str | None = None,
        end_month: str | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """通过 Peewee ORM 关联查询投诉宽表并转为 Pandas DataFrame。"""
        query = (
            Complaint.select(
                Complaint.complaint_id,
                Complaint.series_id,
                Complaint.raw_brand_name,
                Complaint.raw_series_name,
                Complaint.model_name,
                Complaint.model_year,
                Complaint.energy_type,
                Complaint.energy_macro,
                Complaint.summary,
                Complaint.issue_codes_raw,
                Complaint.issue_count,
                Complaint.has_quality_issue,
                Complaint.has_service_issue,
                Complaint.has_other_issue,
                Complaint.has_pic,
                Complaint.complaint_date,
                Complaint.year_month,
                Complaint.status,
                Complaint.status_stage,
                CarSeries.body_group.alias("body_group"),
                CarSeries.vehicle_class.alias("vehicle_class"),
                CarSeries.guide_min_price.alias("guide_min_price"),
                CarSeries.guide_max_price.alias("guide_max_price"),
                Brand.origin_type.alias("origin_type"),
                Brand.normalized_brand.alias("normalized_brand"),
            )
            .join(CarSeries, pw.JOIN.LEFT_OUTER)
            .join(Brand, pw.JOIN.LEFT_OUTER)
        )
        if start_month:
            query = query.where(Complaint.year_month >= start_month)
        if end_month:
            query = query.where(Complaint.year_month <= end_month)
        if limit:
            query = query.limit(limit)

        rows = list(query.dicts())
        return pd.DataFrame(rows)

    @staticmethod
    def query_monthly_sales_df(
        start_month: str | None = None,
        end_month: str | None = None,
    ) -> pd.DataFrame:
        """通过 Peewee ORM 查询月度销量与终端价格宽表。"""
        query = (
            MonthlySale.select(
                MonthlySale.dcd_series_id,
                MonthlySale.series_id.alias("series_id"),
                MonthlySale.year_month,
                MonthlySale.dcd_brand_name,
                MonthlySale.dcd_sub_brand_name,
                MonthlySale.dcd_series_name,
                MonthlySale.normalized_brand,
                MonthlySale.sales_count,
                MonthlySale.rank,
                MonthlySale.last_rank,
                MonthlySale.guide_min_price,
                MonthlySale.guide_max_price,
                MonthlySale.dealer_min_price,
                MonthlySale.dealer_max_price,
                MonthlySale.discount_amount,
                MonthlySale.discount_rate,
                MonthlySale.energy_type,
                MonthlySale.energy_macro,
                MonthlySale.body_class,
                MonthlySale.car_review_count,
                Brand.origin_type.alias("origin_type"),
                CarSeries.body_group.alias("body_group"),
            )
            .join(CarSeries, pw.JOIN.LEFT_OUTER)
            .join(Brand, pw.JOIN.LEFT_OUTER)
        )
        if start_month:
            query = query.where(MonthlySale.year_month >= start_month)
        if end_month:
            query = query.where(MonthlySale.year_month <= end_month)

        return pd.DataFrame(list(query.dicts()))

    @staticmethod
    def query_top_defects_orm(energy_macro: str | None = None, top_n: int = 20) -> pd.DataFrame:
        """直接利用 Peewee ORM 分组聚合统计高频具体故障码（展示 ORM 聚合能力）。"""
        count_expr = pw.fn.COUNT(ComplaintDefect.id).alias("defect_count")
        query = (
            ComplaintDefect.select(
                DefectTaxonomy.code,
                DefectTaxonomy.category_code,
                DefectTaxonomy.category_name,
                DefectTaxonomy.domain_name,
                DefectTaxonomy.item_title,
                ComplaintDefect.energy_macro,
                count_expr,
            )
            .join(DefectTaxonomy)
            .group_by(DefectTaxonomy.code, ComplaintDefect.energy_macro)
            .order_by(count_expr.desc())
        )
        if energy_macro:
            query = query.where(ComplaintDefect.energy_macro == energy_macro)
        if top_n:
            query = query.limit(top_n)
        return pd.DataFrame(list(query.dicts()))
