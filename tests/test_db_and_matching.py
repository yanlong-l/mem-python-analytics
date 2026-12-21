"""核心工具、Peewee ORM 数据库与跨源匹配自动化测试。"""

from __future__ import annotations

from pathlib import Path

from src.db.models import close_db, init_db
from src.db.repository import AutoQualityRepository
from src.utils.text_normalizer import (
    energy_macro_group,
    extract_model_year,
    infer_energy_type,
    normalize_brand,
    normalize_series_key,
    parse_price_range,
)


def test_text_normalizer_and_energy_inference() -> None:
    assert normalize_brand("上汽大众") == "大众"
    assert normalize_brand("吉利银河") == "吉利"
    assert normalize_series_key("比亚迪秦L", "比亚迪") == "秦l"
    assert normalize_series_key("奥迪A7L", "一汽奥迪") == "a7l"
    assert extract_model_year("2025款 DM-i 智驾版 120KM领先型") == 2025
    assert parse_price_range("6.18-9.18万") == (6.18, 9.18)

    assert infer_energy_type("秦L", "2025款 DM-i 120KM") == "插电混动"
    assert infer_energy_type("理想L6", "2024款 Pro") == "增程式"
    assert infer_energy_type("小米SU7", "2024款 Max", "小米汽车") == "纯电动"
    assert infer_energy_type("凯美瑞", "2024款 双擎 2.0HG") == "油电混动"
    assert infer_energy_type("朗逸", "2024款 1.5L 自动满逸版", "大众") == "传统燃油"
    assert energy_macro_group("插电混动") == "新能源"
    assert energy_macro_group("传统燃油") == "传统燃油"


def test_peewee_orm_etl_and_queries(tmp_path: Path) -> None:
    db_file = tmp_path / "test_auto.db"
    init_db(db_file)
    try:
        n_def = AutoQualityRepository.upsert_defect_taxonomy(
            [
                {
                    "code": "H343",
                    "category_code": "H",
                    "category_name": "车身附件及电器",
                    "domain_code": "z",
                    "domain_name": "质量问题",
                    "item_id": 343,
                    "item_title": "动力电池故障",
                },
                {
                    "code": "K307",
                    "category_code": "K",
                    "category_name": "服务收费",
                    "domain_code": "f",
                    "domain_name": "服务问题",
                    "item_id": 307,
                    "item_title": "变相收费",
                },
            ]
        )
        assert n_def == 2

        n_b, n_s = AutoQualityRepository.upsert_brands_and_series(
            [
                {
                    "brand_id": 6,
                    "brand_name": "比亚迪",
                    "parent_brand_id": 6,
                    "parent_brand_name": "比亚迪",
                    "normalized_brand": "比亚迪",
                    "origin_code": 4,
                    "origin_type": "自主",
                }
            ],
            [
                {
                    "series_id": 3965,
                    "brand": 6,
                    "series_name": "秦L",
                    "normalized_key": "秦l",
                    "fallback_key": "秦l",
                    "body_group_code": 13,
                    "body_group": "轿车",
                    "vehicle_class_code": 4,
                    "vehicle_class": "中型车",
                    "energy_type": "插电混动",
                    "energy_macro": "新能源",
                    "guide_min_price": 9.98,
                    "guide_max_price": 13.98,
                }
            ],
        )
        assert (n_b, n_s) == (1, 1)

        sales_res = AutoQualityRepository.upsert_monthly_sales(
            [
                {
                    "dcd_series_id": 21001,
                    "year_month": "2026-10",
                    "dcd_brand_name": "比亚迪",
                    "dcd_sub_brand_name": "比亚迪王朝",
                    "dcd_series_name": "秦L",
                    "sales_count": 32000,
                    "rank": 3,
                    "last_rank": 4,
                    "guide_min_price": 9.98,
                    "guide_max_price": 13.98,
                    "dealer_min_price": 9.48,
                    "dealer_max_price": 13.48,
                    "discount_amount": 0.5,
                    "discount_rate": 0.0501,
                    "energy_type": "插电混动",
                    "energy_macro": "新能源",
                    "outter_detail_type": 3,
                    "body_class": "中型轿车",
                    "car_review_count": 1200,
                }
            ]
        )
        assert sales_res["matched"] == 1

        comp_res = AutoQualityRepository.upsert_complaints(
            [
                {
                    "complaint_id": 1839335,
                    "raw_brand_id": 6,
                    "raw_brand_name": "比亚迪",
                    "raw_series_id": 3965,
                    "raw_series_name": "秦L",
                    "model_id": 74843,
                    "model_name": "2025款 DM-i 智驾版 120KM领先型",
                    "summary": "测试投诉记录",
                    "issue_codes_raw": "H343,K307",
                    "has_pic": True,
                    "complaint_date": "2026-10-15",
                    "status": "用户评分",
                    "detail_url": "https://www.12365auto.com/zlts/20261015/1839335.shtml",
                }
            ]
        )
        assert comp_res == {"complaints": 1, "defect_links": 2}

        counts = AutoQualityRepository.get_table_counts()
        assert counts["complaints"] == 1
        assert counts["complaint_defects"] == 2
        assert counts["monthly_sales"] == 1

        cdf = AutoQualityRepository.query_complaints_df()
        assert len(cdf) == 1
        assert cdf.loc[0, "origin_type"] == "自主"
        assert cdf.loc[0, "model_year"] == 2025

        top_def = AutoQualityRepository.query_top_defects_orm(top_n=5)
        assert len(top_def) == 2
    finally:
        close_db()
