"""Peewee ORM 关系型数据库模型定义（SQLite + 7 张规范化关联表）。

核心 E-R 关系：
- Brand (1) ──< (N) CarSeries
- CarSeries (1) ──< (N) Complaint
- Complaint (M) ──< ComplaintDefect >── (N) DefectTaxonomy
- CarSeries (1) ──< (N) MonthlySale (跨源车系标准化外键关联)
- CrawlAuditLog (独立爬取运行与质量审计日志表)
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import peewee as pw

from src.config import DEFAULT_DB_PATH

# 延迟绑定数据库实例，支持运行时切换测试库/正式库（Windows / Mac 通用）
db = pw.SqliteDatabase(None)


class BaseModel(pw.Model):
    """所有 Peewee 模型的抽象基类。"""

    class Meta:
        database = db


class Brand(BaseModel):
    """汽车品牌/厂商维度表（源自车质网官方品牌车系树）。"""

    brand_id = pw.IntegerField(primary_key=True, help_text="厂商/子品牌唯一ID")
    brand_name = pw.CharField(max_length=100, index=True, help_text="厂商名称，如一汽奥迪/比亚迪")
    parent_brand_id = pw.IntegerField(null=True, index=True, help_text="顶级母品牌ID")
    parent_brand_name = pw.CharField(max_length=100, index=True, help_text="顶级母品牌名称，如奥迪/比亚迪")
    normalized_brand = pw.CharField(max_length=100, index=True, help_text="跨源统一标准品牌名")
    origin_code = pw.IntegerField(null=True, help_text="品牌属性编码(0进口/3合资/4自主)")
    origin_type = pw.CharField(max_length=20, index=True, default="未知", help_text="自主/合资/进口")

    class Meta:
        table_name = "brands"


class CarSeries(BaseModel):
    """车系主数据维度表（跨车质网投诉与懂车帝销量的核心关联枢纽）。"""

    series_id = pw.IntegerField(primary_key=True, help_text="车质网车系唯一ID (sid)")
    brand = pw.ForeignKeyField(Brand, backref="series_list", on_delete="CASCADE")
    series_name = pw.CharField(max_length=120, index=True, help_text="车系官方名称")
    normalized_key = pw.CharField(max_length=120, index=True, help_text="跨源主匹配键")
    fallback_key = pw.CharField(max_length=120, index=True, help_text="去能源后缀二级匹配键")
    body_group_code = pw.IntegerField(null=True)
    body_group = pw.CharField(max_length=30, index=True, default="未知", help_text="轿车/SUV/MPV/皮卡等")
    vehicle_class_code = pw.IntegerField(null=True)
    vehicle_class = pw.CharField(max_length=40, index=True, default="未知", help_text="紧凑型SUV/中型车等")
    energy_type = pw.CharField(max_length=30, index=True, default="传统燃油", help_text="细粒度能源类型")
    energy_macro = pw.CharField(max_length=20, index=True, default="传统燃油", help_text="新能源/油电混动/传统燃油")
    guide_min_price = pw.FloatField(null=True, help_text="最低指导价(万元)")
    guide_max_price = pw.FloatField(null=True, help_text="最高指导价(万元)")
    dcd_series_id = pw.IntegerField(null=True, index=True, help_text="匹配到的懂车帝车系ID")

    class Meta:
        table_name = "car_series"
        indexes = (
            (("normalized_key", "brand"), False),
            (("energy_macro", "body_group"), False),
        )


class DefectTaxonomy(BaseModel):
    """官方两级汽车缺陷与服务问题编码字典表（源自 cTypeInfo.js，282项）。"""

    code = pw.CharField(primary_key=True, max_length=20, help_text="完整故障码，如 A9 / H343 / K307")
    category_code = pw.CharField(max_length=10, index=True, help_text="一级大类字母码 A~T")
    category_name = pw.CharField(max_length=60, index=True, help_text="一级大类名称")
    domain_code = pw.CharField(max_length=5, index=True, help_text="z=质量 / f=服务 / q=综合")
    domain_name = pw.CharField(max_length=20, index=True, help_text="质量问题/服务问题/综合/其他")
    item_id = pw.IntegerField(help_text="二级细项数字ID")
    item_title = pw.CharField(max_length=100, help_text="二级具体缺陷名称")

    class Meta:
        table_name = "defect_taxonomy"


class Complaint(BaseModel):
    """车主投诉事实表（核心大表：预计覆盖近3年34万~36万条真实记录）。"""

    complaint_id = pw.IntegerField(primary_key=True, help_text="车质网投诉编号")
    series = pw.ForeignKeyField(CarSeries, backref="complaints", null=True, on_delete="SET NULL")
    raw_brand_id = pw.IntegerField(null=True, index=True)
    raw_brand_name = pw.CharField(max_length=100, index=True)
    raw_series_id = pw.IntegerField(null=True, index=True)
    raw_series_name = pw.CharField(max_length=120, index=True)
    model_id = pw.IntegerField(null=True)
    model_name = pw.CharField(max_length=200, default="")
    model_year = pw.IntegerField(null=True, index=True, help_text="从车型名提取的年款(如2025)")
    energy_type = pw.CharField(max_length=30, index=True, default="传统燃油")
    energy_macro = pw.CharField(max_length=20, index=True, default="传统燃油")
    summary = pw.TextField(default="", help_text="车主投诉问题简述")
    issue_codes_raw = pw.CharField(max_length=200, default="", help_text="原始逗号分隔故障码")
    issue_count = pw.IntegerField(default=0, help_text="该条投诉涉及的故障标签数")
    has_quality_issue = pw.BooleanField(default=False, index=True)
    has_service_issue = pw.BooleanField(default=False, index=True)
    has_other_issue = pw.BooleanField(default=False)
    has_pic = pw.BooleanField(default=False, index=True, help_text="车主是否上传现场图片取证")
    complaint_date = pw.DateField(index=True, help_text="投诉日期 YYYY-MM-DD")
    year_month = pw.CharField(max_length=7, index=True, help_text="投诉年月 YYYY-MM")
    status = pw.CharField(max_length=30, index=True, default="未知")
    status_stage = pw.IntegerField(default=1, index=True, help_text="售后闭环流转阶段 1~5")
    detail_url = pw.CharField(max_length=255, default="")

    class Meta:
        table_name = "complaints"
        indexes = (
            (("year_month", "series"), False),
            (("year_month", "energy_macro"), False),
            (("raw_brand_name", "year_month"), False),
            (("has_quality_issue", "has_service_issue"), False),
        )


class ComplaintDefect(BaseModel):
    """投诉-故障码多对多关联桥表（支持精确 SQL/ORM 帕累托缺陷频次聚合）。"""

    complaint = pw.ForeignKeyField(Complaint, backref="defect_links", on_delete="CASCADE")
    defect = pw.ForeignKeyField(DefectTaxonomy, backref="complaint_links", on_delete="CASCADE")
    year_month = pw.CharField(max_length=7, index=True)
    energy_macro = pw.CharField(max_length=20, index=True)

    class Meta:
        table_name = "complaint_defects"
        indexes = (
            (("complaint", "defect"), True),  # 联合唯一约束防止重复入库
            (("defect", "energy_macro"), False),
        )


class MonthlySale(BaseModel):
    """懂车帝月度车系销量与终端报价事实表（覆盖 2023-10 ~ 2026-10 共37个月）。"""

    dcd_series_id = pw.IntegerField(index=True, help_text="懂车帝车系ID")
    series = pw.ForeignKeyField(CarSeries, backref="monthly_sales", null=True, on_delete="SET NULL")
    year_month = pw.CharField(max_length=7, index=True, help_text="销量年月 YYYY-MM")
    dcd_brand_name = pw.CharField(max_length=100, index=True)
    dcd_sub_brand_name = pw.CharField(max_length=100, default="")
    dcd_series_name = pw.CharField(max_length=120, index=True)
    normalized_brand = pw.CharField(max_length=100, index=True)
    normalized_key = pw.CharField(max_length=120, index=True)
    sales_count = pw.IntegerField(help_text="当月零售销量(辆)")
    rank = pw.IntegerField(null=True, help_text="当月销量排名")
    last_rank = pw.IntegerField(null=True, help_text="上月销量排名")
    guide_min_price = pw.FloatField(null=True, help_text="官方指导最低价(万元)")
    guide_max_price = pw.FloatField(null=True, help_text="官方指导最高价(万元)")
    dealer_min_price = pw.FloatField(null=True, help_text="终端经销商最低价(万元)")
    dealer_max_price = pw.FloatField(null=True, help_text="终端经销商最高价(万元)")
    discount_amount = pw.FloatField(null=True, help_text="终端起售价降幅(万元)")
    discount_rate = pw.FloatField(null=True, help_text="终端折扣率=(指导价-终端价)/指导价")
    energy_type = pw.CharField(max_length=30, index=True, default="传统燃油")
    energy_macro = pw.CharField(max_length=20, index=True, default="传统燃油")
    outter_detail_type = pw.IntegerField(null=True)
    body_class = pw.CharField(max_length=40, default="未知")
    car_review_count = pw.IntegerField(default=0, help_text="平台口碑评论数")

    class Meta:
        table_name = "monthly_sales"
        indexes = (
            (("dcd_series_id", "year_month"), True),
            (("series", "year_month"), False),
            (("year_month", "energy_macro"), False),
        )


class CityProfile(BaseModel):
    """中国 80 个全能级代表城市（一线至五线下沉市场）地理、经济、实测气候与本土车企基地维度表。"""

    city_name = pw.CharField(primary_key=True, max_length=30)
    province = pw.CharField(max_length=30, index=True)
    region = pw.CharField(max_length=20, index=True, help_text="七大地理分区")
    city_tier = pw.CharField(max_length=20, index=True, help_text="一线/新一线/二线/三线/四五线")
    latitude = pw.FloatField(help_text="城市纬度")
    longitude = pw.FloatField(default=116.0, help_text="城市经度")
    pop_10k = pw.FloatField(default=500.0, help_text="常住人口(万人)")
    gdp_per_capita_10k = pw.FloatField(default=8.0, help_text="人均GDP(万元)")
    jan_avg_temp_c = pw.FloatField(help_text="1月实测平均气温(℃，Open-Meteo 3年校准)")
    winter_min_temp_c = pw.FloatField(null=True, help_text="近3年实测极端最低气温(℃)")
    days_below_minus10c = pw.FloatField(null=True, help_text="年均日最低温≤-10℃严寒天数")
    annual_sunshine_hours = pw.FloatField(null=True, help_text="年均实测日照时长(小时)")
    climate_zone = pw.CharField(max_length=20, index=True, help_text="严寒区/寒冷区/温和区/温暖区")
    plate_restricted = pw.BooleanField(default=False, index=True, help_text="是否实施小客车限牌政策")
    local_oem_brands = pw.CharField(max_length=200, default="", help_text="本地整车总部/主力制造基地品牌列表")

    class Meta:
        table_name = "city_profiles"


class CityClimateDaily(BaseModel):
    """Open-Meteo 官方历史气象 API 80 城近 3 年逐日真实观测表（约 9 万行）。"""

    city = pw.ForeignKeyField(CityProfile, backref="daily_climates", on_delete="CASCADE")
    obs_date = pw.DateField(index=True)
    year_month = pw.CharField(max_length=7, index=True)
    temp_mean_c = pw.FloatField()
    temp_min_c = pw.FloatField()
    temp_max_c = pw.FloatField()
    sunshine_hours = pw.FloatField(default=0.0)

    class Meta:
        table_name = "city_climate_daily"
        indexes = (
            (("city", "obs_date"), True),
            (("city", "year_month"), False),
        )


class CitySale(BaseModel):
    """懂车帝 36 城本地零售销量与当地经销商终端报价空间事实表（rdt=64）。"""

    city = pw.ForeignKeyField(CityProfile, backref="city_sales", on_delete="CASCADE")
    dcd_series_id = pw.IntegerField(index=True)
    series = pw.ForeignKeyField(CarSeries, backref="city_sales", null=True, on_delete="SET NULL")
    dcd_brand_name = pw.CharField(max_length=100, index=True)
    dcd_series_name = pw.CharField(max_length=120, index=True)
    normalized_brand = pw.CharField(max_length=100, index=True)
    local_sales = pw.IntegerField(help_text="该城当期本地销量(辆)")
    city_rank = pw.IntegerField(null=True)
    guide_min_price = pw.FloatField(null=True)
    guide_max_price = pw.FloatField(null=True)
    dealer_min_price = pw.FloatField(null=True)
    dealer_max_price = pw.FloatField(null=True)
    discount_amount = pw.FloatField(null=True)
    discount_rate = pw.FloatField(null=True)
    energy_type = pw.CharField(max_length=30, index=True, default="传统燃油")
    energy_macro = pw.CharField(max_length=20, index=True, default="传统燃油")
    body_class = pw.CharField(max_length=40, default="未知")

    class Meta:
        table_name = "city_sales"
        indexes = (
            (("city", "dcd_series_id"), True),
            (("city", "energy_macro"), False),
        )


class CityAttention(BaseModel):
    """懂车帝 36 城线上日均关注度（流量热度）空间事实表（rdt=1）。"""

    city = pw.ForeignKeyField(CityProfile, backref="city_attentions", on_delete="CASCADE")
    dcd_series_id = pw.IntegerField(index=True)
    series = pw.ForeignKeyField(CarSeries, backref="city_attentions", null=True, on_delete="SET NULL")
    dcd_brand_name = pw.CharField(max_length=100, index=True)
    dcd_series_name = pw.CharField(max_length=120, index=True)
    normalized_brand = pw.CharField(max_length=100, index=True)
    daily_attention = pw.IntegerField(help_text="该城日均关注度指数")
    attention_rank = pw.IntegerField(null=True)
    energy_type = pw.CharField(max_length=30, index=True, default="传统燃油")
    energy_macro = pw.CharField(max_length=20, index=True, default="传统燃油")
    guide_min_price = pw.FloatField(null=True)
    dealer_min_price = pw.FloatField(null=True)
    discount_rate = pw.FloatField(null=True)

    class Meta:
        table_name = "city_attentions"
        indexes = (
            (("city", "dcd_series_id"), True),
            (("city", "energy_macro"), False),
        )


class CrawlAuditLog(BaseModel):
    """爬虫执行与数据质量审计日志表。"""

    source_name = pw.CharField(max_length=60, index=True)
    run_mode = pw.CharField(max_length=20, default="sample")
    started_at = pw.DateTimeField(default=datetime.now)
    finished_at = pw.DateTimeField(null=True)
    pages_fetched = pw.IntegerField(default=0)
    records_collected = pw.IntegerField(default=0)
    records_failed = pw.IntegerField(default=0)
    status = pw.CharField(max_length=20, default="running")
    notes = pw.TextField(default="")

    class Meta:
        table_name = "crawl_audit_logs"


ALL_MODELS = [
    Brand,
    CarSeries,
    DefectTaxonomy,
    Complaint,
    ComplaintDefect,
    MonthlySale,
    CityProfile,
    CityClimateDaily,
    CitySale,
    CityAttention,
    CrawlAuditLog,
]


def init_db(db_path: Path | str | None = None, create_tables: bool = True) -> pw.SqliteDatabase:
    """初始化并连接 SQLite 数据库，启用 WAL 模式与外键约束。"""
    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    if not db.is_closed():
        db.close()

    db.init(
        str(target),
        pragmas={
            "journal_mode": "wal",
            "cache_size": -64000,  # 64MB 页缓存，显著提升批量入库与聚合性能
            "foreign_keys": 1,
            "synchronous": "normal",
            "temp_store": "memory",
        },
    )
    db.connect(reuse_if_open=True)
    if create_tables:
        db.create_tables(ALL_MODELS, safe=True)
    return db


def close_db() -> None:
    """安全关闭数据库连接。"""
    if not db.is_closed():
        db.close()
