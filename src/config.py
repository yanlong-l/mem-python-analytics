"""全局跨平台配置与官方属性字典（Mac / Windows 零报错兼容）。"""

from __future__ import annotations

from pathlib import Path

# 项目根目录（严格使用相对定位，杜绝硬编码路径）
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# 目录定义
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
DB_DIR: Path = DATA_DIR / "database"
PROCESSED_DIR: Path = DATA_DIR / "processed"
FILTERED_DIR: Path = DATA_DIR / "filtered"
RESULTS_DIR: Path = DATA_DIR / "results"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PUB_FIG_DIR: Path = OUTPUTS_DIR / "figures_pub"
INTERACTIVE_FIG_DIR: Path = OUTPUTS_DIR / "figures_interactive"

LOGS_DIR: Path = PROJECT_ROOT / "logs"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"

# 数据库默认路径
DEFAULT_DB_PATH: Path = DB_DIR / "auto_quality.db"

# 分析时间窗口（与懂车帝历史月度销量窗口严丝合缝对齐）
ANALYSIS_START_MONTH: str = "2023-10"
ANALYSIS_END_MONTH: str = "2026-10"
COMPLAINT_START_DATE: str = "2023-10-01"
COMPLAINT_END_DATE: str = "2026-11-30"

# 统一 CSV 导出编码（带 BOM 的 UTF-8，确保 Windows Excel 双击不乱码）
CSV_ENCODING: str = "utf-8-sig"

# ============================================================================
# 车质网（12365auto.com）官方编码映射表（已通过实测验证）
# ============================================================================
BRAND_ORIGIN_MAP: dict[int, str] = {
    0: "进口",
    3: "合资",
    4: "自主",
}

SERIES_BODY_GROUP_MAP: dict[int, str] = {
    7: "SUV",
    8: "MPV",
    9: "跑车",
    10: "微面/微卡",
    11: "轻客",
    13: "轿车",
    23: "皮卡",
}

SERIES_CLASS_MAP: dict[int, str] = {
    1: "微型车",
    2: "小型车",
    3: "紧凑型车",
    4: "中型车",
    5: "中大型车",
    6: "大型车",
    9: "跑车",
    10: "微面",
    11: "轻客",
    14: "小型SUV",
    15: "紧凑型SUV",
    16: "中型SUV",
    17: "中大型SUV",
    18: "大型SUV",
    19: "紧凑型MPV",
    20: "中型MPV",
    21: "中大型MPV",
    22: "大型MPV",
    23: "皮卡",
}

DEFECT_DOMAIN_MAP: dict[str, str] = {
    "z": "质量问题",
    "f": "服务问题",
    "q": "综合/其他",
}

# 投诉状态流转阶段（从低到高排序，用于计算车企售后闭环推进率）
COMPLAINT_STATUS_STAGE: dict[str, int] = {
    "信息审核": 1,
    "受理": 2,
    "厂家受理": 2,
    "处理反馈": 3,
    "厂家回复": 3,
    "用户评分": 4,
    "已完成": 5,
    "完成": 5,
}

# ============================================================================
# 懂车帝（dongchedi.com）新能源类型编码映射（已通过实测验证）
# ============================================================================
DCD_ENERGY_TYPE_MAP: dict[str, str] = {
    "1": "纯电动",
    "2": "插电混动",
    "3": "增程式",
    "4": "油电混动",
}

# 懂车帝细分车身类型映射
DCD_OUTTER_TYPE_MAP: dict[int, str] = {
    0: "微型轿车",
    1: "小型轿车",
    2: "紧凑型轿车",
    3: "中型轿车",
    4: "中大型轿车",
    5: "大型轿车",
    10: "小型SUV",
    11: "紧凑型SUV",
    12: "中型SUV",
    13: "中大型SUV",
    14: "大型SUV",
    20: "紧凑型MPV",
    21: "中型MPV",
    22: "中大型MPV",
    23: "大型MPV",
}

from src.city_catalog import CHINA_80_CITIES as CHINA_CITY_PROFILES  # noqa: E402


def ensure_directories() -> None:
    """确保项目所有数据与输出目录存在。"""
    for directory in (
        RAW_DIR,
        DB_DIR,
        PROCESSED_DIR,
        FILTERED_DIR,
        RESULTS_DIR,
        PUB_FIG_DIR,
        INTERACTIVE_FIG_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
