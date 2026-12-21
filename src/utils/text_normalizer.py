"""跨数据源车系名称标准化、车型年款提取与能源类型判定工具。"""

from __future__ import annotations

import re


# 跨平台常见命名差异别名映射（懂车帝 -> 车质网标准名 或 规范统一键）
BRAND_ALIAS_MAP: dict[str, str] = {
    "吉利银河": "吉利",
    "吉利几何": "吉利",
    "吉利汽车": "吉利",
    "五菱汽车": "上汽通用五菱",
    "五菱": "上汽通用五菱",
    "宝骏": "上汽通用五菱",
    "广汽埃安": "埃安",
    "长安启源": "长安",
    "长安汽车": "长安",
    "长安深蓝": "深蓝",
    "深蓝汽车": "深蓝",
    "东风奕派": "东风风神",
    "鸿蒙智行": "问界",
    "AITO问界": "问界",
    "上汽大众": "大众",
    "一汽-大众": "大众",
    "一汽大众": "大众",
    "广汽丰田": "丰田",
    "一汽丰田": "丰田",
    "广汽本田": "本田",
    "东风本田": "本田",
    "东风日产": "日产",
    "华晨宝马": "宝马",
    "北京奔驰": "奔驰",
    "一汽奥迪": "奥迪",
    "上汽奥迪": "奥迪",
    "长安福特": "福特",
    "上汽通用别克": "别克",
    "上汽通用凯迪拉克": "凯迪拉克",
    "上汽通用雪佛兰": "雪佛兰",
    "北京现代": "现代",
    "悦达起亚": "起亚",
    "奇瑞新能源": "奇瑞",
    "领克汽车": "领克",
    "极氪汽车": "极氪",
    "理想汽车": "理想",
    "蔚来汽车": "蔚来",
    "小鹏汽车": "小鹏",
    "零跑汽车": "零跑",
    "小米汽车": "小米",
    "比亚迪海洋": "比亚迪",
    "比亚迪王朝": "比亚迪",
}

_PAREN_RE = re.compile(r"[\(（\[【][^\)）\]】]*[\)）\]】]")
_NON_ALNUM_CN_RE = re.compile(r"[^0-9a-z\u4e00-\u9fff]+")
_YEAR_RE = re.compile(r"(20[0-2]\d)\s*款")

# 常见能源后缀（在跨源匹配车系时用于回退模糊匹配）
_ENERGY_SUFFIX_RE = re.compile(
    r"(新能源|纯电|纯电动|插混|增程|混动|dm-i|dm-p|dmi|dmp|dm|phev|bev|ev|reev|hev|e-tron|em-p|emp|hi4t|hi4z|hi4|cdm|c-dm|id\.)$",
    re.IGNORECASE,
)

# 跨平台英文/子品牌前缀清理（如 "ZEEKR 7X" -> "7x", "五菱宏光MINIEV" -> "宏光miniev"）
_BRAND_PREFIX_ALIASES: dict[str, tuple[str, ...]] = {
    "极氪": ("zeekr", "极氪"),
    "上汽通用五菱": ("五菱", "宝骏", "上汽通用五菱"),
    "问界": ("aito", "鸿蒙智行", "问界"),
    "阿维塔": ("avatr", "阿维塔"),
    "领克": ("lynkco", "领克"),
    "岚图": ("voyah", "岚图"),
    "深蓝": ("deepal", "深蓝", "长安深蓝"),
    "埃安": ("aion", "广汽埃安", "埃安"),
    "小米": ("xiaomi", "小米"),
    "理想": ("li", "理想"),
    "蔚来": ("nio", "蔚来"),
    "小鹏": ("xpeng", "小鹏"),
}


def normalize_brand(brand_name: str | None) -> str:
    """将不同平台的品牌/厂商名称归一到统一标准品牌名。"""
    if not brand_name:
        return ""
    cleaned = _PAREN_RE.sub("", brand_name).strip()
    if cleaned in BRAND_ALIAS_MAP:
        return BRAND_ALIAS_MAP[cleaned]
    for suffix in ("汽车", "新能源", "集团", "乘用车"):
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix) + 1:
            short = cleaned[: -len(suffix)]
            if short in BRAND_ALIAS_MAP:
                return BRAND_ALIAS_MAP[short]
            return short
    return cleaned


def normalize_series_key(series_name: str | None, brand_name: str | None = None) -> str:
    """生成用于跨数据源关联的车系标准化匹配键（保留核心型号字符）。"""
    if not series_name:
        return ""
    s = _PAREN_RE.sub("", series_name).strip().lower()
    # 去掉前缀品牌名（含英文别名），避免 "奥迪A4L" vs "A4L"、"ZEEKR 7X" vs "极氪7X" 失配
    if brand_name:
        b = normalize_brand(brand_name).lower()
        b_raw = _PAREN_RE.sub("", brand_name).strip().lower()
        prefixes = {b, b_raw}
        for alias in _BRAND_PREFIX_ALIASES.get(normalize_brand(brand_name), ()):
            prefixes.add(alias.lower())
        for prefix in sorted(prefixes, key=len, reverse=True):
            if prefix and s.startswith(prefix) and len(s) > len(prefix):
                s = s[len(prefix) :].strip()
                break
    s = _NON_ALNUM_CN_RE.sub("", s)
    return s


def strip_energy_suffix(series_key: str) -> str:
    """去除标准化键尾部的能源标识（如 dmi/ev/phev/新能源），用于二级回退匹配。"""
    if not series_key:
        return ""
    stripped = _ENERGY_SUFFIX_RE.sub("", series_key)
    return stripped if len(stripped) >= 2 else series_key


def extract_model_year(model_name: str | None) -> int | None:
    """从投诉车型全称中提取年款（如 '2025款 DM-i 120KM' -> 2025）。"""
    if not model_name:
        return None
    m = _YEAR_RE.search(model_name)
    if m:
        year = int(m.group(1))
        if 2005 <= year <= 2027:
            return year
    return None


def parse_price_range(price_str: str | None) -> tuple[float | None, float | None]:
    """解析价格区间字符串（如 '6.18-9.18万' 或 '15.98万' -> (6.18, 9.18)）。"""
    if not price_str:
        return None, None
    nums = re.findall(r"\d+(?:\.\d+)?", str(price_str))
    if not nums:
        return None, None
    vals = [float(x) for x in nums[:2]]
    if len(vals) == 1:
        return vals[0], vals[0]
    return min(vals), max(vals)


def infer_energy_type(
    series_name: str | None = None,
    model_name: str | None = None,
    brand_name: str | None = None,
    dcd_energy_tag: str | None = None,
) -> str:
    """多信号融合判定能源类型：纯电动 / 插电混动 / 增程式 / 油电混动 / 传统燃油。

    优先级：
    1. 车型款型文本强信号（针对同时销售纯电+插混/燃油的双动力车系，如海豹07/宋PLUS/问界M7）；
    2. 懂车帝官方能源分类标签；
    3. 已知纯电/增程新势力品牌与车系名称关键词；
    4. 兜底为传统燃油。
    """
    text = f"{series_name or ''} {model_name or ''}".lower()
    brand = (brand_name or "").strip()

    # 1. 强信号关键词（精确区分插混/增程/纯电）
    if any(k in text for k in ("增程", "reev", "超级增程")):
        return "增程式"
    if any(
        k in text
        for k in (
            "dm-i", "dm-p", "dmi", "dmp", "phev", "插电", "插混", "em-p",
            "hi4", "c-dm", "cdm", "超级混动", "雷神", "鲲鹏超能混动", "e-hs", "t-dh", "dht-phev",
        )
    ):
        return "插电混动"
    if any(
        k in text
        for k in (
            "纯电", "ev", "bev", "e-tron", "id.", "bz4x", "bz3", "eqa", "eqb", "eqc", "eqe", "eqs",
            "model 3", "model y", "model s", "model x", "su7", "yu7", "mona", "lumin", "海鸥", "海豚", "星愿", "元up",
        )
    ) and not any(k in text for k in ("hev", "rev", "lev", "dev")):
        return "纯电动"
    if any(k in text for k in ("双擎", "锐·混动", "e:hev", "油电混", "智能电混", "混动", "hev", "mhev", "轻混")):
        return "油电混动"

    # 2. 懂车帝官方标签（注意：懂车帝 new_energy_type=4 含新势力多动力新能源车系）
    if dcd_energy_tag in ("纯电动", "插电混动", "增程式"):
        return dcd_energy_tag

    # 3. 已知全系纯电/增程/插混新能源品牌与子序列启发式（同时检查 brand 与 series_name）
    combined_brand_text = f"{brand} {series_name or ''}"
    pure_ev_brands = {
        "特斯拉", "蔚来", "小鹏", "极氪", "埃安", "极狐", "欧拉", "smart",
        "智己", "小米", "乐道", "几何", "哪吒", "萤火虫", "firefly", "极越", "智界", "享界", "尊界",
        "icar", "iCAR", "星纪元", "睿蓝", "纳米", "奔腾小马", "极星", "路特斯", "奕派",
    }
    if any(b.lower() in combined_brand_text.lower() for b in pure_ev_brands):
        if any(k in text for k in ("增程", "reev")):
            return "增程式"
        return "纯电动"

    # 明确的新能源插混子序列（如奇瑞风云、捷途山海、哈弗猛龙/枭龙、吉利银河L/星舰/星耀、传祺E8/E9/ES9、荣威D7、魏牌蓝山/高山）
    phev_series_keywords = (
        "风云", "山海", "猛龙", "枭龙", "蓝山", "高山", "星舰", "星耀", "银河l6", "银河l7", "银河a7",
        "领克07", "领克08", "领克09 em", "启源a05", "启源a06", "启源q05", "启源q07",
        "传祺e8", "传祺e9", "传祺es9", "传祺向往", "荣威d7", "荣威d5x", "五菱星光", "宝骏云海",
        "红旗hs3 phev", "红旗hs7 phev", "蓝电", "瑞虎8 pro新能源", "瑞虎9 c-dm",
    )
    if any(k in text for k in phev_series_keywords):
        if "ev" in text or "纯电" in text:
            return "纯电动"
        return "插电混动"

    # 明确的纯电子序列（如银河E5/E8/星愿、长安启源A07/E07、五菱缤果/宏光MINIEV/星光S EV、吉利星愿/熊猫）
    bev_series_keywords = (
        "银河e5", "银河e8", "星愿", "缤果", "宏光miniev", "熊猫", "宝骏悦也", "宝骏云朵",
        "长安lumin", "深蓝l07 ev", "启源a07", "启源e07", "奔腾小马", "零跑t03", "零跑b10", "零跑a10",
        "元plus", "元up", "海鸥", "海豚", "海狮07", "海豹06gt", "宋l ev", "秦l ev", "汉l ev", "唐l ev",
        "铂智3x", "铂智4x", "bz3", "bz4x", "id.3", "id.4", "id.6", "id.7", "别克e5", "别克e4",
        "宝马i3", "宝马i5", "宝马ix1", "宝马ix3", "奔驰eqa", "奔驰eqb", "奔驰eqe", "奥迪q4", "奥迪q5 e-tron",
        "红旗e-qm5", "红旗eh7", "红旗天工", "风行星海s7", "马自达ez-6", "日产n7", "日产nx7",
    )
    if any(k in text for k in bev_series_keywords):
        return "纯电动"

    reev_brands = {"理想", "问界", "鸿蒙智行", "深蓝", "阿维塔", "岚图", "零跑"}
    if any(b in combined_brand_text for b in reev_brands):
        if any(k in text for k in ("mega", "i6", "i8", "b10", "t03", "a10", "s05", "l07", "纯电", "ev")):
            return "纯电动"
        return "增程式"

    phev_brands = {"方程豹", "腾势", "仰望", "比亚迪"}
    if any(b in combined_brand_text for b in phev_brands):
        if any(k in text for k in ("海鸥", "海豚", "元", "e2", "汉ev", "唐ev", "海豹ev", "海狮07", "宋l ev", "秦ev", "ev")):
            return "纯电动"
        return "插电混动"

    if dcd_energy_tag == "油电混动":
        return "油电混动"

    # 4. 型号里含续航里程（如 510km / 605km）且无排量（1.5T/2.0L）通常为纯电
    has_km = bool(re.search(r"\b[2-9]\d{2}\s*km\b", text))
    has_engine = bool(re.search(r"\b\d\.\d\s*[tl]\b", text))
    if has_km and not has_engine:
        return "纯电动"
    if has_km and has_engine:
        return "插电混动"

    return "传统燃油"


def energy_macro_group(energy_type: str | None) -> str:
    """将细粒度能源类型归并为宏观对比组（新能源 vs 传统燃油）。"""
    if energy_type in ("纯电动", "插电混动", "增程式"):
        return "新能源"
    if energy_type == "油电混动":
        return "油电混动"
    return "传统燃油"
