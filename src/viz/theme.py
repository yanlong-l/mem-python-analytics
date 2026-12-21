"""跨平台发表级 Matplotlib 学术视觉主题（Windows / macOS 中文字体零方块兜底）。"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from src.config import ASSETS_DIR

# Nature / Economist 启发色盲友好学术色盘（Okabe-Ito 扩展）
PALETTE = {
    "primary": "#005F99",      # 深海蓝（传统燃油 / 主基调）
    "bev": "#009E73",          # 绿松石（纯电动）
    "phev": "#E69F00",         # 琥珀橙（插电混动）
    "reev": "#D55E00",         # 朱砂红（增程式）
    "hev": "#CC79A7",          # 雅紫红（油电混动）
    "ice": "#3B5B78",          # 钢蓝灰（传统燃油）
    "nev": "#00897B",          # 翡翠绿（新能源总）
    "domestic": "#C62828",     # 中国红（自主品牌）
    "jv": "#1565C0",           # 经典蓝（合资品牌）
    "import": "#6A1B9A",       # 皇室紫（进口品牌）
    "muted": "#6E7B8B",        # 中性灰
    "grid": "#E2E8F0",         # 浅网格线
    "bg": "#FFFFFF",
    "highlight": "#F59E0B",
}

ENERGY_COLORS = {
    "纯电动": PALETTE["bev"],
    "插电混动": PALETTE["phev"],
    "增程式": PALETTE["reev"],
    "油电混动": PALETTE["hev"],
    "传统燃油": PALETTE["ice"],
}

CLUSTER_COLORS = {
    "Q1·国民走量标杆爆款群": "#009E73",
    "Q2·中高端溢价稳价群": "#0072B2",
    "Q3·以价换量深折防守群": "#D55E00",
    "Q4·经济长尾细分观察群": "#64748B",
}


def configure_publication_theme() -> str:
    """自动注册并选择跨平台最佳中文字体，应用 300 DPI 学术论文级 Matplotlib 全局样式。"""
    # 1. 若项目 assets/fonts/ 下放置了自定义开源中文字体（ttf/otf），优先注册
    fonts_dir = ASSETS_DIR / "fonts"
    custom_font_names: list[str] = []
    if fonts_dir.exists():
        for fp in sorted(fonts_dir.glob("*.[to]tf")):
            try:
                fm.fontManager.addfont(str(fp))
                prop = fm.FontProperties(fname=str(fp))
                custom_font_names.append(prop.get_name())
            except Exception:
                pass

    # 2. 按跨平台清晰度优先级检测系统已安装中文字体（兼顾 Windows & macOS & Linux）
    available = {f.name for f in fm.fontManager.ttflist}
    candidates = custom_font_names + [
        "Microsoft YaHei",       # Windows 首选无衬线中文
        "SimHei",                # Windows 备选
        "PingFang SC",           # macOS 首选
        "Hiragino Sans GB",      # macOS 极清晰中文无衬线
        "Heiti TC",              # macOS 备选
        "Arial Unicode MS",      # macOS/Office 通用
        "Noto Sans CJK SC",      # Linux 首选
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
    ]
    chosen = next((f for f in candidates if f in available), "DejaVu Sans")

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [chosen, "DejaVu Sans"],
            "axes.unicode_minus": False,  # 正常显示负号（如 -17.6℃）
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": PALETTE["bg"],
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.85,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E1",
        }
    )
    return chosen


def add_source_footer(fig: plt.Figure, text: str = "数据来源：懂车帝公开销量与关注度接口 + Open-Meteo 历史气象 API + 车质网官方车系树（2023-10 ~ 2026-10，80 城）") -> None:
    """为发表级图表底部统一添加规范的数据来源脚注。"""
    fig.text(0.01, -0.015, text, fontsize=8.5, color="#64748B", ha="left", va="top")
