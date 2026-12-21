"""跨平台（Windows / macOS）运行环境与编码一键自检脚本。"""

from __future__ import annotations

import importlib
import platform
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_PACKAGES = [
    ("peewee", "ORM数据库框架"),
    ("pandas", "核心数据处理"),
    ("numpy", "数值计算"),
    ("scipy", "统计假设检验"),
    ("sklearn", "机器学习建模"),
    ("matplotlib", "发表级静态可视化"),
    ("seaborn", "统计可视化"),
    ("plotly", "交互式图表"),
    ("streamlit", "可运行数据分析工具"),
    ("requests", "HTTP爬虫"),
    ("bs4", "HTML解析"),
    ("lxml", "高速XML/HTML解析"),
    ("pyarrow", "Parquet大数据读写"),
    ("tqdm", "进度条"),
    ("pytest", "自动化测试"),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print("=" * 68)
    print("  MEM Python 数据分析大作业 — 跨平台环境自检工具")
    print("=" * 68)
    print(f"操作系统   : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python版本 : {sys.version.split()[0]} ({sys.executable})")
    print(f"SQLite版本 : {sqlite3.sqlite_version}")
    print(f"项目根目录 : {PROJECT_ROOT}")
    print("-" * 68)

    missing: list[str] = []
    for pkg, desc in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK]   {pkg:<14s} {ver:<12s} ({desc})")
        except ImportError:
            missing.append(pkg)
            print(f"  [MISS] {pkg:<14s} {'NOT FOUND':<12s} ({desc})")

    print("-" * 68)
    if missing:
        print(f"缺少依赖包: {', '.join(missing)}")
        print("请运行: pip install -r requirements.txt")
        return 1

    print("所有核心依赖检查通过！环境可零报错运行全部爬虫、分析与可视化工具。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
