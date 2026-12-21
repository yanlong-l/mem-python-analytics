"""通过临时鉴权端点将静态页面、JSON 数据包、10 幅 300 DPI 图表及大数据集安全上传至 Cloudflare R2。"""

from __future__ import annotations

import mimetypes
import os
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FILTERED_DIR, PROCESSED_DIR, PUB_FIG_DIR, RESULTS_DIR


def main() -> int:
    base_url = os.environ.get("CF_WORKER_URL", "https://python-data-analytics.yanlong.org").rstrip("/")
    token = os.environ.get("CF_UPLOAD_TOKEN", "").strip()
    if not token:
        print("ERROR: 请通过环境变量 CF_UPLOAD_TOKEN 传入上传令牌", file=sys.stderr)
        return 1

    upload_plan: list[tuple[str, Path, str]] = [
        ("web/login.html", PROJECT_ROOT / "web" / "public" / "login.html", "text/html; charset=utf-8"),
        ("web/index.html", PROJECT_ROOT / "web" / "public" / "index.html", "text/html; charset=utf-8"),
        ("web/data/dashboard.json", PROJECT_ROOT / "web" / "data" / "dashboard.json", "application/json; charset=utf-8"),
        ("web/data/city_top.json", PROJECT_ROOT / "web" / "data" / "city_top.json", "application/json; charset=utf-8"),
        ("web/data/series_ts.json", PROJECT_ROOT / "web" / "data" / "series_ts.json", "application/json; charset=utf-8"),
        ("datasets/auto_quality.db.zip", PROJECT_ROOT / "web" / "data" / "auto_quality.db.zip", "application/zip"),
        ("datasets/monthly_sales_cleaned.csv", PROCESSED_DIR / "monthly_sales_cleaned.csv", "text/csv; charset=utf-8"),
        ("datasets/city_spatiotemporal_panel.csv", PROCESSED_DIR / "city_spatiotemporal_panel.csv", "text/csv; charset=utf-8"),
        ("datasets/series_market_profile.csv", PROCESSED_DIR / "series_market_profile.csv", "text/csv; charset=utf-8"),
        ("datasets/01_mainstream_series_3yr_panel.csv", FILTERED_DIR / "01_mainstream_series_3yr_panel.csv", "text/csv; charset=utf-8"),
        ("datasets/03_deep_price_war_discount_models.csv", FILTERED_DIR / "03_deep_price_war_discount_models.csv", "text/csv; charset=utf-8"),
        ("datasets/15_home_bias_oem_effect.csv", RESULTS_DIR / "15_home_bias_oem_effect.csv", "text/csv; charset=utf-8"),
        ("datasets/top100_manual_audit_sheet.xlsx", PROJECT_ROOT / "team_work" / "data_audit" / "top100_manual_audit_sheet.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    ]
    for png in sorted(PUB_FIG_DIR.glob("*.png")):
        upload_plan.append((f"figures/{png.name}", png, "image/png"))

    sess = requests.Session()
    ok_cnt = 0
    for r2_key, fpath, ctype in upload_plan:
        if not fpath.exists():
            print(f"[SKIP] missing {fpath}")
            continue
        url = f"{base_url}/api/admin/r2/{r2_key}"
        size_kb = fpath.stat().st_size / 1024.0
        with fpath.open("rb") as fh:
            resp = sess.put(
                url,
                data=fh,
                headers={"X-Upload-Token": token, "Content-Type": ctype},
                timeout=120,
            )
        if resp.status_code == 200:
            ok_cnt += 1
            print(f"[OK]   {r2_key:<46s} ({size_kb:8.1f} KB)")
        else:
            print(f"[FAIL] {r2_key:<46s} HTTP {resp.status_code}: {resp.text[:200]}", file=sys.stderr)
            return 1

    print(f"\n全部 {ok_cnt} 个文件成功上传至 Cloudflare R2 (mem-python-analytics-data)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
