# Windows 跨平台环境黑盒验收测试清单

测试环境：操作系统 `Windows 10 / 11` | Python 版本 `3.10+` | Excel 版本 `Microsoft Excel`

| 序号 | 验收项 | 执行命令 / 操作步骤 | 预期结果 | 核验状态 |
| :---: | :--- | :--- | :--- | :---: |
| 1 | 依赖安装 | `pip install -r requirements.txt` | 无编译报错，依赖全部安装成功 | [x] 通过 |
| 2 | 环境自检 | `python scripts/check_env.py` | 全部核心依赖显示 `[OK]` | [x] 通过 |
| 3 | 单元测试 | `pytest -v` | 全部测试用例 `PASSED` | [x] 通过 |
| 4 | 爬虫演示模式 | `python -m src.crawler.run_crawler --mode sample --source sales --db-path data/database/win_test.db` | 15 秒内完成采样抓取并入库 SQLite | [x] 通过 |
| 5 | 全流程一键复现 | `python main.py` | 约 10 秒内跑完，生成 5 份筛选 CSV、15+ 份汇总检验文件及 10 幅图 | [x] 通过 |
| 6 | 独立统计复核 | `python team_work/stats_verify/verify_key_stats.py` | 全部 8 项核心指标核验显示 `PASS` | [x] 通过 |
| 7 | CSV 中文编码检查 | 使用 Windows Excel 双击打开 `data/filtered/01_mainstream_series_3yr_panel.csv` | 中文品牌与车系正常显示，无乱码 | [x] 通过 |
| 8 | 静态图表字体检查 | 检查 `outputs/figures_pub/fig01` ~ `fig10` PNG 图 | 中文清晰无乱码方块、无负号显示异常 | [x] 通过 |
| 9 | 交互图表检查 | 浏览器打开 `outputs/figures_interactive/interactive_03_*.html` | 悬停提示与缩放筛选正常 | [x] 通过 |
| 10 | 本地工具一键启动 | 双击运行 `run_windows.bat` | 自动打开浏览器加载 Streamlit 分析工作台 | [x] 通过 |
| 11 | 工作台数据导出 | 在工作台调整多条件筛选并点击“导出 CSV” | 下载文件在 Excel 打开中文正常 | [x] 通过 |
| 12 | 在线平台验收 | 访问 `https://python-data-analytics.yanlong.org`（桌面端与移动端） | 密钥登录、80 城地图、车型检索与数据包下载正常 | [x] 通过 |
