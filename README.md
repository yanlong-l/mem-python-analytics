# 中国乘用车市场电动化转型与价格竞争实证分析系统

> 北京航空航天大学（BUAA）工程管理（MEM）《Python数据分析与应用》课程项目仓库 (`mem-python-analytics`)

## 项目简介

本项目整合 **2023 年 10 月至 2026 年 10 月（37 个月，累计零售 6,543.72 万辆）** 全国乘用车月度零售数据、**全国 80 座不同能级城市**的本地零售销量、经销商终端报价与线上日均关注度，以及 **Open-Meteo 80 城逐日实测历史气象数据（90,160 条）**，围绕电动化转型、气候约束下的技术路线替代、区域消费梯度、终端价格竞争与流量转化效率开展系统实证分析。

## 核心架构与功能模块

- **多源合规数据采集（`src/crawler/`）**：覆盖懂车帝公开榜单接口（月度零售、80 城本地销量/报价/关注度）、Open-Meteo 历史气象归档多坐标批量 API 及车质网官方品牌车系与缺陷分类体系；支持礼貌限速、断点续传与采集日志审计。
- **关系型数据库与 ORM 存储（`src/db/`）**：基于 **SQLite（WAL 模式 + 外键约束）+ Peewee ORM 4.5.3** 设计 11 张规范化关系表，累计入库 **181,414 条记录**（核心事实与逐日气象面板 174,114 行）。
- **数据处理与多维分析（`src/processing/`、`src/analysis/`）**：涵盖 12+ 类 Pandas 清洗与特征工程、5 组业务多条件筛选（UTF-8-SIG 编码导出）、8 组多维分组汇总、8 项非参数假设检验、4 组 80 城截面多元线性回归（OLS）、本土制造基地主场效应配对检验、综合竞争力评分卡及 K-Means（$k=4$）聚类建模。
- **高质量可视化与双端交互工具（`src/viz/`、`app.py`、`web/`）**：输出 10 幅 300 DPI Matplotlib 静态图表（PNG + PDF）与 4 个 Plotly 离线交互 HTML；配套本地跨平台 **Streamlit 交互分析工作台**（`app.py`）与在线演示平台（https://python-data-analytics.yanlong.org）。

## 快速开始（Windows / macOS 通用）

### 1. 环境准备与自检
```bash
pip install -r requirements.txt
python scripts/check_env.py
```

### 2. 一键运行全流程分析与出图
```bash
# 基于本地 SQLite 数据库一键复现全部清洗、筛选、统计检验、建模与 10 幅图表（约 9 秒）
python main.py

# 如需在线采样爬取演示（约 15 秒）：
python -m src.crawler.run_crawler --mode sample --source sales --db-path data/database/demo.db
```

### 3. 独立基础 Pandas 统计复核与单元测试
```bash
python team_work/stats_verify/verify_key_stats.py
pytest -v
```

### 4. 启动本地交互分析工作台
```bash
# macOS
./run_mac.sh

# Windows（或直接双击 run_windows.bat）
streamlit run app.py
```

## 目录结构

```text
├── main.py                           # 全流程一键复现入口
├── app.py                            # 本地 Streamlit 交互分析工作台
├── run_mac.sh / run_windows.bat      # macOS / Windows 一键启动脚本
├── src/
│   ├── config.py / city_catalog.py   # 路径配置与 80 城地理经济基准目录
│   ├── crawler/                      # 多源合规采集脚本（dongchedi / open_meteo / auto12365）
│   ├── db/                           # Peewee ORM 11 表模型与幂等仓储层
│   ├── processing/                   # 数据体检、清洗、5 组条件筛选与 8 组分组汇总
│   ├── analysis/                     # 描述统计、非参数检验、OLS 回归、主场效应与聚类建模
│   ├── viz/                          # 10 幅 300 DPI 静态图表与 4 个 Plotly 交互图表
│   └── utils/                        # 日志工具与跨源车系名称归一化
├── scripts/                          # 环境自检与 Web 数据导出脚本
├── team_work/                        # 案例卡片、人工抽样审计、独立 Pandas 复核、图表核验与验收清单
├── tests/                            # pytest 核心单元测试
├── web/                              # 在线交互演示前端与 Cloudflare Worker 源码
├── data/                             # filtered（筛选队列）/ results（汇总与建模输出）
└── outputs/                          # figures_pub（10 幅 300 DPI 图）/ figures_interactive（4 个交互图）
```
