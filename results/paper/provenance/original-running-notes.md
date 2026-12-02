# Weave 实验图：代码、数据与运行说明

本包整理于 2026-12-02，覆盖本轮实验 Figure 1–9（最终论文中的编号可随前文变化）。
使用最后确认的字体、颜色、图例、子图组合与高度。Figure 1(c) 已修正为相对
**No migration** 的 **+456.6 TiB**；(a)(b) 的降幅仍相对 Balance-only。

## 1. 包含内容

| 路径 | 内容 |
|---|---|
| `run.py` | 一条命令绘制全部 9 张图，检查字体和数据完整性，整理输出文件名 |
| `requirements.txt` | 本次重绘使用的 Python 库版本 |
| `code/make_layout_figures.py` | Figure 1–8 的最新绘图代码，以及共用的字体、配色、边框和尺寸定义 |
| `code/make_sensitivity_figure.py` | Figure 9 的单栏三子图绘图代码 |
| `code/data52.py` | 原 5.2 脚本中的周期对齐、汇总和累计节省计算 |
| `code/data53.py` | 原 5.3 脚本中的数据读取、成分向量和一致性核验 |
| `code/audit_panel_alignment.py` | 随包提供的多子图对齐检查；运行时无需安装任何作图 skill |
| `data/5.2/`–`data/5.5/` | 14 份完整 CSV，原字节保留：10 份直接输入和 4 份已有派生表 |
| `data/SHA256.json` | 全部 CSV 的校验值 |
| `reference-pdf/` | 9 张已确认的最新 PDF，可直接使用或与重绘结果比对 |
| `provenance/` | 来源说明、原有统计说明与打包记录；其中历史命令和旧图名仅作为来源记录 |
| `verification.json` | 本包实际重绘后的验证结果 |
| `MANIFEST.sha256.json` | 包内交付文件的校验值（不包含该清单自身） |

这是独立的**作图复现包**，包含绘制这些图所需的实验统计数据。解压后不依赖原项目、
作者本机目录或外部 CSV；运行时不下载数据、不重跑模拟实验、不编译 LaTeX。

## 2. 安装环境与运行

要求 Python 3.9 或更新版本。已实际验证的环境为 Python 3.9.6、Matplotlib 3.9.4、
NumPy 2.0.2、Pillow 11.3.0。建议使用独立虚拟环境。

macOS / Linux：在解压后的 `Weave-Plotting-20261202` 文件夹内执行：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Windows PowerShell：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

已有上述依赖时，可直接执行 `python3 run.py`。不需要图形桌面或 LaTeX。
脚本采用非交互式 Agg 后端，所有输入路径相对于压缩包本身解析。

### Arial 字体

为保持最终字号和排版，使用 **Arial Regular + Arial Bold**，数学符号使用 Matplotlib
自带的 STIX。Arial 字体文件未随包分发；已有系统字体时会自动识别。
没有 Arial 时，脚本会明确报错，避免静默替换字体造成标题换行或裁切。
可将有使用许可的 Arial 常规体和粗体 `.ttf` / `.otf` 放入同一个目录，再执行：

```sh
python run.py --font-dir /path/to/arial-fonts
```

使用原字体版本与锁定的库版本可最大程度复现已确认结果。
`output/run-report.json` 会记录本次字体文件名及 SHA-256。

### 输出位置

运行完成后得到：

| 路径 | 输出 |
|---|---|
| `output/pdf/Figure-1.pdf`–`Figure-9.pdf` | 9 个独立矢量 PDF |
| `output/svg/Figure-1.svg`–`Figure-9.svg` | 可编辑 SVG |
| `output/png/Figure-1.png`–`Figure-9.png` | 600 dpi PNG |
| `output/qa/` | 多面板对齐、坐标框高度及 Figure 9 版式记录 |
| `output/run-report.json` | 依赖版本、字体、输入校验、关键标注和输出校验值 |

指定其他输出目录：

```sh
python run.py --output ./my-figures
```

再次运行会更新该输出目录中的图文件，`data/` 和 `reference-pdf/` 保持不变。
PDF 自带生成时间，因此重绘后文件 SHA-256 可能不同；应比较页面内容和最终显示尺寸。

## 3. 图与数据对应关系

下表中的数据路径均相对于 `data/`。

| 图 | 内容 | 直接使用的数据 |
|---|---|---|
| Figure 1 | 总体额外写入、周期变化、累计节省 | `5.2/physical-write-by-epoch.csv` |
| Figure 2 | 角色目标成分与 SSD 数量 | `5.3/role-dictionary.csv` |
| Figure 3 | 各角色 WAF 与 Balance-only 均值 | `5.3/role-waf-vs-balance.csv` |
| Figure 4 | Global / Before / After 组成与 $C_d$，2×2 子图 | `5.3/role-dictionary.csv`、`role-formation-and-lifetime.csv`、`cluster-lifetime-composition-by-window.csv` |
| Figure 5 | 各窗口的集群寿命成分写入份额 | `5.3/cluster-lifetime-composition-by-window.csv` |
| Figure 6 | R0/R1/R2 后续窗口曲线 | `5.3/role-formation-by-window.csv` |
| Figure 7 | 保留参数 η 的迁移投入与布局保持代价 | `5.4/eta-layout-lifetime.csv` |
| Figure 8 | 复制占用上限 α 的写入代价与批次传输时间 | `5.4/alpha-migration-cost.csv` |
| Figure 9 | OP、盘内机制、角色生成阈值 q 的敏感性 | `5.5/sensitivity-business-waf.csv`、`q-role-formation.csv` |

Figure 2–6 共用 5.3 的整组读取与交叉校验，因此应保留该目录中的全部输入表。
另外保留以下原有派生表以便查数；重绘直接使用上表中的输入，不会覆盖这些派生表：

- `5.2/extra-write-by-cycle.csv`：对齐后的逐周期写入。
- `5.2/extra-write-summary.csv`：完整评估窗与持续运行窗的汇总。
- `5.2/cumulative-extra-write-savings.csv`：相对 No migration 的累计节省。
- `5.3/role-composition-plot-data.csv`：各角色成分的原有绘图明细。

CSV 中原有 `host_*`、`role_component_fraction_pct`、`waves` 等字段名保留；图面沿用
已确认的 User-phase GC、Migration copy、Migration GC、$C_d$ 和 batches 等显示名称。

## 4. 数值计算与统计口径

- Figure 1 的额外写入为业务 GC、迁移复制与迁移 GC 之和。原账本 epoch `e` 的迁移
  发生在该周期末，所以图中业务周期 `e` 搭配原表 `e−1` 的迁移费用；首个周期为零。
  `data52.load_rows()` 保留原有对齐与复制总量守恒检查。
- Figure 1(a) 统计 `[6,16)`，纵轴为额外写入 / 用户写入，即 WAF−1；(b) 展示八个周期，
  后四周期 `[8,16)` 用于持续运行降幅。(a)(b) 的 17.97% / 21.79% 均相对 Balance-only。
- Figure 1(c) 的全部曲线以 No migration 为参照。Weave 在 G=16 的累计节省为
  `456.568475 TiB`，标为 `+456.6 TiB`，末端括线起点为零。首迁费用计入起点，保留初期负值。
- Figure 3 的 Balance-only 参考线来自 CSV 中的集群均值，不是每个角色的配对盘组结果。
- Figure 4/5 使用原始成分份额，不额外补齐到 100%，不进行插值或平滑。
- Figure 7(b) 使用原 CSV 的 `total_extra_write_*` 总量列，再除以窗口数。原表总量与分项
  重算存在少量差异，当前包保持已确认图的口径；不在打包时更改数值。
- Figure 8 的 `waves` 列在图上显示为 batches；归一化传输时间直接来自 CSV。
  η 和 α 均按离散配置等距排列。
- Figure 9 的 WAF 为用户阶段 WAF，不含迁移费用；OP 对比使用来源说明中的共同可用 SSD
  子集，不能把该组数值解释为 64 盘整体聚合。

原有来源 README、analysis 和 provenance JSON 保存在 `provenance/5.*`，用于查看数据
来历及统计边界；其中指向原实验目录的路径是历史来源标识，不是本包运行依赖。
5.5 原始材料未包含其旧 README 提及的绘图脚本及 provenance JSON，本包使用当前
最新版 `make_sensitivity_figure.py` 和两份原始 CSV 完成重绘。

## 5. 修改样式与数据

- 共用配色、字体、线宽、图例和边框：`code/make_layout_figures.py` 顶部常量与 rcParams。
- 坐标框基本高度：`BASE_PANEL_PT = 53.30426052145598`，对应最初高度 ×1.5×1.2。
  Figure 1(b) 上下两个坐标框和间距合计为 H；Figure 4 每个子图为 H。
- Figure 1 已局部放大字体 10%；Figure 7/8/9 子图标题保持 6.48 pt 的最终显示大小。
- Figure 1 按双栏宽度约 504.40 PDF pt 插入；Figure 2–9 按单栏约 240.25 PDF pt 插入。
  各源 PDF 宽度由代码补偿，字号应以论文最终插入比例判断。
- Figure 9 共享配色和字体基准，三组图例同排，三个子图标题均为单行。
- Weave 使用珊瑚色；角色使用橙红色深浅和不同线型。图形不包含整篇论文图注。
- 修改 CSV 后可再次执行 `python run.py`；脚本会提示输入相对原包的变更，并校验绘制前后
  数据没有被修改。统计字段之间必须满足原有一致性约束。

本包提取了旧 5.2/5.3 脚本中真正使用的数据函数，保留其计算代码，未带入旧风格绘图和
写回 CSV 的入口；最新版渲染函数保持原样，仅调整导入及文件路径以便独立运行。

## 6. 验证记录

交付前在原项目外的临时目录运行 `python3 run.py`，检查全部 9 个 PDF、SVG 和 PNG
均成功生成、14 份输入 CSV 未被修改，并将重绘 PDF 与 `reference-pdf/` 逐张比较。
实际结果见 `verification.json`。运行时的对齐检查由随包代码自动执行。
