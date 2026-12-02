# §5.2 总体效果图

本目录读取用户提供的 `physical-write-by-epoch.csv`，负责5.2的a/b/c及合版图。
原始CSV只读，派生数据与绘图脚本同目录保存；不读取示意图数据或用其他版本结果补点。

## 计量口径

- 额外写入 = 业务阶段GC + 直接迁移复制 + 迁移阶段GC，不包含用户写入；账本及b/c图单位TiB。
- CSV的host epoch `e`对应`[2e,2e+2)`；该行迁移发生在epoch末，因此业务epoch `e`配上原表
  `e-1`行的迁移。epoch0的起点迁移为0。原表末epoch7没有迁移，整个八周期复制总量守恒。
- 对齐依据为EXP-0030既有计费记录及
  `experiments/results/EXP-0030-component-turnover-sepbit/analysis/capacity01-u95-complete-20261129/report.md`。
  第一次迁移在6处，计入`[6,8)`，不计入此前`[4,6)`。
- a：完整评估`[6,16)`，业务epoch3–7、迁移源epoch2–6，纵轴为额外写入/用户写入，即WAF−1。
- b：保留全部八周期，图中cycle=epoch+1；阴影标出后四稳定周期cycle5–8，即`[8,16)`。
  正文的持续效果比较只用这四周期，不用前期增长/形成阶段提高降幅。
  上部保留四种方案的额外写入折线，下部以共享周期轴的堆叠柱展示Weave的直接迁移复制与
  迁移阶段GC。首次调整占88.8%的分子、分母均包含这两项，不称为仅直接复制量的占比。
- c：统一以No migration为参照，分别计算balance-only、Curve-cluster和Weave的累计净节省，
  即`E_no_migration([6,g))−E_scheme([6,g))`。从6处首迁预付款开始累计，保留负值；
  同用户写入下，额外写差等于物理写差。图中零线对应No migration基准。
  只报告首次正收益观测边界，不以折线插值得到精确回本时刻。
- 图中横轴的进度区间沿用论文每周期2C的组织；原始CSV和EXP的WSS/C换算身份不改。

输入目前有四种方案：no_migration→No migration，balance→balance-only，
cluster_simple_balance→Curve-cluster，weave→Weave。未包含Curve-cluster + Migrator。
CSV未编码baseline运行版本，显示名转换不等于认定其属于某个旧/新配置；本图不改写历史EXP结果。

## 文件职责

| 文件 | 职责 |
|---|---|
| physical-write-by-epoch.csv | 用户提供的输入账本，保持原字节 |
| make_section52_figures.py | 唯一绘图入口，边界对齐、汇总和输出均由该单次图表脚本完成 |
| extra-write-by-cycle.csv | 对齐后的逐周期写入分项，保留源epoch关系 |
| extra-write-summary.csv | 完整评估窗和后四稳定周期的字节合计、WAF及额外写入降低率 |
| cumulative-extra-write-savings.csv | 图c各方案相对No migration的逐边界累计净节省，包含首迁前后两点 |
| figure52-provenance.json | 来源SHA256、定义、区间、版本边界与复现命令 |
| analysis.md | 后四稳定周期的可复算汇总 |
| fig52a-extra-write-breakdown.* | 完整评估窗的额外写入分解 |
| fig52b-extra-write-by-cycle.* | 全八周期额外写入量折线及Weave逐周期迁移相关写入分解 |
| fig52c-cumulative-extra-write-savings.* | 各迁移方案相对No migration的累计净额外写节省 |
| fig52-overall-effectiveness.* | a/b/c横向合版 |

图形同时输出PDF、可编辑SVG与600dpi PNG，字体Arial。

```bash
python3 paper/figures/5.2/make_section52_figures.py
```

建议合版图注：

*Overall write efficiency. (a) Extra-write breakdown over the full evaluation interval [6,16).
(b) Extra writes in each replay cycle (top) and Weave's direct migration copies and migration-phase GC
(bottom), sharing the cycle axis. Shaded cycles 5–8 correspond to [8,16); the first adjustment accounts
for 88.8% of Weave's total migration-related writes, including both components.
(c) Cumulative net extra-write savings of each migration scheme relative to No migration, starting with
the first migration at progress 6 and including migration copies and all GC writes. Migration costs at a
boundary are assigned to the following cycle.*
