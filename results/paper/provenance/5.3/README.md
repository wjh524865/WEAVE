# §5.3 角色形成与稳定性图

本目录仅用用户提供的五份CSV绘制5.3。原始CSV只读，不读取旧示意图的构造数值。

## 图形与计量口径

- a：6处生成的角色字典及SSD配额；R0/R1/R2为9/29/5盘，中性域21盘，不给中性域赋字典。
- b：按用户参考图的编码展示R0/R1/R2及Neutral，排为2×2面板。每个成分有灰色Global柱、蓝色迁移后组成柱；
  灰色虚线加点为Original pool。Global取`cluster-lifetime-composition-by-window.csv`的4–6窗口，
  before/after取`role-formation-and-lifetime.csv`；均以写量加权，源百分数除100得到概率质量。
  每个角色的Cd注记由原表读取，并与角色字典内成分质量之和独立核对。
  Neutral使用原表十维before/after组成，不赋角色字典或Cd；其蓝柱标为After migration。
  原表`neutral_residual_fraction_pct`没有在当前来源中定义，本图不将其解释为Cd或字典补集。
  提供的十维占比合计为99.995392%–99.998358%，保留原始数值及分母，不重新归一化或补齐；
  每行合计记录在provenance中。
- c：Weave各角色、Neutral及整体的业务阶段WAF，对比balance-only。CSV提供的
  `balance_mean_waf`是所有行共用的集群平均值，所以画共同参考线，不能称为每个角色同盘组的实测值。
  CSV中的Cluster行显示为All SSDs，表示Weave整体，不是Curve-cluster方法。
  本轮协议将该比较用于6–8；WAF表自身没有时间字段，不由脚本推断其它区间。
- 稳定性a：全部八窗的集群寿命成分热图，框出角色形成后的6–16；支持后续周期输入供给的跨窗分析。
- 稳定性b：R0/R1/R2的Cd随窗口末端变化。4–6行的数值匹配6处迁移后的Cd，故首点表示
  首次形成后的历史画像；其后使用提供的逐窗值。集群热图不等同于每个角色本身的稳定性。
- 两张稳定性图分别保存，不生成或保留合版。
- 按用户要求删除画像误差面板；不再生成误差CDF，也不迁往附录。

## 文件职责

| 文件 | 职责 |
|---|---|
| role-dictionary.csv | 原始角色成分集合、盘数与供给统计 |
| role-formation-and-lifetime.csv | 原始角色迁移前后Cd和十维寿命组成 |
| role-waf-vs-balance.csv | 原始Weave角色WAF与balance集群平均对照 |
| cluster-lifetime-composition-by-window.csv | 原始集群十维逐窗组成 |
| role-formation-by-window.csv | 原始角色Cd逐窗值 |
| make_section53_figures.py | 本图组唯一生成入口及数据核验 |
| role-composition-plot-data.csv | b图的40个成分记录和源分布对照；Neutral的字典归属列留空 |
| figure53-provenance.json | 五份输入SHA、窗口、参照和派生规则 |
| analysis.md | 可复算角色Cd摘要及WAF参照边界 |
| fig53a-role-dictionary.* | 生成角色与SSD配额 |
| fig53b-role-composition.* | 参考图式样的三个角色及中性域寿命组成对照 |
| fig53c-role-waf-vs-balance.* | Weave角色/整体WAF与balance集群均值 |
| fig53-stability-a-cluster-composition.* | 稳定性a：集群成分热图 |
| fig53-stability-b-role-composition.* | 稳定性b：角色Cd变化 |

每图输出PDF、可编辑SVG和600dpi PNG，字体Arial。

```bash
python3 paper/figures/5.3/make_section53_figures.py
```

建议英文图注：

*Role formation and GC behavior. (a) Generated role dictionaries and SSD counts at progress 6.
(b) Write-weighted lifespan compositions of the global workload, the original SSD pool, and the
post-migration pool for each role and the neutral domain, evaluated using the same historical profile
window. The neutral domain has no prescribed dictionary and is not assigned a Cd value.
(c) User-phase WAF of each Weave role and
the whole cluster over [6,8), compared with the cluster-average WAF of balance-only.*

*Cluster-wide lifespan-component shares across observation windows. The outlined columns cover [6,16),
after the first role formation.*

*Realized role-component fractions across successive window ends.*
