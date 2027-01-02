# 2025 ICM Problem D — A Roadmap to a Better City (Baltimore)

**2025 美赛 D 题（巴尔的摩城市交通网络重构）全套建模文档、耦合求解代码、审计数据表与论文级矢量配图仓库。**  
全仓库按问题模块（`cleaned_data/` → `Problem_1/` → `Problem_2/` → `Problem_3/`）严格解耦组织，所有代码均使用**相对路径**，队友克隆仓库后可直接跨机复现；所有论文图均导出无损矢量格式（`.pdf` Type-42 字体 + 可编辑 `.svg`）及 `300-DPI .png` 预览。

### 全题总体技术路线图（Master Technical Roadmap）

![2025 ICM Problem D Master Technical Roadmap](figures/fig00_overall_problem_flowchart.png)

矢量原图：[`figures/fig00_overall_problem_flowchart.pdf`](figures/fig00_overall_problem_flowchart.pdf) · [`figures/fig00_overall_problem_flowchart.svg`](figures/fig00_overall_problem_flowchart.svg) · 复现脚本：[`plot_overall_flowchart.py`](plot_overall_flowchart.py)

---

## 一、全仓库目录结构（Repository Structure）

```text
2025-icm-problem-d/
├── 2025_ICM_Problem_D.pdf               # 官方英文原题
├── 2025_ICM_Problem_D_中文翻译.md        # 题目中文精译
├── 2025_Problem_D_Data.zip              # 原始官方数据包（只读保留）
├── requirements.txt                     # Python 依赖环境清单
├── clean_data.py                        # 原始数据清洗与拓扑校验流水线
├── cleaned_data/                        # 清洗后的驾车网/步行网/AADT/公交站点与线路表
├── plot_overall_flowchart.py            # 全题总技术路线图绘制脚本（基于 mcm-figures，ocean 主题）
├── plot_lib/                            # 根目录内置 mcm-figures 绘图引擎（脱离全局路径复现）
│   ├── mcm_style.py
│   └── diagram_kit.py
├── figures/                             # 全题总览图输出（fig00_overall_problem_flowchart.{pdf,svg,png}）
│
├── Problem_1/                           # 第一问：Key Bridge 坍塌冲击与重建评估 (v5.2)
│   ├── code/
│   │   ├── q1_model_solve.py            # Q1 建模与求解器 (13 分区双层 OD 反推 + BFW-UE + Akçelik)
│   │   ├── q1_visualize_oprize.py       # Q1 O 奖论文风矢量图脚本 (5 组)
│   │   └── q1_visualize.py              # Q1 标准版配图脚本 (5 组)
│   ├── results/                         # Tables 1–4、标定 13×13 OD 矩阵与 q1_master_results.json
│   ├── figures/{oprize,standard}/       # Q1 全套矢量图 (.pdf / .svg / .png)
│   └── README.md                        # Q1 算法公式、核心指标与审计说明
│
├── Problem_2/                           # 第二问：Project I 南巴尔的摩公交优先与 500m 慢行走廊 (v2.1)
│   ├── code/
│   │   ├── q2_model_solve.py            # Q2 建模与耦合求解器 (58 线重构 + 三层公交超图 + 阻尼不动点)
│   │   └── q2_visualize_oprize.py       # Q2 论文矢量图脚本
│   ├── results/                         # Tables 1–4、58 线重构审计、B1 走廊边集、2,649 站 Lorenz 表
│   ├── figures/                         # Q2 组合矢量图 + single_clean/ 单图版参考集
│   └── README.md                        # Q2 数学模型、2×2 桥梁策略对比与诚实审计
│
└── Problem_3/                           # 第三问：Project II 西巴尔的摩 US-40 缝合、全城 14 指标评价与市长备忘录 (v3.2)
    ├── 第三问建模思路.md                  # ★ Q3 v3.2 最终数学建模定稿（完整参数、公式与算法论证）
    ├── 问题三v3.1模型审查与修改建议.md    # 协作者技术审查意见（已 100% 吸收至 v3.2）
    ├── code/
    │   ├── q3_model_solve.py            # ★ Q3 统一对称基线 P0 + C1–C6 + S_12 全耦合求解与评价引擎
    │   ├── q3_visualize_mcm.py          # ★ Q3 正式论文配图脚本（基于 mcm-figures：2 张纯矢量框架图 + 7 张数据图）
    │   ├── q3_visualize_clean.py        # Q3 带标题单图汇报/预览脚本（6 张）
    │   └── plot_lib/                    # 内置 mcm-figures 绘图引擎（队友免安装外部依赖直接运行）
    │       ├── mcm_style.py             # 统一 6.5 in 物理页宽、8pt 字体与 ocean 学术主题
    │       └── diagram_kit.py           # 纯矢量流程图/模型框架图绘制组件库
    ├── results/                         # Tables 1–5、US-40 拓扑手术审计表、2,649 站 Lorenz 表与 master JSON
    ├── figures/
    │   ├── mcm_paper/                   # ★ 正式插入 LaTeX/Word 正文的 9 组标准图 (.pdf / .svg / .png)
    │   └── single_clean/                # 带图内标题的 6 组清爽单图预览集 (.pdf / .svg / .png)
    └── README.md                        # ★ Q3 队友导读、代码模块映射、核心结论表与 LaTeX 图注速查
```

---

## 二、全题目代码与功能总表（队友阅读与写作导航）

| 阶段 | 脚本路径 | 代码角色 | 核心模型与算法 | 主要输出目录 |
|---|---|---|---|---|
| **0. 数据层** | `clean_data.py` | 数据清洗 | 驾车/步行图连通分量提取、OSM 车道与限速修复、MDOT AADT 匹配、公交站点清洗 | `cleaned_data/` |
| **0. 总览图** | `plot_overall_flowchart.py` | 论文总览图 | 基于 `plot_lib/{mcm_style,diagram_kit}.py` 绘制 Q1–Q3 及市长备忘录四阶段技术路线图 | `figures/` |
| **1. 第一问** | `Problem_1/code/q1_model_solve.py` | 建模+求解 | 13 分区双层熵正则 WLS OD 反推（`L-BFGS-B`）+ 双共轭 Frank-Wolfe（`BFW`）+ `Akçelik` 排队延误 | `Problem_1/results/` |
| **1. 第一问** | `Problem_1/code/q1_visualize_oprize.py` | 论文绘图 | 断桥流量重分配弦图、货运绕行与安全、情景消融、利益相关者与标定敏感性 | `Problem_1/figures/oprize/` |
| **2. 第二问** | `Problem_2/code/q2_model_solve.py` | 建模+求解 | 切向内积 58 条公交线拓扑重构、`2.0 km` 步行缩并三层超图、`2×2` Hanover 桥测试、`ω=0.50` 阻尼不动点 | `Problem_2/results/` |
| **2. 第二问** | `Problem_2/code/q2_visualize_oprize.py` | 论文绘图 | Project I 走廊蓝图、`S0–S4` 消融与夜间大考、桥梁 `BFW` 反馈、全市 `2,649` 站基尼与龙卷风图 | `Problem_2/figures/` |
| **3. 第三问** | `Problem_3/code/q3_model_solve.py` | **建模+求解** | 对称 `1,921` 支路 `P0` 基线、`US-40` 凹槽拓扑手术（`C1–C6`）、3c 施工期 Braess 漏斗测试、设施分级 `SRI`、`200 m` 声学网格、`Shrinkage-CRITIC × KL + VIKOR`、`10,000` 次蒙特卡洛、`S_12` 市长备忘录协同 | `Problem_3/results/` |
| **3. 第三问** | `Problem_3/code/q3_visualize_mcm.py` | **正式论文图** | 调用 `code/plot_lib/{mcm_style,diagram_kit}.py`（`ocean` 主题、`6.5 in` 物理宽）：**2 张纯矢量流程框架图 + 7 张核心数据/空间图** | `Problem_3/figures/mcm_paper/` |
| **3. 第三问** | `Problem_3/code/q3_visualize_clean.py` | 汇报预览图 | 对标 `Problem_2/figures/single_clean/` 的带标题单图集（6 张） | `Problem_3/figures/single_clean/` |

> **注**：`Problem_3/code/q3_model_solve.py` 会通过相对路径自动复用 `Problem_1/code/q1_model_solve.py` 中的 `BFW+Akçelik` 路网均衡内核与 `Problem_2/code/q2_model_solve.py` 中的 58 线三层公交超图引擎，保证第一、二、三问底层物理参数与路网阻抗 **100% 严格一致**。

---

## 三、跨机一键复现步骤（Quick Start）

1. **安装环境依赖**（Python 3.10+）：
   ```bash
   pip install -r requirements.txt
   ```
2. **数据清洗**（若 `cleaned_data/` 已存在可跳过）：
   ```bash
   python clean_data.py
   ```
3. **第一问求解与出图**：
   ```bash
   python Problem_1/code/q1_model_solve.py
   python Problem_1/code/q1_visualize_oprize.py
   ```
4. **第二问求解与出图**：
   ```bash
   python Problem_2/code/q2_model_solve.py
   python Problem_2/code/q2_visualize_oprize.py
   ```
5. **第三问全量耦合求解与正式论文出图**：
   ```bash
   python Problem_3/code/q3_model_solve.py
   python Problem_3/code/q3_visualize_mcm.py
   python Problem_3/code/q3_visualize_clean.py
   ```
6. **全题总体技术路线图**：
   ```bash
   python plot_overall_flowchart.py
   ```

各问详细数学公式、表格解读与局限性审计请直接查阅：
- 第一问说明：[`Problem_1/README.md`](Problem_1/README.md)
- 第二问说明：[`Problem_2/README.md`](Problem_2/README.md)
- **第三问导读、结果与 LaTeX 图注速查**：[`Problem_3/README.md`](Problem_3/README.md) 及 [`Problem_3/第三问建模思路.md`](Problem_3/第三问建模思路.md)
