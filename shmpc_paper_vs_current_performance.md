# SHMPC.pdf 与当前实现性能对比报告

## 1. 结论先行

当前实现已经证明 SHMPC 方法链路是通的：可以构造 shrinking-horizon QP，可以通过当前 GenHel 非线性 plant 闭环运行，可以处理输入约束、输入增量约束、deck-Z 约束、CETI plant-only 扰动和 Case D 风格模型失配。

但从论文 Table 1-5 的数值精度看，当前结果还不能称为“完全复现论文效果”。更准确的判断是：

| 维度 | 当前评价 |
|---|---|
| SHMPC 算法结构 | 较好，核心形式基本一致 |
| A/B 低速 nominal / constrained 场景 | 定性复现较好，位置误差约 0.13 m，未达到论文毫米/亚毫米级 |
| C/D 扰动与模型失配场景 | 能稳定跑通，deck 约束满足，位置误差约 0.17-0.25 m，明显大于论文毫米级 |
| E 最高 EI / 高速困难场景 | 只实现了高速度 surrogate，经过本轮调参后 X 方向误差约 0.63 m，仍明显大于论文 |
| 与论文完全一致性 | 不成立，原因是模型、数据、采样、权重、求解器、扰动强度都有替代或调参 |

一句话判断：当前复现对“证明方法已接入并可工作”是良好的；对“复现论文中 SHMPC 的最终数值性能”还不够好，尤其是 Case E。

## 2. 数据来源

论文侧数据来自当前解析文件：

- `paper/output/docling/SHMPC.md`
- 原始 PDF：`SHMPC.pdf`

当前实现数据来自：

- `outputs/shmpc_case_ab/case_a_metadata.txt`
- `outputs/shmpc_case_ab/case_b_metadata.txt`
- `outputs/shmpc_case_cde_tuned_final/case_c_metadata.txt`
- `outputs/shmpc_case_cde_tuned_final/case_d_metadata.txt`
- `outputs/shmpc_case_cde_tuned_final/case_e_metadata.txt`

注意：PDF 的表格跨栏排版导致 `marker` 输出中顺序有错乱，但 `docling` 解析出的 Table 1-5 可读。以下论文数值按 `docling` 表格整理。

## 3. 论文 SHMPC 测试结果摘要

论文 Case A-E 的主要设定：

| Case | 论文工况 | 论文时域 |
|---|---|---|
| A | 无约束，SCONE 低速数据，平均前飞速度 `2.48 m/s`，EI=`1.4` | `H_m=350`, `dt=1/120 s`, `2.9166 s` |
| B | 与 A 相同，加入输入、输入速率、deck-Z 约束 | `H_m=350`, `2.9166 s` |
| C | B + CETI，`U_inf=15 m/s`, turbulence intensity `3 m/s` | `H_m=450`, `3.75 s` |
| D | C + 参数失配，控制器模型线化速度为 `1.12` 倍 | `H_m=450`, `3.75 s` |
| E | 最高 EI 数据，EI=`16.9`，平均前飞速度 `15.43 m/s` | `H_m=550`, `4.5833 s` |

论文核心 terminal position errors：

| Case | X err (m) | Y err (m) | Z err (m) | 位置误差范数 (m) |
|---|---:|---:|---:|---:|
| A | `4.384e-06` | `4.922e-07` | `-3.066e-04` | `3.066e-04` |
| B | `5.971e-04` | `4.427e-05` | `-2.723e-03` | `2.788e-03` |
| C | `1.682e-03` | `-1.794e-04` | `-4.020e-03` | `4.361e-03` |
| D | `5.207e-03` | `2.856e-04` | `-7.317e-03` | `8.985e-03` |
| E | `-1.870e-03` | `-6.445e-03` | `8.464e-03` | `1.080e-02` |

论文整体结论是：所有 Case 都成功 touchdown，终端位置一般为毫米到厘米级，姿态与速度误差也很小。

## 4. 当前实现测试结果摘要

当前 A/B 使用快速可运行网格，而不是论文原始网格：

- `dt=0.05 s`
- `H=90`
- `target_vx=2.48 m/s`
- `Q_stage(Z)=100`
- `Q_stage(psi)=1e-3`
- `Q_terminal=1e4 I`
- `R_input=0.05 I`
- `R_delta=6 I`

当前 C/D/E tuned final 设置：

| Case | 当前工况 | 关键替代/调参 |
|---|---|---|
| C | constrained + CETI | `sigma_w=1.0 m/s`, `H=75`, `dt=0.05 s` |
| D | C + model mismatch | `prediction_speed_scale=1.12` |
| E | high-speed surrogate | `target_vx=15.43 m/s`, `sigma_w=0.5 m/s`, `deck_motion_scale=1.0`, `H=75`, `Qterm=5e4`, `Rinput=0`, `Rdelta=2`, `input_full_range_time=0.15 s`, `terminal_clearance=0.05 m` |

当前 terminal position errors：

| Case | X err (m) | Y err (m) | Z err (m) | 位置误差范数 (m) | QP feasible fraction | min deck margin |
|---|---:|---:|---:|---:|---:|---:|
| A | `-9.281e-02` | `-8.160e-02` | `-4.733e-02` | `1.323e-01` | 未记录 | 无约束 |
| B | `-9.280e-02` | `-8.159e-02` | `-4.735e-02` | `1.323e-01` | 未记录 | 满足 |
| C | `1.552e-01` | `-6.311e-02` | `-1.535e-02` | `1.683e-01` | `1.000` | `0.015 m` |
| D | `2.275e-01` | `-1.002e-01` | `-3.308e-02` | `2.508e-01` | `1.000` | `0.033 m` |
| E | `-6.266e-01` | `1.832e-01` | `-6.628e-02` | `6.562e-01` | `1.000` | `0.014 m` |

## 5. 论文 vs 当前误差量级对比

下表用范数对比，单位分别为：position `m`，velocity `m/s`，attitude `deg`。

| Case | Paper pos norm | Current pos norm | 位置误差倍数 | Paper vel norm | Current vel norm | Paper att norm | Current att norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | `3.066e-04` | `1.323e-01` | `431.6x` | `9.097e-03` | `9.148e-02` | `2.800e-05` | `3.484` |
| B | `2.788e-03` | `1.323e-01` | `47.5x` | `6.745e-01` | `9.147e-02` | `3.648e-03` | `3.485` |
| C | `4.361e-03` | `1.683e-01` | `38.6x` | `1.452e-01` | `2.013e-01` | `3.581e-02` | `3.797` |
| D | `8.985e-03` | `2.508e-01` | `27.9x` | `1.216e-01` | `2.479e-01` | `1.722e-01` | `5.071` |
| E | `1.080e-02` | `6.562e-01` | `60.8x` | `3.011e-01` | `9.343e-01` | `2.710e-02` | `8.810` |

解释：

- 当前 B 的 velocity norm 比论文 B 小，但这不代表整体更好，因为当前 B 的位置和姿态误差明显更大。
- C/D 的位置误差是 0.17-0.25 m 级，说明能着舰到附近，但还不是论文的毫米级 touchdown。
- E 的位置误差经过调参从 `1.56 m` 降到 `0.66 m`，但速度和姿态误差变大，说明这是用更 aggressive 控制换来的折中，不能认为 E 已达到论文效果。
- 当前 attitude 误差普遍是数度级，论文是毫度到 0.1 度级，这是重要差距。

## 6. 图像/现象层面对比

论文图像覆盖：

| Case | 论文图像 |
|---|---|
| A | Cartesian, controls, velocities, angular velocities, Euler angles, blade flapping, blade lagging |
| B | Cartesian, controls, velocities, angular velocities, Euler angles, blade flapping, blade lagging |
| C | Cartesian, controls |
| D | Cartesian, controls |
| E | Cartesian, controls, velocities, angular velocities, Euler angles |

当前已经生成：

| Case | 当前图像 |
|---|---|
| A/B | Cartesian, controls, velocities, angular rates, Euler angles, beta modal, zeta modal |
| C/D/E | positions, velocities, attitude, controls, constraints |

当前缺口：

- C/D/E 图还没有单独输出 P/Q/R angular-rate 图。
- C/D/E 图还没有 blade flapping / lagging 图。
- 当前图的 deck constraint/solver feasibility 是额外工程诊断图，论文没有同类图。

定性现象：

- A/B/C/D/E 都能形成下降并接近 touchdown target。
- B/C/D/E 的输入约束没有被 QP 违反，C/D/E tuned final 的 deck margin 为正。
- C/D 相比 C/D paper 的“扰动下仍小误差着舰”只做到趋势一致，误差量级偏大。
- E 的“高速度困难场景”可以跑通，但还不具备论文所示的精准 touchdown。

## 7. 当前复现效果是否良好

如果验收标准是“SHMPC 方法真正接入并能跑通，能展示约束、扰动、模型失配下的控制效果”，当前结果是良好的。

如果验收标准是“达到 SHMPC.pdf 中 Table 1-5 的数值误差水平”，当前结果不合格。

更精确地说：

| 目标 | 是否达到 | 说明 |
|---|---|---|
| shrinking horizon QP 结构 | 是 | 每步使用剩余时域 `H_m-k` |
| 终端 touchdown 目标 | 是 | 全 12 输出进入 terminal cost |
| 阶段代价只强调 Z 和 psi | 是 | 当前 runner 中 `q_stage[6]` 和 `q_stage[12]` 非零 |
| 输入/速率/deck-Z 约束 | 是 | constrained cases 已接入 |
| plant-only disturbance | 是 | CETI 只注入非线性 plant |
| Case D 模型失配 | 是 | `prediction_speed_scale=1.12` |
| Case E 原始 highest-EI 复现 | 否 | 缺 SCONE 数据，只做高速度 surrogate |
| 论文级 terminal error | 否 | 当前位置/姿态误差大 1-3 个数量级以上 |
| env/Gym episode 成功 | 否 | env smoke test QP optimal，但触发 `vertical_speed_limit` |

## 8. 为什么当前数值差距大

主要原因不是单个参数没调好，而是以下替代叠加：

- 论文使用 Puma SA 330 44-state flexible-blade model；当前使用仓库里的 GenHel 模型和不同控制通道。
- 论文使用 SCONE ship data 和 EI-selected touchdown point；当前没有原始 SCONE，只用当前 deck model/surrogate。
- 论文使用 `dt=1/120 s` 和 `H=350/450/550`；当前为了可运行使用 `dt=0.05 s` 和较短等效步数。
- 论文使用 `Q_terminal=1e5 I`, `R_input=0`, `R_delta=I`；当前为了 nonlinear GenHel 稳定性改成了较低/不同权重。
- 论文 Case C/D/E 用 `sigma_w=3 m/s` CETI；当前 GenHel control-channel 映射下直接使用该强度会导致显著失稳，因此 tuned final 降为 `1.0` 或 `0.5 m/s`。
- 当前 Case E 不是原文 highest-EI SCONE 数据，只保留了 `15.43 m/s` 高速特征；本轮为了改善落点还将机动时长从 `4.6 s` 调到 `3.75 s`，并将 slew-rate full-range time 从论文的 `0.25 s` 放宽到 `0.15 s`。

## 9. 下一步若要接近论文效果

优先级建议：

1. 先把 C/D/E 图补齐到论文图集结构，包括 P/Q/R angular rates 和 rotor modal states。
2. 对 A/B 恢复更接近论文的 `Q_terminal=1e5`, `R_input=0`, `R_delta=I`，同时通过更高效 QP 或预计算减少运行时间。
3. 统一 standalone 与 env 的控制通道尺度，解决 env 中 late vertical-speed spike。
4. 为 Case E 做更合理的 deck difficulty source，优先接 SCONE 或当前可用数据中可解释的高能量指标，而不是简单 scale 解析甲板运动。
5. 做 Monte Carlo 前，先把单次 Case E 的 terminal X error 从当前 `0.63 m` 降到小于 `0.2 m`。

## 10. 最终评价

当前复现已经过了“可运行、可诊断、方法链路正确”的阶段；还没有过“论文数值精度复刻”的阶段。

我建议后续报告和论文复现声明使用：

`SHMPC method reproduction and GenHel/NATOGD-compatible adaptation`

不要使用：

`Exact reproduction of SHMPC.pdf numerical results`
