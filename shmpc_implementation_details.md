# 当前 SHMPC 实现方式审阅说明

## 1. 审阅结论

当前实现是“论文 SHMPC 数学结构的工程复现 + 当前 GenHel 仓库适配”，不是论文原始代码或原始数值模型的完全复刻。

完全复刻程度可以这样判断：

| 模块 | 是否贴近论文 | 说明 |
|---|---|---|
| shrinking horizon 思想 | 高 | 使用剩余时域 `H = H_m - k` |
| 线性离散预测模型 | 中高 | 形式一致，但矩阵来自当前 GenHel 而非论文 Puma 44-state 模型 |
| 输出向量 | 高 | 使用 `[U,V,W,X,Y,Z,P,Q,R,phi,theta,psi]` |
| 控制向量 | 中 | 使用 `[theta_c,theta_s,theta_0,theta_T]` 混合控制坐标，再映射到 GenHel percent controls |
| 阶段代价 | 高 | 只对 `Z` 和 `psi` 给非零 stage 权重 |
| 终端代价 | 中高 | 全 12 输出进入 terminal cost，但 tuned runs 权重不完全等于论文 |
| 输入/速率/输出约束 | 高 | 三类约束都实现 |
| deck-Z 约束 | 中高 | 实现 touchdown plane + clearance，但 deck 数据不是 SCONE |
| CETI 扰动 | 中 | plant-only 思路一致，但强度为适配 GenHel 被调小 |
| Case D 模型失配 | 高 | 使用 `prediction_speed_scale=1.12` |
| solver | 中 | 使用 JuMP + Clarabel，符合“内点法 QP”精神，但不是论文披露的具体实现 |
| 论文原始数据/模型 | 低 | SCONE 和 Puma 44-state model 不在仓库中 |

## 2. 文件结构

核心实现文件：

| 文件 | 作用 |
|---|---|
| `shmpc_core.jl` | SHMPC QP 核心，负责预测矩阵、代价、约束、求解 |
| `shmpc_adapter.jl` | 当前仓库适配层，负责 GenHel trim/linearization/discretization、输出映射、deck reference、env runtime |
| `run_shmpc_case_ab.jl` | A/B standalone nonlinear runner |
| `run_shmpc_case_cde.jl` | C/D/E standalone nonlinear runner |
| `outer_loop_controller.jl` | 增加 `shmpc_outerloop` baseline mode |
| `td3_outerloop_env.jl` | 把 SHMPC 接入 env 主链，输出 solver/status 诊断 info |
| `residual_outerloop.jl` | baseline builder 传递 `shmpc_config` 和约束边界 |
| `scripts/run_shmpc_case_ab_bundle.py` | A/B 一键运行和绘图 |
| `scripts/run_shmpc_case_cde_bundle.py` | C/D/E tuned final 一键运行和绘图 |
| `scripts/plot_shmpc_case_ab.py` | A/B 绘图 |
| `scripts/plot_shmpc_case_cde.py` | C/D/E 绘图 |

注意：`shmpc_controller.jl` 当前存在一个额外可复用模块，但当前 tuned standalone 和 env 路径主要使用 `shmpc_core.jl + shmpc_adapter.jl`。人工审阅时应优先审阅这两个文件和两个 runner。

## 3. QP 核心实现

核心入口：

`shmpc_solve!(cache, x0, u_prev, ref, bounds)` in `shmpc_core.jl`

输入：

| 输入 | 含义 |
|---|---|
| `cache.problem.Ad` | 离散状态矩阵 |
| `cache.problem.Bd` | 离散输入矩阵 |
| `cache.problem.Cd` | 输出选择矩阵 |
| `x0` | 当前状态 |
| `u_prev` | 上一时刻实际控制 |
| `ref.y_ref` | 预测时域内输出参考序列 |
| `ref.u_ref` | 控制参考序列 |
| `bounds` | 输入、输入增量、输出上下界 |

输出：

| 输出 | 含义 |
|---|---|
| `u_sequence[:,1]` | 当前实际应用的控制 |
| `y_sequence` | 预测输出 |
| `du_sequence` | 控制增量 |
| `termination_status` | solver 状态 |
| `feasible` | 是否有可用解 |
| `max_constraint_violation` | 最大约束违背 |

## 4. 预测模型

论文形式：

`x_{k+1}=A_d x_k+B_d u_k`

`y_k=C_d x_k`

当前实现：

`shmpc_prediction_matrices(Ad, Bd, Cd, H)` 构造：

`Y = Fx * x0 + Fu * U`

其中：

- `Y` 是堆叠后的未来输出。
- `U` 是堆叠后的未来控制。
- `H` 是当前剩余 horizon。
- `Fx` 和 `Fu` 每个 horizon 缓存在 `SHMPCCache` 中。

这个部分与论文 lifted prediction matrix 的结构一致。

## 5. Shrinking Horizon 实现

standalone runner 中：

`H = N - k + 1`

env adapter 中：

`shmpc_remaining_horizon(rt) = max(min_horizon_steps, maneuver_horizon_steps - current_step)`

这和论文的核心思想一致：越接近 touchdown，预测/控制时域越短。

差异：

- 论文最终 horizon 缩到 0。
- env adapter 保留了 `min_horizon_steps`，这是工程安全设置。
- standalone runner 更接近论文，直接按剩余步数缩短。

## 6. 代价函数

当前 `shmpc_core.jl` 中目标函数为：

`0.5 * Σ q_i (Y_i - Yref_i)^2`

`+ 0.5 * Σ r_i (U_i - Uref_i)^2`

`+ 0.5 * Σ s_i (ΔU_i)^2`

`+ 0.5 * regularization * Σ U_i^2`

`+ optional soft-constraint slack penalties`

对应论文：

| 论文项 | 当前实现 |
|---|---|
| stage output error | `q_diag` |
| terminal output error | 最后一个 stage 的 `q_diag` 额外加 `q_terminal_diag` |
| control deviation | `r_diag` |
| control increment | `s_diag` 和 `DU` |
| QP regularization | 当前额外加入，论文未明确 |
| soft deck slack | 工程选项，hard constraint 时不用 |

论文权重原始形式：

`Q_part = diag(0,0,0,0,0,100,0,0,0,0,0,1e-3)`

`Q_term = 1e5 I_12`

`R_part = 0`

`R_Delta_part = I_4`

当前代码支持该权重：

`shmpc_paper_weights()` 设置上述论文权重。

但当前 tuned runs 不完全使用论文权重：

- A/B 为可运行和 nonlinear 稳定性使用 `Q_terminal=1e4`, `R_input=0.05`, `R_delta=6`。
- C/D 与 A/B 类似。
- E 使用 `Q_terminal=5e4`, `R_delta=3`。

这是重要差异。

## 7. 参考轨迹实现

论文关键点：

- 不进行全 12 输出 dense tracking。
- 主要通过 terminal cost 对齐 touchdown state。
- stage cost 只有 `Z` 和很小的 `psi` 有权重。

当前实现：

- `stage_reference_abs_matrix(...)` 会生成每个预测步的 `y_ref`。
- `q_stage` 只有 `Z` 和 `psi` 非零，所以即使 `y_ref` 包含 12 维，真正沿程起作用的主要仍是 `Z` 和 `psi`。
- terminal 参考由 `touchdown_reference_abs_si(...)` 给出。

这点和论文方法一致。

## 8. 约束实现

当前实现的约束类型：

| 约束 | 实现位置 | 说明 |
|---|---|---|
| input bounds | `shmpc_solve!` 中对 `U[i]` 约束 | 对应论文输入饱和 |
| slew-rate bounds | `DU = D*U + bias` 后约束 `DU[i]` | 对应论文输入速率限制 |
| output bounds | 对 `Y[i]` 上下界约束 | 对应论文输出约束 |
| deck-Z bound | `bounds.y_max[6,k]` | touchdown 前不撞甲板 |
| optional slack | `soften_y_min/max` | 工程 fallback，论文硬约束版本不依赖 |

standalone C/D/E tuned final 使用 hard deck constraint：

`soft_deck_constraint=false`

Case E 额外使用：

`terminal_clearance_m=0.05`

这是为了吸收当前 nonlinear plant 与线性预测器之间的高度误差，不是论文原始设定。

## 9. 控制输入映射

论文控制输入：

`[theta_0, theta_c, theta_s, theta_T]`

当前 SHMPC 决策变量实际顺序：

`[theta_c, theta_s, theta_0, theta_T]`

原因：

- 当前 `control_mixing.jl` 和 GenHel 输入顺序与论文书写顺序不同。
- Runner 中统一按当前代码顺序记录为 `theta_c_deg`, `theta_s_deg`, `theta_0_deg`, `theta_T_deg`。

映射流程：

1. GenHel trim 得到 percent controls `u_trim_pct`。
2. `control_mixing(...)` 建立 percent control 到 theta 坐标的 affine map。
3. 线性部分取逆得到 `theta_to_pct`。
4. 预测模型使用 `Bd_theta = Bd_pct * theta_to_pct`。
5. 实际施加到 plant 前使用 `pct_from_theta(theta_cmd_deg, theta_to_pct, theta_bias_deg)` 转回 percent controls。

这是当前实现中最重要的适配层之一，不是论文原始 blade-pitch 控制定义的完全复刻。

## 10. 直升机模型适配

论文：

- Puma SA 330
- 44 states
- flexible blade model
- 原文未给出 `A_d,B_d,C_d`

当前：

- 使用仓库 `GenHel!`
- trim: `trimmer.jl`
- linearization: `linearize.jl`
- discretization: `ControlSystems.c2d` 或当前 helper path
- 输出选择：`shmpc_output_matrix_si`

输出映射：

| 论文输出 | 当前 GenHel state |
|---|---|
| `U,V,W` | `x[1:3]` 转 m/s |
| `P,Q,R` | `x[4:6]` rad/s |
| `phi,theta,psi` | `x[7:9]` rad |
| `X,Y,Z` | `x[10:12]` 转 m |

这属于合理适配，但不是原论文模型复刻。

## 11. 甲板/目标实现

论文：

- 使用 SCONE/LAMP ship motion data。
- 选 EI 最高点作为 touchdown instant。
- 对 deck plane 做 skid-to-CG 几何偏置。
- 控制器假设 touchdown 时刻 ship state 可完美获得。

当前：

- 使用 `ship_deck_motion.jl` 中解析/兼容甲板运动。
- 用 `touchdown_plane_offset_m=0.90` 近似 CG-to-touchdown-plane offset。
- `deck_upper_bound_z` 用未来 deck plane Z 构造时变上界。
- Case E 没有 SCONE highest-EI，只做 `target_vx=15.43 m/s` high-speed surrogate。

因此甲板目标逻辑贴近论文，但数据源不一致。

## 12. CETI 与扰动实现

论文：

- CETI 只作用在 plant。
- 不进入 SHMPC prediction model。
- Case C/D/E 使用 `U_inf=15 m/s`, turbulence intensity `3 m/s`。

当前：

- `run_shmpc_case_cde.jl` 中 `build_ceti_pct_fn(...)` 生成 CETI 扰动。
- CETI 的 theta disturbance 通过 `theta_to_pct` 的线性部分转成 percent-control disturbance。
- 注入方式：`global CETI_INPUT_FN = cfg.enable_ceti ? build_ceti_pct_fn(...) : ...`
- 预测模型不包含 CETI。

关键差异：

- 当前 tuned final 中 C/D 用 `sigma_w=1.0 m/s`。
- E 用 `sigma_w=0.5 m/s`。
- 当前 tuned E 还使用 `H=75`, `R_input=0`, `R_delta=2`, `input_full_range_time_s=0.15`，这是为了改善当前 GenHel high-speed surrogate 的 terminal X/Y 误差，已经偏离论文 Case E 的原始时域和 slew-rate 假设。
- 直接使用论文 `3.0 m/s` 会使当前 GenHel mixed-control 通道过激，导致 deck violation 或积分失败。

## 13. Case D 模型失配实现

论文：

- 控制器使用的线化速度是实际平均速度的 `1.12` 倍。
- plant 仍按原条件运行。

当前：

- `prediction_speed_scale=1.12`
- `target_vx_ms` 不变。
- trim/linearization 时使用 `target_vx_ms * prediction_speed_scale`。

这部分与论文逻辑基本一致。

## 14. 求解器实现

当前 standalone QP：

- Modeling: `JuMP`
- Solver: `Clarabel`
- Problem type: convex quadratic objective + linear constraints

论文：

- 只说 linearly constrained QP。
- 只说可用 interior point methods。
- 未说明具体软件、容差、warm start。

因此当前 solver 选择合理，但不是可验证的原实现复刻。

## 15. Env 接入方式

当前 env 接入点：

- `outer_loop_controller.jl` 中新增 `BASELINE_MODE_SHMPC`
- `baseline_output_semantics(BASELINE_MODE_SHMPC)` 返回 absolute plant input 语义
- `initialize_shmpc_runtime!` 创建 SHMPC runtime
- `update_shmpc_outerloop!` 调 `shmpc_solve_command!`
- `td3_outerloop_env.jl` 在 `make_env(...)` 中接受 `baseline_shmpc_*` 参数
- `step!` 的 info 中输出 `baseline_shmpc_status`, `baseline_shmpc_feasible`, `baseline_shmpc_objective`, `baseline_shmpc_constraint_violation`

当前 env smoke test：

- SHMPC QP status: `OPTIMAL`
- SHMPC feasible: `true`
- episode result: `vertical_speed_limit`

说明：

- 接入链路是真的通的。
- env 侧控制效果还未调好。
- standalone paper reproduction 与 env/Gym fail gate 还没有统一。

## 16. 与论文逐项复刻检查表

| 论文要求/特征 | 当前实现 | 状态 |
|---|---|---|
| 固定总机动时域 `H_m` | `horizon_steps` / `maneuver_horizon_steps` | 已实现 |
| 每步预测/控制时域收缩 | `H=N-k+1` 或 adapter remaining horizon | 已实现 |
| 线性离散预测模型 | GenHel trim/linearize/discretize | 形式实现，模型替代 |
| 输出 `[U,V,W,X,Y,Z,P,Q,R,phi,theta,psi]` | `shmpc_output_matrix_si` | 已实现 |
| 控制 `[theta0,thetac,thetas,thetaT]` | 当前顺序 `[theta_c,theta_s,theta_0,theta_T]` | 部分实现，顺序/物理语义适配 |
| `Q_part` 只重视 Z 和 psi | `q_stage[6]`, `q_stage[12]` | 已实现 |
| `Q_term=1e5 I` | 支持，但 tuned runs 改小或改动 | 支持但未全程使用 |
| `R_part=0` | 支持，但 tuned runs 用 `0.05` | 支持但未全程使用 |
| `R_delta=I` | 支持，但 tuned runs 改为 `3/6` | 支持但未全程使用 |
| 输入饱和 | hard constraints | 已实现 |
| 输入 slew rate | `input_full_range_time_s` | 已实现 |
| deck-Z 输出约束 | `y_max[6,k]` | 已实现 |
| SCONE data | 不可用 | 未复刻 |
| EI touchdown selection | 不可用 | 未复刻 |
| CETI plant-only | `CETI_INPUT_FN` only | 已实现 |
| Case D 1.12 mismatch | `prediction_speed_scale=1.12` | 已实现 |
| Case E highest EI | high-speed surrogate，当前 tuned 版本使用更短 `H=75` 和更快 slew assumption | 未忠实复刻 |
| paper-grid `120 Hz` | 支持尝试但太慢 | 未用于 tuned final |

## 17. 人工审阅建议

建议人工重点检查以下地方：

1. `shmpc_core.jl` 中 `q_diag[((H-1)*ny+1):(H*ny)] .+= q_terminal_diag` 是否正是你期望的 terminal cost 叠加方式。
2. `shmpc_core.jl` 中 `DU` 的第一步是否正确使用 `u_prev`：`delta_bias[1:nu] .= -u_prev_vec`。
3. `run_shmpc_case_ab.jl` 和 `run_shmpc_case_cde.jl` 中 theta/percent-control affine map 是否符合当前 GenHel 控制定义。
4. `stage_reference_abs_matrix(...)` 是否应该继续生成全 12 维 terminal reference，还是只给 Z/psi stage reference；由于 stage weights 只开 Z/psi，目前数学上等价，但语义上可再清理。
5. `deck_upper_bound_abs_z_m(...)` 的符号是否符合当前 NED/Z 方向约定。
6. Case E 的 surrogate 是否足够代表论文 highest-EI；目前我认为不够。
7. tuned weights 是否应分成 `paper_faithful` 和 `genhel_stabilized` 两套配置，避免混淆。

## 18. 最终判断

当前实现已经比较完整地复刻了 SHMPC 的“算法骨架”：

- shrinking horizon
- lifted linear prediction
- terminal touchdown objective
- stage Z/psi shaping
- input/rate/output constraints
- plant-only disturbance
- model mismatch test

但没有完全复刻论文的“数值实验条件”：

- 直升机模型不同
- 舰船数据不同
- highest-EI 数据缺失
- 采样和 horizon 改过
- 权重改过
- CETI 强度改过
- Case E 是 surrogate

所以人工审阅时应把它判定为：

`SHMPC.pdf method-faithful implementation with GenHel-specific stabilization and surrogate experiments`

而不是：

`exact SHMPC.pdf reproduction`
