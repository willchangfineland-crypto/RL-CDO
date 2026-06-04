# SHMPC改 现实现方式说明

## 1. 当前实现对应哪些论文结构

当前仓库中已经新增一套独立于原 `SHMPC.pdf` 实现的 `SHMPC改.md` 适配版本，核心文件为：

- `standalone_natogd_shmpc_bundle/shmpc_modified_core.jl`
- `standalone_natogd_shmpc_bundle/run_shmpc_modified_cases.jl`

这套实现已经接入了以下结构要素：

1. Shrinking-horizon QP
   - 每一步求解剩余时域 `N_k = N_0 - k`
   - 仍然复用当前仓库的 `GenHel` 线化离散模型作为预测模型

2. Move blocking
   - 决策变量不再是整条 `U = [u_0,...,u_{N-1}]`
   - 而是 reduced blocked input `Vbar`
   - 通过 blocking assignment 把一个 block 内的多个时刻绑定到同一个输入
   - 当前默认：
     - A/B/C/D: `17` blocks
     - E: `35` blocks

3. 名义初始状态 `z0` 决策
   - QP 中显式优化 `z0`
   - 用 `z0_radius` 限制 `z0` 相对当前实测状态 `x0` 的允许偏移
   - 用 `z0_penalty_diag` 对 `(z0 - x0)` 加二次惩罚

4. 约束收紧
   - 输入上下界做了固定 margin 收紧
   - 甲板上方约束在 `Z` 方向额外减去 `deck_tube_margin_m`
   - 终端集通过一个 soft terminal box 近似

5. “安全终端入口集”语义
   - MPC 终点不再直接对齐 touchdown 平面
   - 改为对齐甲板上方的 safe terminal entry
   - 这和 `SHMPC改.md` 中 “MPC 阶段结束后还有 touchdown stage” 的结构更接近

6. Ancillary / disturbance compensation hook
   - 控制律不是直接使用名义第一步 `v_0`
   - 当前实际控制为：
     - `u = v_0 + correction`
   - 其中 `correction` 由：
     - nominal-vs-measured 输出误差反馈
     - one-step prediction residual 的低通扰动估计
   - 当前是工程化的输出误差补偿版本，不是论文中基于 `W,L,K_d` 的完整解析 observer

## 2. 当前求解问题的具体形式

当前实现的优化变量为：

- `Z0 in R^nx`
- `Vbar in R^(nu * Nbar)`

派生变量为：

- `U = M * Vbar`
- `Y = F_x * Z0 + F_u * U`
- `DU = Delta * U + bias(u_prev)`

目标函数包含：

- stage output tracking
- terminal output tracking
- input deviation penalty
- input slew penalty
- `(Z0 - x0)` penalty
- soft constraint slack penalty

和原 `SHMPC.pdf` 版本相比，当前 `SHMPC改` 适配版的 stage 权重不再只盯 `Z/psi`，而是对速度、位置、姿态都给了非零权重，以便把名义轨迹更稳定地拉向安全入口集。

## 3. 当前默认参数

默认参数写在 `run_shmpc_modified_cases.jl` 中：

- `block_count`
  - A/B/C/D: 17
  - E: 35
- `input_tightening_deg = 0.10`
- `deck_tube_margin_m = 0.04`
- `terminal_entry_clearance_m = 0.35`
- `ancillary_gain_scale = 2.0`
- `disturbance_gain_scale = 0.50`
- `observer_alpha = 0.20`

当前 ancillary 矩阵里，垂向 collective 通道已经单独加强：

- `K[3,3] = -0.80 * scale`
- `K[3,6] = -1.20 * scale`

这是为了解决 C/D/E 中实际 plant 在末端持续比名义安全入口低约 `0.1 m` 的问题。

## 4. 现在已经复现到什么程度

已经具备的部分：

- shrinking horizon
- move blocking
- nominal `z0` decision
- tightened constraints
- safe terminal entry 终端集语义
- disturbance-feedback hook
- A/B/C/D/E 同 case 跑通

还没有完全按论文复刻的部分：

1. 没有显式多面体 RPI 集计算
   - 目前是 tunable scalar margins，不是由 `Z_epsilon` / `Z` 几何计算得到

2. 没有按论文状态空间显式构造 `W, L, A_W`
   - 当前扰动估计是基于一步预测残差的低通形式
   - 不是论文式 (18)-(21) 的严格离散 observer

3. 没有单独显式实现 touchdown stage 动力学传播
   - 当前 runner 已把 MPC 终点改成 safe terminal entry
   - 但还没有在其后附加论文式 `N_TD` 触地阶段仿真

4. 预测模型仍然不是论文的 midiARTIS 简化平动模型
   - 仍然是当前仓库 `GenHel` 的 trim + linearize + discretize 结果

## 5. 这意味着什么

当前版本已经是：

- 结构上明显向 `SHMPC改.md` 靠拢
- 并且在当前仓库 A-E case 下可重复运行

但它还不是：

- 对 `SHMPC改.md` 的 1:1 严格数学复刻

最准确的说法是：

- “已完成 move-blocked robust-SHMPC 风格接入与 A-E case 验证”
- “尚未补齐 polyhedral RPI 与 touchdown stage 两个最论文化的模块”
