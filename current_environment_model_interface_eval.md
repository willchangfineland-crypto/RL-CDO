# 当前直升机高海况着舰控制环境说明

生成日期：2026-05-30  
主目录：`C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle`

本文档面向“接入一种新的直升机高海况着舰控制方法”。目标不是重新解释论文，而是把当前代码环境、飞行动力学模型架构、输入输出接口和评测环境讲清楚，便于后续替换控制器或增加对比实验。

## 1. 当前环境总览

当前最完整、最适合继续开发的环境是 `standalone_natogd_shmpc_bundle`。它把以下模块放在一个独立包内：

- GenHel 非线性 UH-60 类直升机动力学；
- 动态逆内环 `GenHel_DI.jl` / `Outerloop_DI.jl`；
- 舰船甲板运动模型 `ship_deck_motion.jl`；
- NatoGD 舰船运动与气流数据读取器 `NatoGDShipMotion.jl`、`NatoGDAirwake.jl`；
- CETI 扰动输入模型 `CETI.jl`；
- SHMPC 基础求解器 `shmpc_core.jl`；
- GenHel-SHMPC 适配层 `shmpc_adapter.jl`；
- 当前推荐的改进版着舰控制主线 `run_shmpc_modified_cases.jl` 与 `shmpc_modified_core.jl`；
- LSTM/forecast tube 与生成式进近控制实验支线。

推荐把新方法先接到 `run_shmpc_modified_cases.jl` 的 A-E case 闭环框架里，而不是从零写仿真器。原因是该 runner 已经统一了初始条件、舰船运动、CETI 扰动、GenHel 积分、CSV 输出、metadata 输出和画图脚本。

## 2. 依赖与运行入口

### 2.1 Julia 环境

本包使用局部 Julia project：

```powershell
julia --project=.\standalone_natogd_shmpc_bundle\.julia_env .\standalone_natogd_shmpc_bundle\setup_julia_env.jl
```

`Manifest.toml` 中记录的 Julia 版本为 `1.12.5`。主要 Julia 依赖包括：

- `JuMP`：构建 QP；
- `Clarabel`：当前 QP 求解器；
- `ControlSystems`：连续模型离散化、线性系统工具；
- `MAT`、`JLD`：读取 `.mat` 气动表和 `.jld` trim/linearization 缓存；
- `Interpolations`、`ApproxFun`：GenHel 及表格插值；
- 标准库 `LinearAlgebra`、`SparseArrays`、`Random`、`Statistics`。

### 2.2 推荐主运行入口

推荐的 A-E 改进版 SHMPC 批处理入口是：

```powershell
python .\standalone_natogd_shmpc_bundle\scripts\run_shmpc_modified_bundle.py --output-dir .\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative
```

该 Python 包装器会逐个 case 拉起独立 Julia 进程。当前不推荐在单个 Julia 进程里直接跑 `--case=all`，因为跨 case 状态残留可能影响 C/D。

只跑单个 case：

```powershell
python .\standalone_natogd_shmpc_bundle\scripts\run_shmpc_modified_bundle.py --case E --skip-plots
```

底层等价 Julia 调用：

```powershell
julia --project=.\standalone_natogd_shmpc_bundle\.julia_env .\standalone_natogd_shmpc_bundle\run_shmpc_modified_cases.jl --case=e --output-dir=.\standalone_natogd_shmpc_bundle\outputs\my_case_e
```

### 2.3 评测与测试入口

基础验证：

```powershell
julia --project=.\standalone_natogd_shmpc_bundle\.julia_env .\standalone_natogd_shmpc_bundle\verify_shmpc_baseline_env.jl
julia --project=.\standalone_natogd_shmpc_bundle\.julia_env .\standalone_natogd_shmpc_bundle\verify_shmpc_forecast_tube.jl
python -m pytest .\standalone_natogd_shmpc_bundle\tests
```

forecast tube 实验套件：

```powershell
python .\standalone_natogd_shmpc_bundle\scripts\run_forecast_tube_paper_suite.py --cases=A --seeds=1 --groups=legacy_equivalence --skip-plots
```

## 3. 飞行动力学模型架构

### 3.1 非线性 plant：GenHel

主 plant 是 `GenHel.jl` 中的非线性直升机模型，参数来自 `H60_constants.jl`。模型主体为 UH-60 类单旋翼带尾桨结构：

- 主旋翼半径 `R = 26.83 ft`；
- 主旋翼角速度 `OMEGA = 27.0 rad/s`；
- 尾桨半径 `RTR = 5.5 ft`；
- 总状态数 `NSTATES = NFSTATES + NRSTATES + NTRSTATES = 12 + 24 + 1 = 37`；
- 控制通道数 `NCTRLS = 4`。

前 12 个机体状态在当前控制和输出映射中按如下方式使用：

| 索引 | 含义 | 内部单位 | 常用输出单位 |
|---:|---|---|---|
| 1-3 | 体轴速度 `U,V,W` | ft/s | m/s |
| 4-6 | 角速度 `P,Q,R` | rad/s | rad/s 或 deg/s |
| 7-9 | 欧拉角 `phi,theta,psi` | rad | rad 或 deg |
| 10-12 | 惯性位置 `X,Y,Z` | ft | m |

13-36 为主旋翼挥舞/摆振等模态状态，37 为尾桨相关状态。CSV 输出中额外记录了 `beta0/betac/betas/betad` 和 `zeta0/zetac/zetas/zetad` 作为旋翼模态诊断量。

非线性积分默认通过 `rk4.jl` 的 RK4 完成。SHMPC A-E runner 中 plant 传播调用形式为：

```julia
x_next, xdot_next = rk4(fdyn, _t -> u_pct, t_now, dt, xdot, x_abs, zeros(4))
```

其中 `fdyn = (dx, x, u, t) -> vec(GenHel!(dx, x, u, t))`，`u_pct` 是最终送入 GenHel 的四通道操纵百分比。

### 3.2 Trim、线性化与预测模型

SHMPC 不直接把非线性 GenHel 放进优化器，而是采用当前 trim 点附近的离散线性预测模型：

1. 通过 `shmpc_load_or_trim` 或 `load_or_trim!` 获取指定前飞速度 trim；
2. 用 `linearize(GenHel!, x_trim, u_trim, trim_xdot, 0.0)` 得到连续线性模型 `A,B`；
3. 用 `ControlSystems.c2d` 做 ZOH 离散化，得到 `Ad,Bd`；
4. 用 `shmpc_output_matrix_si` 映射到 12 维 SI 输出；
5. 在 case runner 中额外加入常数仿射项，构造增强状态 `[x; 1]`，补偿 trim 周围的稳态前飞漂移。

SHMPC 预测输出固定为 12 维：

```text
[U_mps, V_mps, W_mps,
 X_m, Y_m, Z_m,
 P_radps, Q_radps, R_radps,
 phi_rad, theta_rad, psi_rad]
```

注意：内部 GenHel 状态用英制单位，SHMPC 输出与大多数评测量使用 SI 单位。接新方法时最容易出错的地方就是 `ft` 与 `m`、`rad` 与 `deg`、`theta_deg` 与 `u_pct` 的混用。

### 3.3 甲板运动模型

当前 A-E runner 默认使用 `ship_deck_motion.jl` 的解析多正弦舰船运动，而不是直接默认读取 NatoGD CSV。该模型给出：

- 舰体 heave：`h_s_m`；
- 舰体 pitch：`theta_s_rad`；
- 舰体 roll：`phi_s_rad`；
- 甲板着舰点 vertical motion：`h_p_m`；
- 甲板着舰点 lateral motion：`y_p_m`；
- 上述量的一阶、二阶导数。

着舰点垂向和横向运动由几何关系计算：

```text
h_p(t) = 57.11 sin(theta_s(t)) + 13.2 sin(phi_s(t))^2 + h_s(t)
y_p(t) = 6.6 sin(phi_s(t))
```

`ship_quiescent` 定义了相对平稳窗口：

```text
|roll| <= 2.5 deg
|pitch| <= 2.0 deg
|h_p_dot| <= 0.5 m/s
h_p_dot < 0
|h_p| <= 0.8 m
```

NatoGD 数据接口已经存在，但不是当前 `run_shmpc_modified_cases.jl` 的默认路径。`NatoGDShipMotion.jl` 默认读取：

```text
NatoGD/shipmotiondata2022/RegularShipMotion_Hs2_Tp15_Vs15_HG0.csv
```

`NatoGDAirwake.jl` 可读取 Case07 CPship 气流文件，并能返回 NED 风速扰动函数。若新方法特别强调“高海况/实测数据”，建议下一步把 `scaled_ship_motion_state` 或 `ship_motion_state` 的来源切到 `NatoGDShipMotion.ship_motion_state(series,t)`，并固定数据文件、周期化策略和着舰点几何。

### 3.4 扰动与高海况表达

当前环境里有三种“高海况/强扰动”表达方式：

- `Case C`：有约束、CETI 扰动，当前默认 `sigma_w = 1.0 m/s`；
- `Case D`：Case C 加预测模型失配，`prediction_speed_scale = 1.12`；
- `Case E`：高能/高速替代场景，`target_vx_ms = 15.43`，`ceti_sigma_w_ms = 0.5`，`deck_motion_scale = 1.0`，用于替代原论文中缺失的最高 EI SCONE 触地点。

需要特别说明：当前 Case E 是“可运行的高能 surrogate”，不是原始最高海况数据的严格复现。此前文档也明确记录了 SCONE 数据、EI 触地点提取和原始最高 EI 数据在仓库中不可用。

### 3.5 控制架构层次

当前控制栈可分为四层：

1. **非线性 plant 层**：`GenHel!`，输入为四通道操纵百分比；
2. **控制混合层**：`control_mixing.jl`，在操纵百分比与桨距/混合控制量之间做仿射转换；
3. **预测控制层**：`shmpc_core.jl` 或 `shmpc_modified_core.jl`，求解未来控制序列；
4. **任务 runner 层**：`run_shmpc_case_ab.jl`、`run_shmpc_case_cde.jl`、`run_shmpc_modified_cases.jl`，负责设置 case、更新参考、应用扰动、积分 plant、写结果。

当前推荐的 modified SHMPC 包含：

- shrinking horizon；
- move blocking；
- `z0` 名义初始状态决策；
- 输入与甲板约束收紧；
- ancillary correction；
- 一步预测残差观测器；
- 可选 forecast-error box tube；
- A/B/C/D 的短 touchdown stage；
- E 的 high-speed safe-entry fallback。

## 4. 输入接口

### 4.1 Plant 输入：`u_pct`

非线性 GenHel plant 最终接收：

```text
u_pct = [u_lat_pct, u_lon_pct, u_col_pct, u_ped_pct]
```

这四个量是操纵百分比/等效 stick command，直接送入 `GenHel!`。在 CSV 中对应字段：

```text
u_lat_pct, u_lon_pct, u_col_pct, u_ped_pct
```

### 4.2 SHMPC 决策输入：`theta_deg`

SHMPC 当前优化变量不是百分比，而是混合控制坐标：

```text
theta_deg = [theta_c_deg, theta_s_deg, theta_0_deg, theta_T_deg]
```

含义是：

- `theta_c_deg`：横向/周期相关混合通道；
- `theta_s_deg`：纵向/周期相关混合通道；
- `theta_0_deg`：总距相关通道；
- `theta_T_deg`：尾桨/偏航相关通道。

`run_shmpc_case_ab.jl` 中通过 `pct_to_theta_affine_map()` 建立：

```text
theta_deg = pct_to_theta_deg * u_pct + theta_bias_deg
u_pct = theta_to_pct * (theta_deg - theta_bias_deg)
```

控制限幅默认：

```text
input_limits_deg = [10.3, 10.3, 20.1, 28.6]
```

速率约束由全行程时间得到：

```text
du_step = (u_max - u_min) * dt_s / input_full_range_time_s
```

### 4.3 新方法的最低接入输入

如果新方法直接替代 SHMPC，在每个控制步至少需要接受：

```text
t_now                当前时间 [s]
x_abs                GenHel 37 维状态，内部单位
y_now_abs            12 维 SI 输出
target/reference     未来 H 步参考，12 x H
bounds               输入、输入增量、输出约束
theta_prev_deg       上一步四通道混合控制 [deg]
base_cfg/mod_cfg     case 与鲁棒参数
```

返回值推荐保持：

```text
theta_cmd_deg        当前实际执行的四通道混合控制 [deg]
diagnostics          可选：可行性、求解时间、目标函数、约束余量等
```

然后沿用既有：

```julia
u_pct = pct_from_theta(theta_cmd_deg, model.theta_to_pct, model.theta_bias_deg)
x_next, xdot_next = rk4(fdyn, _t -> u_pct, t_now, dt, xdot, x_abs, zeros(4))
```

这样可以保证新方法与现有 SHMPC 在 plant、扰动、初始条件和输出指标上可比。

## 5. 输出接口

### 5.1 12 维控制/评测输出

所有着舰 runner 都围绕如下 12 维输出组织参考和误差：

| 维度 | 字段 | 单位 |
|---:|---|---|
| 1 | `U_mps` | m/s |
| 2 | `V_mps` | m/s |
| 3 | `W_mps` | m/s |
| 4 | `X_m` | m |
| 5 | `Y_m` | m |
| 6 | `Z_m` | m |
| 7 | `P_radps` | rad/s |
| 8 | `Q_radps` | rad/s |
| 9 | `R_radps` | rad/s |
| 10 | `phi_rad` | rad |
| 11 | `theta_rad` | rad |
| 12 | `psi_rad` | rad |

CSV 中实际字段使用 `heli_` 与 `target_` 前缀，例如：

```text
heli_X_m, heli_Y_m, heli_Z_m
target_X_m, target_Y_m, target_Z_m
heli_phi_rad, heli_theta_rad, heli_psi_rad
```

### 5.2 关键 CSV 输出

`write_modified_case_csv` 输出文件：

```text
case_a_timeseries.csv
case_b_timeseries.csv
case_c_timeseries.csv
case_d_timeseries.csv
case_e_timeseries.csv
```

关键列包括：

- 时间：`time_s`；
- 直升机 12 维输出：`heli_*`；
- 目标 12 维输出：`target_*`；
- SHMPC/新方法命令：`theta_c_deg`、`theta_s_deg`、`theta_0_deg`、`theta_T_deg`；
- plant 输入：`u_lat_pct`、`u_lon_pct`、`u_col_pct`、`u_ped_pct`；
- 甲板约束：`deck_plane_upper_z_m`、`deck_margin_m`；
- 求解器状态：`solver_status`、`solver_feasible`、`solver_objective`、`solver_time_s`、`solver_violation`；
- modified 分支诊断：`phase`、`z0_error_norm`、`ancillary_norm_deg`、`disturbance_norm`、`input_tightening_deg_effective`、`deck_margin_buffer_m_effective`；
- forecast tube 诊断：`forecast_position_radius_m`、`forecast_velocity_radius_mps`、`forecast_attitude_radius_rad`、`forecast_rate_radius_radps`、`forecast_input_tightening_deg`、`forecast_deck_margin_m`、`forecast_terminal_margin`、`forecast_terminal_set_empty`、`forecast_commit_allowed`。

### 5.3 Metadata 输出

每个 case 还会输出：

```text
case_a_modified_metadata.txt
...
case_e_modified_metadata.txt
```

metadata 中包括：

- case 参数；
- dt、horizon、touchdown steps；
- block count；
- 输入/甲板约束收紧；
- terminal set/funnel 设置；
- ancillary/observer 设置；
- CETI seed；
- forecast tube 设置；
- `failed_reason`；
- `completed_steps`；
- `feasible_fraction`；
- `min_deck_margin_m`；
- approach 与 final terminal errors。

新方法建议复用这个 metadata 结构，至少保留 `failed_reason`、`feasible_fraction`、`min_deck_margin_m` 和 final terminal errors，方便与现有图表和 summary 脚本对齐。

## 6. 强化学习式环境接口

`td3_outerloop_env.jl` 提供了一个类 Gym 的 Julia backend，导出：

```julia
make_env(...)
reset!(env; randomize=true)
step!(env, action)
get_obs(env)
get_obs_dim(...)
OBS_DIM
ACT_DIM = 4
```

### 6.1 Observation

基础 observation 维度为 `OBS_BASE_DIM = 12`，包括归一化的：

```text
position error:  ex, ey, ez
velocity error:  evx, evy, evz
attitude error:  dphi, dtheta, dpsi
body rates:      p, q, r
```

默认附加项由 `ResidualObservationConfig` 控制。默认包含：

- baseline command `u_base`：4 维；
- previous command `prev_cmd`：4 维；
- residual mixer 系数 `beta`：1 维。

因此默认 residual 模式 observation 通常为 `12 + 4 + 4 + 1 = 21` 维。可选附加项还包括上一残差、偏差估计、安全裕度、shield flag、hold progress 和剩余时间。

### 6.2 Action

`ACT_DIM = 4`。在 residual 控制模式下，动作代表四通道 residual，经过：

```text
delta_u_rl = action .* residual_scale
u_candidate = u_base + beta .* delta_u_rl
```

默认 residual scale：

```text
roll     0.10
pitch    0.10
vz       0.08
yawrate  0.08
```

注意：该环境主要是 hover/station keeping 和 residual outer-loop 训练接口，不是 A-E 着舰 SHMPC runner 的主接口。如果新方法是学习控制器，可以先用这个接口训练，再把策略输出接入 A-E runner 做着舰对比。

### 6.3 Reward、成功与失败

reward 主要由以下项组成：

- 位置误差平方惩罚；
- 速度误差平方惩罚；
- 姿态误差与角速度惩罚；
- residual 能量惩罚；
- 控制平滑惩罚；
- progress bonus；
- near-target bonus；
- hold bonus；
- success bonus；
- crash/bounds penalty；
- 可选 cost penalty。

默认成功阈值：

```text
pos <= 1.0 m
vel <= 0.25 m/s
att <= 5 deg
hold_steps = 250
```

默认失败阈值：

```text
safe_box = [1.5, 1.5, 1.0] m
roll/pitch attitude limit = 12 deg
yaw limit = 20 deg
altitude error limit = 1.20 m
vertical speed limit = 1.20 m/s
```

## 7. A-E 评测环境

### 7.1 Case 定义

当前 A-E 定义来自 `run_shmpc_case_ab.jl`、`run_shmpc_case_cde.jl` 和 modified runner 的覆盖参数。

| Case | 主要含义 | 默认特点 |
|---|---|---|
| A | 无硬甲板约束的基础进近 | `constrained=false`，用于验证基本闭环 |
| B | 带甲板避碰约束的基础进近 | 输入、输入增量和 `Z` 上界约束 |
| C | 有约束 + CETI 扰动 | 当前 `sigma_w=1.0 m/s` |
| D | C + 模型失配 | `prediction_speed_scale=1.12` |
| E | 高能/高速 surrogate | `target_vx_ms=15.43`，safe-entry fallback |

共同初始几何：

```text
initial_x_offset_m = 3.0
initial_y_offset_m = 4.0
initial_z_m        = -10.0
touchdown_plane_offset_m = 0.90
```

默认采样：

```text
dt_s = 0.05
A/B horizon_steps = 90
C/D/E horizon_steps = 75
```

modified runner 中：

- A/B：approach SHMPC + touchdown-stage SHMPC，默认 terminal set enabled；
- C/D：touchdown stage enabled，但 `enable_terminal_set=false` 以保证扰动下可完成；
- E：`touchdown_steps=0`，使用 high-speed safe-entry fallback。

### 7.2 主要指标

最低限度应报告：

- `failed_reason`：是否 completed、integration error、non finite 等；
- `feasible_fraction`：控制求解可行步比例；
- `min_deck_margin_m`：全程最小甲板安全余量；
- `approach_min_deck_margin_m`；
- `touchdown_min_deck_margin_m`；
- final terminal errors：
  - `X_m,Y_m,Z_m`；
  - `U_mps,V_mps,W_mps`；
  - `P/Q/R_degps`；
  - `phi/theta/psi_deg`；
- 平均/最大 `solver_time_s`；
- `solver_violation`；
- forecast tube 场景下的 terminal empty / commit denied 次数。

### 7.3 当前推荐基线

现有状态文档记录的推荐输出目录是：

```text
C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle\outputs\shmpc_modified_cases_qualitative
```

最近记录的 qualitative baseline 摘要：

| Case | strategy | feasible_fraction | min_deck_margin_m | final_X_m | final_Y_m | final_Z_m |
|---|---|---:|---:|---:|---:|---:|
| A | touchdown-stage | 1.0 | 0.006 | -0.083 | 0.020 | -0.159 |
| B | touchdown-stage | 1.0 | 0.157 | 0.089 | 0.020 | -0.388 |
| C | touchdown-stage | 1.0 | 0.004 | 0.170 | 0.080 | -0.444 |
| D | touchdown-stage | 1.0 | 0.030 | 0.135 | 0.052 | -0.452 |
| E | safe-entry fallback | 1.0 | 0.382 | -1.054 | 0.790 | -0.840 |

新方法应至少与该 baseline 在同一输出目录结构下做 A-E 对比。

## 8. 新方法接入建议

### 8.1 最稳妥的接入点

建议新增一个文件，例如：

```text
new_method_controller.jl
```

暴露统一函数：

```julia
function new_method_command!(
    controller_state,
    x_abs,
    theta_prev_deg,
    ref,
    bounds,
    base_cfg,
    mod_cfg,
    model,
    t_now,
    dt,
    phase;
)
    # return theta_cmd_deg, diagnostics
end
```

然后复制 `run_shmpc_modified_cases.jl` 为新 runner，例如：

```text
run_new_method_cases.jl
```

在主循环里替换这一段逻辑：

```julia
result = shmpc_modified_solve!(...)
theta_nom_deg = result.feasible ? result.u_sequence[:, 1] : theta_prev_deg
correction = ...
theta_cmd_deg = modified_clamp_actual_control(theta_nom_deg .+ correction, theta_prev_deg, base_cfg)
```

改为：

```julia
theta_cmd_deg, method_diag = new_method_command!(...)
theta_cmd_deg = modified_clamp_actual_control(theta_cmd_deg, theta_prev_deg, base_cfg)
```

保留后续：

```julia
u_pct = pct_from_theta(theta_cmd_deg, model.theta_to_pct, model.theta_bias_deg)
rk4(...)
write_modified_case_csv(...)
write_modified_metadata(...)
```

这样新方法只替换控制律，评测环境不变。

### 8.2 新方法需要遵守的单位约定

- 从 GenHel 状态读 `x_abs` 时，速度和位置是 ft / ft/s；
- 从 `shmpc_output_from_state_si(x_abs)` 读 `y_now_abs` 时，速度和位置是 m / m/s；
- `theta_cmd_deg` 必须是 degree；
- 送入 plant 前必须转换为 `u_pct`；
- 欧拉角、角速度除 CSV 的 deg 诊断字段外，内部和优化输出均按 rad / rad/s。

### 8.3 对高海况实验的建议阶梯

建议按以下顺序推进：

1. 先跑 A/B，确认新方法能在无扰和有甲板约束下闭环完成；
2. 再跑 C，打开 CETI，检查 `min_deck_margin_m` 和输入饱和；
3. 再跑 D，检查模型失配鲁棒性；
4. 最后跑 E，作为高能/高速 surrogate；
5. 如果目标是真实高海况数据，新增一个 `case_f` 或 `case_highsea_natogd`，显式读取 NatoGD `Hs4` 或指定 CSV，而不是继续扩大 `deck_motion_scale`。

### 8.4 对比输出建议

新增方法输出目录建议命名：

```text
outputs\new_method_cases_YYYYMMDD
```

每个 case 至少写：

```text
case_a_timeseries.csv
case_a_new_method_metadata.txt
...
summary.csv
summary.md
```

建议 metadata 中额外记录：

- 方法名称与版本；
- controller 参数；
- 是否使用未来甲板预报；
- 是否使用当前真实扰动；
- 是否使用学习模型；
- 每步平均计算时间；
- 是否出现 fallback；
- fallback 次数；
- 输入饱和比例；
- 甲板约束触碰比例。

## 9. 已知假设与限制

当前环境可用于工程对比，但以下点不能写成严格复现实验：

- 原始 SCONE 舰船运动数据和 EI 触地点提取代码不在仓库中；
- 原论文 `A_d,B_d,C_d` 数值矩阵不在仓库中；
- 当前使用 GenHel 非线性模型和当前 trim/linearization 链，而不是原论文的 Puma SA 330 或 midiARTIS 简化模型；
- 当前 QP 使用 JuMP + Clarabel，而不是原论文可能使用的 qpOASES/其他求解器；
- C/D/E 的 CETI 扰动施加在 nonlinear plant 上，不进入 SHMPC 预测模型；
- modified SHMPC 的鲁棒收紧主要是 scalar/box outer approximation，不是完整 polyhedral RPI；
- Case E 是可运行 surrogate，不是原最高 EI 场景的严格数据复现；
- `td3_outerloop_env.jl` 的 Gym 风格接口更适合 hover/residual outer-loop 训练，A-E 着舰评测仍应以 case runner 为准。

## 10. 快速检查清单

接入新方法后，第一次有效结果建议满足：

- A-E 均能生成 CSV 和 metadata；
- `failed_reason = completed`；
- `feasible_fraction` 或等价控制可用率接近 1；
- `min_deck_margin_m > 0`；
- `theta_*_deg` 不长期贴边；
- `u_*_pct` 不出现非有限值；
- `solver_time_s` 或新方法计算耗时稳定记录；
- C/D/E 的随机 seed、CETI 强度和数据来源写入 metadata；
- 与 `shmpc_modified_cases_qualitative` 基线在同一脚本中生成对比表。

