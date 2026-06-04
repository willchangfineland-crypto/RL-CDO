# SHMPC 接入实施计划

## 0. 范围与说明

- 本文件只对应“阅读论文与仓库并输出实施计划”阶段。
- 本阶段不实现 SHMPC 控制器，不修改现有控制逻辑，不跑大规模实验。
- 用户请求的论文路径是 `paper/SHMPC.pdf`，当前仓库里实际可读取到的文件是 `./SHMPC.pdf`。以下提取基于该文件。

## 1. 论文方法核心与可实现信息提取

### 1.1 论文方法的核心数学组成

论文将 SHMPC 写成离散线性系统上的约束二次规划：

- 状态模型：
  - `x_{k+1} = A_d x_k + B_d u_k`
- 输出模型：
  - `y_k = C_d x_k`
- 关键区别于普通固定时域 MPC：
  - 机动总时域 `H_m` 预先给定。
  - 每一步优化的是“从当前时刻到 touchdown 结束时刻”的完整剩余代价，而不是固定窗口局部代价。
  - 预测时域和控制时域随时间收缩：
    - `H_p = H_c = H_m - k`
  - 终端 touchdown 状态是直接优化目标。

代价函数结构为：

- 阶段输出误差项
- 控制增量项
- 控制偏离项
- 终端输出误差项

论文形式可写为：

- `V(k) = 1/2 * [sum((y_i-r_i)^T Q_part (y_i-r_i)) + sum((u_i-u_{i-1})^T R_Δpart (u_i-u_{i-1})) + sum((u_i-d_i)^T R_part (u_i-d_i)) + (y_{k+H_p}-r_{k+H_p})^T Q_term (y_{k+H_p}-r_{k+H_p})]`

约束为线性不等式，组合了：

- 控制输入饱和
- 控制增量/速率约束
- 输出约束
  - 论文中最关键的是“直升机在 touchdown 之前不能撞到甲板”，即 `Z` 方向相对甲板的时变约束

求解器层面，论文只说明：

- 该问题是 linearly constrained QP
- 用 interior-point methods 求解
- 没有给出具体软件包、容差、warm start 和正则化实现细节

### 1.2 论文中的状态变量、控制输入、预测输出

论文真正用于 touchdown 目标跟踪的输出是 12 个刚体量：

- `U, V, W`
- `X, Y, Z`
- `P, Q, R`
- `phi, theta, psi`

论文控制输入为 4 个旋翼控制量：

- `theta0` 主旋翼总距
- `thetac` 主旋翼横向周期变距
- `thetas` 主旋翼纵向周期变距
- `thetaT` 尾桨总距

论文底层飞行动力学：

- Puma SA 330
- 44 状态
- 柔性桨叶模型

### 1.3 论文中的权重、采样与时域设置

论文给出的关键设计参数如下：

- 输出权重：
  - `Q_part = diag(0, 0, 0, 0, 0, 100, 0, 0, 0, 0, 0, 1/1000)`
  - 含义：
    - 强化 `Z` 相关 steady descent
    - 极小权重限制 `psi`
- 终端权重：
  - `Q_term = 1e5 * I_12`
- 控制偏离权重：
  - `R_part = 0`
- 控制增量权重：
  - `R_Δpart = I_4`
- 采样时间：
  - `dt = 0.00833 s`
  - 来源是 120 Hz 控制刷新频率
- 典型机动时域：
  - Case A/B: `H_m = 350`，约 `2.9166 s`
  - Case C/D: `H_m = 450`，约 `3.75 s`
  - Case E: `H_m = 550`，约 `4.5833 s`

### 1.4 论文中的约束

论文显式给出了以下控制饱和约束：

- `|theta0| < 20.1 deg`
- `|thetac| < 10.3 deg`
- `|thetas| < 10.3 deg`
- `|thetaT| < 28.6 deg`

控制速率约束：

- 假定飞控执行机构能在 `0.25 s` 内走完整个可用范围

输出约束：

- touchdown 前必须位于甲板上方
- 论文用 landing deck 的 `Z` 作为时变输出边界的一部分

### 1.5 论文中的不确定性/随机性处理

论文不是随机 MPC，也不是 chance-constrained MPC。

它对不确定性/扰动的处理方式是：

- 预测模型仍然是确定性的离散线性模型
- 干扰和模型不确定性不进入在线预测
- 干扰只作用在仿真/被控对象上，控制器每步重算进行补偿

具体包括：

- Case C:
  - 加 CETI turbulence
  - 论文明确说 turbulence 不在 SHMPC 设计阶段预测
- Case D:
  - 参数不确定性通过“控制器使用的线化速度不正确”来模拟
  - 论文例子是控制器模型在线化速度上乘以 `1.12`
- Robustness analysis:
  - 控制器线化速度加零均值正态扰动，标准差 `4%`
  - 初始位置在 3 个方向各加零均值正态扰动，标准差 `1 m`
  - 同时包含 airwake turbulence

### 1.6 论文中的仿真初始条件、工况与指标

论文 Case A/B/C/D/E 关键信息：

- 初始状态：
  - 直升机状态和控制量取自对应平均前飞速度下的 steady straight-and-level trim
  - 初始 `Z = -10 m`
  - 初始 `Y = 4 m`
  - 初始 `X = X_target(0) + 3 m`
- Case A:
  - 无约束
  - SCONE 数据平均前飞速度 `2.48 m/s`
  - touchdown 点选该数据集中最高 EI 点
  - EI 为 `1.4`
- Case B:
  - 与 A 相同，但加入约束
- Case C:
  - 与 B 相同，加 CETI
  - `U_inf = 15 m/s`
  - turbulence intensity `3 m/s`
  - `H_m` 从 350 提升到 450 才可行
- Case D:
  - 与 C 相同，再加入参数不确定性
- Case E:
  - 选最高 EI 数据
  - EI 为 `16.9`
  - ship 平均前飞速度 `15.43 m/s`
  - `H_m = 550`

评价指标：

- touchdown 时 12 个刚体输出的 terminal error
- 轨迹/速度/角速度/欧拉角/控制时程图
- robustness analysis 中使用 12 个无量纲输出误差绝对值最大值的分布

论文中没有给出一个完整“普通 MPC vs SHMPC”的同图定量基线控制器对照曲线；主要比较在方法层面而不是统一算例图表层面。

### 1.7 当前必须显式承认的论文缺失项

以下实现关键细节论文未提供，后续只能做最小必要假设：

- 没有给出可直接复用的 `A_d, B_d, C_d` 数值矩阵
- 没有给出离散化代码或完整状态选择矩阵
- 没有给出求解器名称、容差、warm start、最大迭代数
- 没有给出 SCONE 原始数据文件和 touchdown 点提取代码
- 没有给出 12 个 terminal error 的无量纲归一化公式
- 没有给出控制器软件架构实现细节

## 2. 当前仓库关键入口与调用关系梳理

### 2.1 直升机飞行动力学模型入口

最关键文件：

- `J-GenHel_release_20260402/github_minimal_program/GenHel.jl`
  - `GenHel!(dx, x, p, t)`
  - 全阶非线性直升机模型入口
  - 输入为 4 通道控制量 `[delta_lat, delta_lon, delta_col, delta_ped]`
- `J-GenHel_release_20260402/github_minimal_program/GenHel_DI.jl`
  - `GenHel_DI!(...)`
  - 带现有 DI 闭环的动力学版本
- `J-GenHel_release_20260402/github_minimal_program/linearize.jl`
  - `linearize(acfun, x0, u0, xdot_in, t)`
  - 用于在 trim 点处构造线性模型
- `J-GenHel_release_20260402/github_minimal_program/trimmer.jl`
  - `trimmer(...)`
  - trim 求解入口
- `J-GenHel_release_20260402/github_minimal_program/main.jl`
  - 给出了状态定义、控制输入定义和 trim/linearization 的主调用样式

状态/控制定义在 `main.jl` 中非常清楚：

- 状态为 34 维
- 前 12 个状态就是后续 SHMPC 最关心的刚体量：
  - `u v w p q r phi theta psi x y z`

### 2.2 甲板运动模型入口

当前仓库里有两套：

- 解析/论文兼容近似模型：
  - `J-GenHel_release_20260402/github_minimal_program/ship_deck_motion.jl`
  - `ShipDeckMotion.ship_motion_state(t)`
  - `ShipDeckMotion.ship_quiescent(state)`
  - 含 `h_p(t), y_p(t)` landing point 运动几何
- NATOGD 数据驱动模型：
  - `J-GenHel_release_20260402/github_minimal_program/NatoGDShipMotion.jl`
  - `load_ship_motion_series(...)`
  - `ship_motion_state(series, t)`
  - `ship_quiescent(state)`

与 SHMPC 论文最接近的主路径应该优先使用：

- `ship_deck_motion.jl` 作为论文风格 moving-deck 复现主路径
- `NatoGDShipMotion.jl` 作为扩展工况，不作为论文主复现路径

原因：

- 论文使用的是 SCONE ship motion 数据
- 当前仓库没有 SCONE 原始数据
- NATOGD 是额外引入的数据源，不是论文原始数据
- 因此主复现只能选“当前仓库中最接近论文建模意图”的路径，而不是误称为原始论文数据

### 2.3 风扰模型入口

当前仓库也有两套：

- 论文风格主路径：
  - `J-GenHel_release_20260402/github_minimal_program/CETI.jl`
  - `CETIParams`
  - `build_ceti_input(...)`
  - `make_ceti_input_fn(...)`
- NATOGD airwake 扩展路径：
  - `J-GenHel_release_20260402/github_minimal_program/NatoGDAirwake.jl`
  - `default_case07_airwake_file(...)`
  - `load_airwake_series(...)`
  - `make_airwake_ned_fn(...)`

风扰真正注入飞行动力学的位置在：

- `J-GenHel_release_20260402/github_minimal_program/GenHel.jl`

具体接口：

- `CETI_INPUT_FN(t)`：
  - 作为 plant input disturbance，直接叠加在控制输入上
- `EXTERNAL_WIND_NED_FN(t, x)`：
  - 作为外部风场，注入 fuselage/tail/rotor 的统一外流

### 2.4 当前控制器接口

关键文件：

- `J-GenHel_release_20260402/github_minimal_program/outer_loop_controller.jl`
  - `OuterLoopControllerConfig`
  - `OuterLoopController`
  - `HeliStateNED`
  - `DeckStateNED`
  - `deck_state_from_point(...)`
  - `heli_state_from_genhel_state(...)`
  - `update!(ctl, heli, deck, dt; enforce_box=true)`
- `J-GenHel_release_20260402/github_minimal_program/residual_outerloop.jl`
  - `build_hover_baseline_controller(...)`
  - `normalize_control_mode(...)`
  - baseline / RL / residual 三种模式切换

当前已有 baseline 模式：

- `pid_like_outerloop`
- `accel_di_outerloop`
- `lqi_outerloop`
- `indi_outerloop`

输出语义有两类：

- `:inner_delta`
  - 直接输出 `[delta_lat, delta_lon, delta_col, delta_ped]`
- `:outer_cmd`
  - 输出 `[phi_cmd, theta_cmd, vz_cmd, yawrate_cmd]`

### 2.5 仿真主入口

Julia 后端主入口：

- `J-GenHel_release_20260402/github_minimal_program/td3_outerloop_env.jl`
  - `make_env(...)`
  - `reset!(env; randomize=true)`
  - `step!(env, action)`
  - `compute_baseline_command!(env)`
  - `baseline_reference(env)`
  - `ref_state(env)`
  - `fullorder_di!(...)`

Python Gym 封装入口：

- `J-GenHel_release_20260402/github_minimal_program/td3_outerloop_env_py.py`
  - `GenHelTD3Env`
  - `__init__` 调 Julia `make_env`
  - `reset()` 调 Julia `reset!`
  - `step()` 调 Julia `step!`

### 2.6 实验配置、日志和绘图脚本

配置与环境参数：

- `J-GenHel_release_20260402/github_minimal_program/baseline_controller_env.py`
  - baseline 参数到环境变量的映射
- `J-GenHel_release_20260402/github_minimal_program/experiment_presets.py`
  - 训练/评估预设

训练与评估：

- `J-GenHel_release_20260402/github_minimal_program/ppo_train.py`
- `J-GenHel_release_20260402/github_minimal_program/ppo_eval.py`

现有一键评估与画图脚本：

- `J-GenHel_release_20260402/github_minimal_program/scripts/paper_eval_bundle.py`
- `J-GenHel_release_20260402/github_minimal_program/scripts/eval_wod_monte_carlo.py`
- `J-GenHel_release_20260402/github_minimal_program/scripts/generate_paper_figures.py`
- `J-GenHel_release_20260402/github_minimal_program/scripts/make_paper_figures.py`

已有 standalone 验证脚本：

- `J-GenHel_release_20260402/github_minimal_program/reproduce_paper_models_natogd.jl`
- `J-GenHel_release_20260402/github_minimal_program/verify_indi_baseline_natogd.jl`

日志与结果目录：

- `J-GenHel_release_20260402/github_minimal_program/outputs/...`
- `J-GenHel_release_20260402/github_minimal_program/paper_results/...`

## 3. 当前仓库中的关键调用关系

### 3.1 主仿真调用链

- Python `GenHelTD3Env`  
  -> Julia `TD3OuterLoopEnv.make_env`

- `make_env(...)`  
  -> `load_or_trim!`  
  -> `linearize(GenHel!, ...)`  
  -> `ModRed10(...)`  
  -> baseline controller 构造

- `step!(env, action)`  
  -> `compute_baseline_command!(env)`  
  -> `outer_loop_controller.update!(...)`

- `step!(env, action)`  
  -> `controller_command_to_di_input(...)`
  -> `fullorder_di!(...)` 或 reduced-order DI
  -> `GenHel!`

- `GenHel!`
  -> `CETI_INPUT_FN(t)`  
  -> `EXTERNAL_WIND_NED_FN(t, x)`

- `ref_state(env)`  
  -> `ship_motion_state_for_env(t)`  
  -> 默认 `ShipDeckMotion.ship_motion_state(t)`  
  -> 若被重定向，则走 NATOGD callback

### 3.2 与 SHMPC 最相关的接口关系

SHMPC 真正接入时，最合理的最小侵入式位置是：

- 主控制器接口：`outer_loop_controller.jl`
- baseline 构造入口：`residual_outerloop.jl`
- 环境参数接入：`td3_outerloop_env.jl`
- Python 侧配置桥：`baseline_controller_env.py`

原因：

- 现有框架已经把“控制器”统一放在 `update!(ctl, heli, deck, dt)` 语义下
- `step!` 已经负责仿真、奖励、终止、日志和 disturbance hook
- 复用现有 env 比单独新开一套闭环框架更稳

## 4. 论文内容到当前仓库的实现映射

### 4.1 预测模型映射

论文：

- 使用高阶连续时间直升机模型
- trim + linearize + discretize
- 在线使用离散线性预测模型

仓库中的对应实现方案：

- 非线性 plant：
  - `GenHel!`
- trim：
  - `trimmer.jl`
- 线化：
  - `linearize.jl`
- 计划实现：
  - 在 trim 点对 `GenHel!` 线化，得到当前仓库自己的 `A, B`
  - 再离散化成 `A_d, B_d`
  - 构造 paper 风格的输出选择矩阵 `C_d`

最小必要映射：

- 论文 44 状态模型  
  -> 当前仓库 34 状态 GenHel 线性化模型

这是本次复现中最重要但也最不可避免的模型替换。

### 4.2 输出向量映射

论文输出：

- `[U, V, W, X, Y, Z, P, Q, R, phi, theta, psi]`

当前仓库中最接近的直接映射：

- `main.jl` 已定义前 12 个核心状态：
  - `u, v, w, p, q, r, phi, theta, psi, x, y, z`

计划映射为：

- body velocity:
  - `u, v, w` -> `U, V, W`
- inertial position:
  - `x, y, z` -> `X, Y, Z`
- angular rate:
  - `p, q, r` -> `P, Q, R`
- attitude:
  - `phi, theta, psi`

单位需要在实现时统一：

- 论文速度/位置多用 SI
- 当前 `GenHel` 主状态中线速度和位置以英制为主
- 因此 SHMPC 模块内部会统一转到 SI 再做权重和约束

### 4.3 控制输入映射

论文控制：

- `[theta0, thetac, thetas, thetaT]`

当前仓库 plant 输入：

- `[delta_lat, delta_lon, delta_col, delta_ped]`

当前推荐的最小侵入式接入方案：

- SHMPC v1 直接输出当前 plant 已使用的 4 通道控制输入
  - 即 `:inner_delta` 语义
  - 这样可以直接复用 `GenHel!` 的 `B` 矩阵和现有 `step!` 下游流程

原因：

- 这是当前仓库里与论文“直接对 4 控制通道做 MPC”最接近的实现
- 比把 SHMPC 挂在 `[phi_cmd, theta_cmd, vz_cmd, yawrate_cmd]` 的 outer-command 空间更接近论文
- 也比新写一套独立仿真闭环改动更少

必须明确的偏差：

- stick/channel 输入不等于论文中的 blade pitch 控制量
- 因而论文的控制饱和角度不能原样复用为当前仓库的输入约束

### 4.4 甲板目标与 touchdown 约束映射

论文：

- touchdown 目标来自 ship touchdown state
- touchdown 前必须保持高于 deck

仓库中对应方案：

- 主复现路径优先用 `ship_deck_motion.jl`
- `ref_state(env)` 和 `baseline_reference(env)` 已有 moving-deck 目标生成框架
- touchdown 前高于甲板的硬约束可由 SHMPC 中的相对 `Z` 约束实现

计划实现方式：

- 用 deck landing-point 的 `z_deck(t)` 构造时变高度约束
- 用 `x/y/z` 目标和 `u/v/w + p/q/r + attitude` 终端目标构造 touchdown state tracking

### 4.5 风扰/不确定性映射

论文：

- CETI 只加在 plant，不进入预测模型
- 参数不确定性通过“控制器模型与仿真模型不一致”实现

仓库中对应方案：

- `CETI.jl` 直接可用
- `GenHel!` 已支持 `CETI_INPUT_FN`
- 参数不确定性可通过：
  - 控制器线化点速度偏置
  - 控制器用旧的/偏差的 `A_d, B_d`

这部分和论文方法论是高度兼容的。

## 5. 当前仓库中与 SHMPC 接入最相关的文件清单

### 5.1 直接相关，必须读/改

- `J-GenHel_release_20260402/github_minimal_program/outer_loop_controller.jl`
  - 控制器模式、状态封装、统一 `update!` 接口
- `J-GenHel_release_20260402/github_minimal_program/residual_outerloop.jl`
  - baseline controller 构造入口
- `J-GenHel_release_20260402/github_minimal_program/td3_outerloop_env.jl`
  - 仿真主环境、reference 生成、控制器调用、日志输出
- `J-GenHel_release_20260402/github_minimal_program/GenHel.jl`
  - 全阶 plant
- `J-GenHel_release_20260402/github_minimal_program/linearize.jl`
  - 控制器预测模型所需线化入口
- `J-GenHel_release_20260402/github_minimal_program/trimmer.jl`
  - trim 入口
- `J-GenHel_release_20260402/github_minimal_program/ship_deck_motion.jl`
  - 论文主复现路径的甲板运动来源
- `J-GenHel_release_20260402/github_minimal_program/CETI.jl`
  - 论文主复现路径的风扰来源

### 5.2 接入配置与实验层面相关

- `J-GenHel_release_20260402/github_minimal_program/baseline_controller_env.py`
  - Python 侧 baseline 参数桥接
- `J-GenHel_release_20260402/github_minimal_program/td3_outerloop_env_py.py`
  - Python <-> Julia 环境桥
- `J-GenHel_release_20260402/github_minimal_program/experiment_presets.py`
  - 新增 SHMPC preset 的位置
- `J-GenHel_release_20260402/github_minimal_program/ppo_eval.py`
  - 可复用其结果落盘和绘图风格
- `J-GenHel_release_20260402/github_minimal_program/scripts/*.py`
  - 可复用现有 CSV/figure 产物组织方式

### 5.3 可作为脚手架参考的现有 standalone 文件

- `J-GenHel_release_20260402/github_minimal_program/reproduce_paper_models_natogd.jl`
  - 如何写 standalone 仿真脚本
- `J-GenHel_release_20260402/github_minimal_program/verify_indi_baseline_natogd.jl`
  - 如何写 metadata、CSV 和 wiring smoke test

## 6. 计划新增、修改的文件列表

### 6.1 计划新增

- `J-GenHel_release_20260402/github_minimal_program/shmpc_controller.jl`
  - SHMPC 核心模块
  - 包含：
    - 预测矩阵构造
    - shrinking horizon QP 组装
    - 约束组装
    - 求解器调用
    - 论文权重与 case 配置
- `J-GenHel_release_20260402/github_minimal_program/run_shmpc_touchdown.jl`
  - standalone 最小可运行脚本
  - 先用于不依赖 Python/RL 的闭环联调
- `J-GenHel_release_20260402/github_minimal_program/configs/shmpc/paper_like_nominal.json`
  - 论文主复现配置
- `J-GenHel_release_20260402/github_minimal_program/configs/shmpc/paper_like_ceti.json`
  - CETI 工况配置
- `J-GenHel_release_20260402/github_minimal_program/configs/shmpc/paper_like_uncertain.json`
  - 参数失配工况配置
- `J-GenHel_release_20260402/github_minimal_program/scripts/plot_shmpc_results.py`
  - SHMPC 结果绘图
- `J-GenHel_release_20260402/github_minimal_program/scripts/run_shmpc_bundle.py`
  - 一键运行脚本
- `reproduction_report.md`
  - 复现报告
- `assumptions.md`
  - 论文未给出实现细节时的假设记录

### 6.2 计划修改

- `J-GenHel_release_20260402/github_minimal_program/outer_loop_controller.jl`
  - 增加 `shmpc` 控制模式
  - 追加 SHMPC config/state
- `J-GenHel_release_20260402/github_minimal_program/residual_outerloop.jl`
  - 扩展 baseline builder，支持 SHMPC 配置项
- `J-GenHel_release_20260402/github_minimal_program/td3_outerloop_env.jl`
  - 把 SHMPC 接到 baseline 流程
  - 扩展 step info，输出约束满足与求解状态
- `J-GenHel_release_20260402/github_minimal_program/baseline_controller_env.py`
  - 新增 SHMPC 参数桥接
- `J-GenHel_release_20260402/github_minimal_program/experiment_presets.py`
  - 增加 SHMPC 复现实验 preset
- `J-GenHel_release_20260402/github_minimal_program/.julia_env/Project.toml`
  - 增加 QP 求解器依赖
- `J-GenHel_release_20260402/github_minimal_program/.julia_env/Manifest.toml`
  - 同步依赖锁定

## 7. 需要做的最小侵入式适配

### 7.1 控制器接入方式

最小侵入式方案：

- 不新建平行仿真框架
- 继续走 `TD3OuterLoopEnv.step! -> compute_baseline_command! -> update!` 这条主链
- 把 SHMPC 当作新的 baseline mode 接进去

推荐 mode 语义：

- `shmpc_inner_delta`
- 输出直接是 `[delta_lat, delta_lon, delta_col, delta_ped]`

理由：

- 直接复用 `GenHel!` 的控制输入定义
- 直接复用现有 `controller_command_to_di_input(...)` 的 pass-through 逻辑
- 最少改动 `step!` 主循环
- 比走 outer command 空间更接近论文

### 7.2 预测模型适配

最小必要适配：

- 用当前 `GenHel!` 的 trim 点线化模型替代论文 Puma 44-state 模型
- 用当前仓库已有 trim/linearize 结果构造 `A_d, B_d`
- 通过输出选择矩阵 `C` 提取论文所需 12 个刚体输出

### 7.3 目标与约束适配

最小必要适配：

- 使用当前仓库 moving-deck reference 结构
- 目标以 relative touchdown state 为主
- 不强行伪造 SCONE 数据
- deck-avoidance 约束优先在 `Z` 方向实现

### 7.4 干扰与不确定性适配

最小必要适配：

- 论文主复现：
  - `ship_deck_motion.jl + CETI.jl`
- 扩展验证：
  - `NatoGDShipMotion.jl + NatoGDAirwake.jl`
- 所有干扰默认只打到 plant，不进入 prediction

## 8. 哪些论文测试条件可以忠实复现

可以较忠实复现的内容：

- shrinking horizon MPC 的问题结构
- 完整剩余时域代价而不是固定局部窗口
- 12 个刚体输出的 touchdown 终端跟踪目标
- 大终端权重 `Q_term`
- 控制增量惩罚 `R_Δpart`
- touchdown 前高于甲板的硬约束
- CETI 只作用于 plant、不进预测模型
- 参数失配通过“控制器模型与 plant 模型不一致”实现
- Case A/B/C/D/E 的实验逻辑顺序
  - 无约束
  - 加约束
  - 加 CETI
  - 加参数不确定性
  - 更困难工况

## 9. 哪些条件无法直接忠实复现

当前无法直接忠实复现的部分：

- 论文的 Puma SA 330 44 状态模型
  - 当前仓库是 UH-60 风格 GenHel，34 状态
- 论文的原始 SCONE 数据集及其 EI 选点
  - 当前仓库没有 SCONE 原始文件
- 论文的原始 4 个 blade pitch 控制量
  - 当前仓库 plant 输入是 4 个 stick/control channels
- 论文具体 interior-point solver 实现
  - 论文没有披露
- 论文 robustness histogram 的精确无量纲归一化
  - 论文没有给出完整归一化公式

因此，后续报告中必须明确：

- 这是“方法复现 + 当前仓库动力学/环境适配”
- 不是“原始论文数值条件逐项 1:1 复刻”

## 10. 最小必要假设

后续实现时将采用以下最小必要假设：

- 假设 1：
  - 用当前 `GenHel!` 全阶非线性模型作为论文直升机模型的替代 plant
- 假设 2：
  - 用当前 trim 点线化 + 离散化模型作为 SHMPC 预测模型
- 假设 3：
  - 用当前 4 通道 plant 输入 `[delta_lat, delta_lon, delta_col, delta_ped]` 代替论文 4 个 rotor pitch 控制量
- 假设 4：
  - 论文主复现实验优先使用 `ship_deck_motion.jl` 和 `CETI.jl`
- 假设 5：
  - disturbance 和 uncertainty 只作用于 plant，不进入在线预测模型
- 假设 6：
  - 若论文时域 `dt=0.00833 s` 造成当前仓库一体化环境联调困难，则先用当前环境可稳定运行的 `dt` 做最小可运行版本，再回推论文采样率配置
- 假设 7：
  - 论文的输入饱和角度不直接映射为当前 stick 输入角度；当前仓库中会先用本仓库控制通道边界实现“同类约束”
- 假设 8：
  - paper Case E 的“最高 EI 点”只能用当前可用 deck motion 中的最困难等效工况代替，而不声称是原始 SCONE 最高 EI 复刻

## 11. 推荐实现顺序

### 阶段 1：最小可运行 SHMPC 核心

- 增加 QP 求解器依赖
- 新建 `shmpc_controller.jl`
- 先做 standalone 版本
- 只跑无约束 nominal case
- 目标是：
  - QP 能组起来
  - shrinking horizon 真正生效
  - 控制器能闭环驱动当前 plant

### 阶段 2：接入当前 baseline 接口

- 在 `outer_loop_controller.jl` 中增加 SHMPC mode
- 在 `residual_outerloop.jl` 中增加 builder
- 在 `td3_outerloop_env.jl` 中接入 `compute_baseline_command!`
- 目标是：
  - SHMPC 通过现有 env 主链条跑起来
  - 不是孤立脚本

### 阶段 3：加入论文核心约束

- 输入上下界
- 输入增量/速率约束
- deck-avoidance `Z` 约束
- 输出 QP 可行性、active constraints、margin 日志

### 阶段 4：加入论文工况

- Case A 风格 nominal
- Case B 风格 constrained
- Case C 风格 constrained + CETI
- Case D 风格 constrained + CETI + model mismatch
- Case E 风格更难 ship/deck 工况

### 阶段 5：实验脚本、结果保存与绘图

- 一键运行脚本
- CSV / JSON / metadata 输出
- 绘制：
  - 状态
  - 控制输入
  - 约束边界/违背情况
  - touchdown terminal metrics

### 阶段 6：复现报告

- 写 `reproduction_report.md`
- 逐项写明：
  - 论文方法如何映射到当前仓库
  - 哪些条件忠实复现
  - 哪些条件只能等效替代
  - 每次关键调参的原因与结果

## 12. 当前结论

在当前仓库结构下，SHMPC 最合理的接入点不是另起一套闭环，而是：

- 把 SHMPC 做成新的 baseline controller mode
- 直接复用 `GenHel!`、`linearize.jl`、`ship_deck_motion.jl`、`CETI.jl`、`td3_outerloop_env.jl`

最值得坚持的实现原则是：

- 先接通方法
- 再加约束
- 再加扰动和不确定性
- 最后再做性能调优和论文对比

这也是后续开始改代码时的执行顺序。
