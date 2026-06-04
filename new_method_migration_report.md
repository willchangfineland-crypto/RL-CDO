# RL-CDO 安全跟踪控制迁移说明

本文档记录将论文 *Safe tracking control for unmanned aerial helicopter under input saturation based on reinforcement learning and disturbance observer* 迁移到当前 GenHel 高海况舰面着舰仿真环境的实现方式、接口、评测流程与本次实验结果。

## 1. 当前环境

主目录：

```text
C:\Users\FDAA\NatoGD-GenHel\standalone_natogd_shmpc_bundle
```

本工程使用同一个非线性 GenHel 直升机植物、同一组 A-E 场景、同一套舰面运动/CETI/模型失配设置进行对比。新增方法不修改 `GenHel.jl`、`rk4.jl`、`ship_deck_motion.jl`、`CETI.jl` 等植物和扰动源文件。

核心复用文件：

- `run_shmpc_modified_cases.jl`：A-E 场景配置、参考轨迹、约束、CETI、模型失配、终端/着舰阶段设置。
- `run_shmpc_case_ab.jl` / `run_shmpc_case_cde.jl`：Case A/B 与 C/D/E 的默认配置、trim/linearization、输入边界、初始状态。
- `shmpc_adapter.jl`：GenHel 37 维状态到 12 维 SI 输出的接口。
- `shmpc_modified_core.jl`：名义优化器和收缩域/移动分块求解器。

## 2. 飞行动力学模型架构

非线性植物为 37 状态 GenHel 模型，前 12 个状态为：

```text
[U,V,W,P,Q,R,phi,theta,psi,X,Y,Z]
```

内部单位以 ft、ft/s、rad、rad/s 为主；评测输出通过 `shmpc_output_from_state_si(x)` 转为 12 维 SI 输出：

```text
[U,V,W,X,Y,Z,P,Q,R,phi,theta,psi]
```

新增控制方法按论文结构将可测输出划分为：

- 位置环状态：`[U,V,W,X,Y,Z]`
- 姿态环状态：`[P,Q,R,phi,theta,psi]`
- 控制量：旋翼/操纵面角命令 `theta_deg = [theta_c, theta_s, theta_0, theta_T]`
- 植物输入：`u_pct = pct_from_theta(theta_deg, model.theta_to_pct, model.theta_bias_deg)`

由于论文原始 UAH 气动矩阵和 NN 基函数中心无法从 OCR 文档完整恢复，本实现采用工程等价映射：保留当前 SHMPC 的首个可行命令作为虚拟名义控制，RL-CDO 安全跟踪方法作为安全参考、扰动补偿、饱和补偿和动态面跟踪修正层。

## 3. 新控制器接口

新增文件：

```text
new_method_controller.jl
run_new_method_cases.jl
scripts/run_new_method_bundle.py
scripts/run_new_method_ablation.py
scripts/summarize_new_method_results.py
```

控制器主接口：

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
    nominal_theta_deg=nothing,
    nominal_y0=nothing,
)
    return theta_cmd_deg, diagnostics
end
```

输入：

- `x_abs`：当前 37 维 GenHel 绝对状态。
- `theta_prev_deg`：上一时刻四通道角命令。
- `ref`：当前 horizon 的 12 维输出参考。
- `bounds`：当前 horizon 的输入/输出/增量约束。
- `base_cfg` / `mod_cfg`：A-E 场景和鲁棒评测配置。
- `model`：trim、线性模型、角度到百分比输入映射。
- `phase`：`:approach` 或 `:touchdown`。
- `nominal_theta_deg`：名义虚拟控制。
- `nominal_y0`：名义预测输出，用于动态面内环误差。

输出：

- `theta_cmd_deg`：最终执行的四通道角命令，已做平滑饱和和硬限幅。
- `diagnostics`：安全参考、actor/critic、CDO、饱和、计算耗时等诊断量。

## 4. 论文方法迁移

### 4.1 ISPA 安全信号生成

ISPA 将原始阶段参考 `raw_ref` 投影到当前约束：

- 使用 `bounds.y_max[6,1]` 和甲板安全裕度限制 `Z_safe`。
- 限制速度、姿态角、角速度。
- 对安全参考做一阶平滑，避免参考突变。
- 加入垂向屏障项：当当前 `deck_clearance = y_max_Z - Z` 小于阈值时，提前增强集体距修正，避免 C/D 高海况临界穿越。

### 4.2 平滑输入饱和

论文中的平滑饱和近似被映射为 softplus 平滑夹紧：

```text
smooth_clip(x, lo, hi, eps)
```

该函数在约束内部近似恒等，仅在边界附近平滑过渡。之后仍执行最终硬限幅，保证输入角和输入变化率满足当前仿真器限制。

### 4.3 Actor-Critic / RBFNN 在线补偿

实现为低维、泄漏有界在线网络：

- 特征：12 维跟踪误差归一化后加常数项，共 13 维。
- Actor：`4 x 13` 权重，输出四通道补偿角，幅值限幅。
- Critic：13 维权重，估计阶段误差代价。
- 更新律带泄漏项和权重硬限幅，避免在线评测中漂移。

### 4.4 改进 CDO

CDO 包含：

- 预测输出 `predicted_y`
- lead observer
- following observer
- 可选预测误差反馈

`full` 版本使用 lead/follow 双观察器和预测误差反馈；`basic_do` 使用单层基础扰动观测；`no_predictor_in_cdo` 移除预测误差反馈；`no_cdo` 关闭扰动估计及其鲁棒收紧贡献。

### 4.5 动态面/反步式控制融合

控制律形式为：

```text
theta_raw = theta_nominal
          + tracking_correction(nominal_y0 tracking error)
          + disturbance_correction(CDO estimate)
          + actor_correction(RBF actor)
          + ISPA deck guard
```

`theta_raw` 再经过平滑饱和和最终硬限幅，得到 `theta_cmd_deg`。

## 5. 评测与输出

正式输出目录：

```text
outputs/new_method_ablation/<variant>/
```

每个变体包含：

```text
case_a_timeseries.csv
case_a_metadata.txt
...
case_e_timeseries.csv
case_e_metadata.txt
```

汇总文件：

```text
outputs/new_method_ablation/ablation_summary.csv
outputs/new_method_ablation/ablation_summary.md
```

运行 full：

```powershell
python scripts/run_new_method_bundle.py --case all --variant full --output-dir outputs/new_method_ablation/full
```

运行全部消融：

```powershell
python scripts/run_new_method_ablation.py --output-root outputs/new_method_ablation
```

单独汇总：

```powershell
python scripts/summarize_new_method_results.py --input-root outputs/new_method_ablation
```

## 6. 本次 full 结果

| Case | failed_reason | feasible_fraction | min_deck_margin_m | final_position_error_norm_m | input_saturation_ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| A | completed | 1.000 | 0.1945 | 0.3552 | 0.1633 |
| B | completed | 1.000 | 0.2566 | 0.5023 | 0.1327 |
| C | completed | 1.000 | 0.0455 | 0.7164 | 0.1205 |
| D | completed | 1.000 | 0.0575 | 0.7125 | 0.1205 |
| E | completed | 1.000 | 0.3453 | 1.5678 | 0.0400 |

结论：`full` 在 A-E 全部完成，无 NaN/Inf/积分错误，最小甲板裕度均为正。C/D 的裕度较小但满足安全不穿越；E 保持当前文档定义的 high-energy surrogate safe-entry fallback 场景。

## 7. 消融摘要

| Variant | completed cases | min margin over A-E |
| --- | ---: | ---: |
| full | 5 | 0.0455 |
| no_ispa | 5 | 0.0399 |
| no_cdo | 5 | -0.0460 |
| basic_do | 5 | 0.0372 |
| no_predictor_in_cdo | 5 | 0.0187 |
| no_actor_critic | 5 | 0.0399 |
| no_saturation_smoothing | 5 | 0.0455 |
| no_velocity_constraints | 5 | -0.3645 |

主要观察：

- `no_cdo` 在 C/D 变为负裕度，说明扰动观测及其鲁棒收紧对高海况/CETI 场景关键。
- `no_predictor_in_cdo` 仍完成，但 C/D 最小裕度下降，说明预测误差反馈提升临界甲板裕度。
- `no_velocity_constraints` 在 B 出现明显负裕度，说明 ISPA 内的速度约束对受限甲板进入几何有作用。
- `no_actor_critic` 与 `full` 接近，说明当前 deterministic A-E 评测中 actor-critic 主要提供小幅自适应补偿，而安全性主要由 ISPA+CDO+名义跟踪闭环承担。

## 8. 关键假设

1. 论文原始非线性 UAH 气动矩阵、NN 基函数中心、完整观测器参数无法从 OCR 文档完全恢复；本实现保持方法结构并映射到当前 GenHel 输出接口。
2. 论文中直接面向 UAH 模型的控制输入饱和，被映射为当前 `theta_deg` 四通道命令和命令变化率饱和。
3. 当前实现保留 SHMPC 名义控制作为虚拟控制层，以避免重写仿真器和保持 A-E 评测可比性；RL-CDO 方法承担安全参考、扰动观测、自适应补偿和饱和补偿。
4. 所有失败、负裕度和可行率都原样写入 metadata/summary，没有屏蔽消融失败。

