# SHMPC改 当前性能对比说明

## 1. 对比对象

这里对比的是两套当前仓库内可运行结果：

1. 原 `SHMPC.pdf` 适配实现
   - A/B: `outputs/shmpc_case_ab`
   - C/D/E: `outputs/shmpc_case_cde_tuned_final`

2. 新增的 `SHMPC改.md` 适配实现
   - `outputs/shmpc_modified_cases_final`

必须先说明：

- `SHMPC改.md` 的真实论文结构包含 “MPC 阶段 + touchdown stage”
- 当前改版实现已经把 MPC 终点改成 safe terminal entry
- 但尚未附加显式 touchdown stage

所以改版结果里的 `Z` 终端误差更负，并不代表控制退化，而是表示“停在甲板上方更高的位置”，这正对应安全终端入口集的含义。

## 2. 当前结果总表

| Case | 原版 feasible fraction | 改版 feasible fraction | 原版 min deck margin (m) | 改版 min deck margin (m) | 原版 terminal X (m) | 改版 terminal X (m) | 原版 terminal Y (m) | 改版 terminal Y (m) | 原版 terminal Z (m) | 改版 terminal Z (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | n/a | 1.0 | n/a | 0.1980 | 0.1941 | 0.1690 | 0.4806 | 0.4484 | -0.0473 | -0.5924 |
| B | n/a | 1.0 | n/a | 0.2012 | 0.1966 | 0.1708 | 0.4621 | 0.4478 | -0.0474 | -0.5954 |
| C | 1.0 | 1.0 | 0.0153 | 0.0681 | 0.2477 | 0.2699 | 0.4837 | 0.4588 | -0.0153 | -0.4659 |
| D | 1.0 | 1.0 | 0.0331 | 0.1018 | 0.2968 | 0.2595 | 0.5684 | 0.5121 | -0.0331 | -0.5020 |
| E | 1.0 | 1.0 | 0.0136 | 0.0915 | -0.6266 | -1.2096 | 0.1832 | 0.6602 | -0.0663 | -0.4815 |

说明：

- A/B 原版 metadata 没有写 `feasible_fraction` 与 `min_deck_margin_m`，所以表里记为 `n/a`
- A/B 改版虽然算了 deck margin，但 A 本身不是约束 case，因此不要把 A 的 margin 视为约束满足指标

## 3. 当前能下什么结论

### 3.1 安全性侧

改版 `SHMPC改` 适配实现目前在 B/C/D/E 上都实现了：

- 全步 QP 可行
- 正的最小 deck margin

尤其是：

- C: `0.068 m`
- D: `0.102 m`
- E: `0.092 m`

这说明当前 move blocking + 安全终端入口 + 垂向 ancillary 修正确实把末端安全裕度拉回来了。

### 3.2 精度侧

改版在 `X/Y` 上并没有系统性优于原版。

具体看：

- B/C/D 的 `Y` 与部分 `X` 仍在可接受范围，但没有明显碾压原版
- E 的 `X` 误差仍然较大，约 `-1.21 m`

所以当前改版最明显的收益是：

- 更 robust 的安全入口保持

而不是：

- 更小的 touchdown 平面位置误差

### 3.3 为什么改版的 Z 误差明显更负

不是因为改版“掉得更差”，而是因为：

- 原版 runner 把 MPC 终点直接当 touchdown
- 改版 runner 把 MPC 终点当 safe terminal entry

所以改版的 `terminal Z` 更负，本质上是在甲板上方留了更大的安全余量。

这与 `SHMPC改.md` 的方法结构一致。

## 4. 现在复现质量算不算“良好”

如果判断标准是：

- `SHMPC改.md` 的核心结构是否已经接入
- 是否能在 A-E 同 case 跑通
- 是否能在扰动/失配/高速 surrogate 下保持正的安全裕度

那么当前答案是：

- 是，已经达到“结构有效、可运行、可比较”的程度

如果判断标准是：

- 是否已经把 `SHMPC改.md` 完整复刻到 touchdown stage
- 是否已经得到与论文 touchdown 精度同量级的最终触地结果

那么当前答案是：

- 还没有

最缺的两块仍然是：

1. 显式 touchdown stage
2. 论文式 polyhedral RPI / observer 设计

## 5. 现在最值得继续做的事

1. 加入显式 touchdown stage
   - 这是把 “安全终端入口误差” 转成 “真正 touchdown 误差” 的关键

2. 单独调 E 的横向通道
   - 当前 E 的主要短板已经不是 Z，而是 `X/Y`

3. 把当前 scalar margin tightening 换成更明确的 tube / set 近似
   - 这样实现会更接近 `SHMPC改.md`

## 6. 当前结果和论文应该怎么对外表述

最稳妥的表述是：

- 已在当前 GenHel + moving deck + CETI/NATOGD surrogate 环境中完成 `SHMPC改.md` 的 move-blocked robust SHMPC 结构接入
- A-E same-case 运行全部通过，B/C/D/E 末端安全裕度为正
- 当前版本主要复现的是 “安全终端入口保持” 能力
- 尚未补上论文式 touchdown stage，因此不能把当前 `terminal Z` 直接当作论文 touchdown 精度对比
