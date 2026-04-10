# LPI Radar 参数追溯表

本表用于说明 `src/lpiradar/power_mgmt/env_config.py` 相关参数的来源状态与推荐依据。

## 1) 关键公式与判据

| 模块 | 项目中使用 | 参考来源 | 依据类型 | 备注 |
|---|---|---|---|---|
| 雷达探测方程 | `Pr ~ Pt*Gt*Gr*lambda^2*sigma / ((4pi)^3*R^4*L)` | Xue et al., Sensors 2020, Eq. (9)(10), DOI: `10.3390/s20205944` | 直接同类 | 文件: `papers/2020-sensors-xue.pdf` |
| 截获方程 | `Pi ~ Pt*Gt'*Gi*lambda^2 / ((4pi)^2*R^2*L)` | Xue et al., Sensors 2020, Eq. (11)(12), DOI: `10.3390/s20205944` | 直接同类 | 文件: `papers/2020-sensors-xue.pdf` |
| Schleher 因子 | `alpha = R_int / R_rad` | Xue et al., Sensors 2020, Eq. (13)(14), DOI: `10.3390/s20205944` | 直接同类 | 文件: `papers/2020-sensors-xue.pdf` |
| 功率管理思想 | 发射功率随距离/RCS调节，维持检测门限 | 肖鹏 等, 雷达与对抗 2014, 式(10), DOI: `10.19341/j.cnki.issn.1009-0401.2014.04.003` | 直接同类 | 文件: `papers/2014-radar_ecm-xiao.pdf` |

## 2) 参数追溯（当前代码变量）

| 代码参数 | 当前值 | 参考文献值 | 正式来源 | 状态 |
|---|---:|---:|---|---|
| `RadarConfig.G_T_DB` | 30 dB | 27 dB（网络场景） | Xue et al., Sensors 2020, Table 2 (`papers/2020-sensors-xue.pdf`) | 近似采用 |
| `RadarConfig.G_R_DB` | 30 dB | 27 dB（网络场景） | Xue et al., Sensors 2020, Table 2 (`papers/2020-sensors-xue.pdf`) | 近似采用 |
| `RadarConfig.G_T_SIDELOBE_DB` | -30 dB | -30 dB | Xue et al., Sensors 2020, Table 2 (`papers/2020-sensors-xue.pdf`) | 一致 |
| `RadarConfig.P_CW_MAX_W` | 1000 W | 1000 W | Xue et al., Sensors 2020, Table 2 (`papers/2020-sensors-xue.pdf`) | 一致 |
| `RadarConfig.SNR_MIN_R_DB` | 10 dB | 10 dB（`gamma_th`） | Xue et al., Sensors 2020, Sec.4 (`papers/2020-sensors-xue.pdf`) | 一致 |
| `RadarConfig.T_DWELL_MAX_S` | 0.1 s | 0.1 s（上限） | Xue et al., Sensors 2020, Sec.4 (`papers/2020-sensors-xue.pdf`) | 一致 |
| `RadarConfig.FC` | 10 GHz | 9.3 GHz（导引头示例） | 肖鹏 等, 雷达与对抗 2014, 表1 (`papers/2014-radar_ecm-xiao.pdf`) | 场景差异 |
| `RadarConfig.B_TX_HZ` | 100 MHz | 15 MHz / 有效12.2 MHz（导引头示例） | 肖鹏 等, 雷达与对抗 2014, 表1 (`papers/2014-radar_ecm-xiao.pdf`) | 场景差异（工程假设） |
| `ESMConfig.SNR_MIN_I_DB` | 20 dB | 文献多为基础门限建模 | 工程假设（LPI复杂体制确认门限） | 假设 |
| `TargetConfig.DISTANCE_MAX` | 150 km | 论文场景多样 | 工程假设 | 为提升训练可达性而约束 |

## 3) 波形参数追溯（用于波形动作建模）

| 波形组 | 项目中实现 | 正式来源 |
|---|---|---|
| LFM/BPSK/Costas/P1-P4/T1-T4 参数范围 | `src/lpiradar/signal/*` + `src/lpiradar/dataset/generate.py` | Ren et al., Electronics 2023, Table 3, DOI `10.3390/electronics12244934` (`papers/2023-electronics-ren.pdf`) |
| 11类信号参数范围与 STAFI 组合 | 预处理设计参考 | Ma et al., Sensors 2020, Table 3, DOI `10.3390/s20020526` (`papers/2020-sensors-ma.pdf`) |
| 12类识别任务参数（含4FSK） | 分类任务参考 | Quan et al., Symmetry 2022, Table 2, DOI `10.3390/sym14030570` (`papers/2022-symmetry-quan.pdf`) |

## 4) 参数使用规范

1. 任何新参数都必须写入“值 + 来源 + 表/公式编号 + DOI + 文件名”。
2. 若参数来自工程假设而非文献，必须标记为 `Assumption` 并说明原因。
3. 不允许将 `extracted_text/*.txt` 行号作为最终引用。
