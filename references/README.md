# References Directory

本目录用于集中管理本项目的 LPI 文献与参数来源，避免在代码或讨论中使用提取文本行号（例如 `lpi_5.txt:707`）作为正式引用。

## 目录结构

- `papers/`: 原始论文 PDF（标准命名）
- `extracted_text/`: PDF 文本提取结果（仅用于检索，不作为正式引用）
- `paper_filename_map.csv`: 文件名迁移追溯表（旧名→新名）
- `parameter_traceability.md`: 参数追溯表（正式文献引用）

## 命名规则

`[year]-[venue]-[first_author].pdf`

例如：
- `2020-sensors-xue.pdf`
- `2014-radar_ecm-xiao.pdf`

## 引用规则

1. 参数引用必须写“文献名 + 期刊 + 年份 + DOI + 表/公式编号”。
2. `extracted_text/*.txt` 仅可作为检索辅助，不能作为最终引用来源。
3. 代码注释建议使用来源标签，例如：
   - `[SRC:SENSORS-2020-5944-T2]`
   - `[SRC:SENSORS-2020-0526-T3]`
   - `[SRC:RADAR_ECM-2014-POWER-MGMT-T1]`

## 主要文献（当前文件名）

1. `papers/2020-sensors-xue.pdf` — Xue et al., *Sensors*, 2020, DOI: `10.3390/s20205944`
2. `papers/2020-sensors-ma.pdf` — Ma et al., *Sensors*, 2020, DOI: `10.3390/s20020526`
3. `papers/2022-symmetry-quan.pdf` — Quan et al., *Symmetry*, 2022, DOI: `10.3390/sym14030570`
4. `papers/2023-electronics-ren.pdf` — Ren et al., *Electronics*, 2023, DOI: `10.3390/electronics12244934`
5. `papers/2014-radar_ecm-xiao.pdf` — 肖鹏等, 《雷达与对抗》, 2014, DOI: `10.19341/j.cnki.issn.1009-0401.2014.04.003`
