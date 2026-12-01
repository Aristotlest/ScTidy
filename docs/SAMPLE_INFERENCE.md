# 从注释到样本级推断

QC、doublet 处理和细胞注释后，保留全 gene 的非负整数 counts（不是归一化、log、scaled 或整合表达，也不是仅 HVG）。样本/独立主体是推断单位，细胞不是生物学重复。

1. 用已有细胞对象、注释和覆盖所有细胞的样本表调用 `summarize_composition`，先看每样本的 celltype 支持、`n_cells`、分母和比例。组成摘要是描述性结果，不提供差异丰度显著性。选择部分 groups 不会重定义分母；`all` 包含未标注细胞，`labeled` 只含已标注细胞；`missing='drop'` 只排除 NA 标签的类别计数。测量样本未见某类是零，空样本比例为 NA，不能混同。
2. 用同一 counts 对象调用 `aggregate_pseudobulk`，明确 `source='layer:counts'`（或确认为 counts 的 X/raw），按 sample×celltype 求和。查看 `pb.uns['sctidy']['pseudobulk']['support']` 的真实支持与 `included`；未观测或不足 `min_cells` 的组合不生成伪 bulk 零行。真实 celltype 支持不足不能据此断定生物学缺失。
3. 从实际纳入的目标 group 提取样本表，用 `check_sample_design` 核对重复单位、条件、协变量和配对。完整原样本表不能代替目标组的实际支持；满秩和接口硬下限不等于设计科学有效。
4. 选择匹配研究设计的 DE 后端，显式指定 group、counts source、reference 与 contrast。`min_samples` 是每个基因 count-filter 所需的样本数，不是条件重复数，也不保证科学功效。

## 两个独立入口

- [独立样本 DE](../examples/pseudobulk_de_workflow.ipynb)：每条件 4 个独立 donor，总计 8 个，batch 平衡并显式纳入；`run_pseudobulk_de` 不把 donor 自动加为固定效应。
- [完整配对 DE](../examples/paired_pseudobulk_de_workflow.ipynb)：6 个 patient，每位各有 control/treated 样本；`run_pseudobulk_de(..., design_mode='subject_fixed_effect')` 使用主体固定效应 + condition，不自动删缺对、合并技术重复或补齐。
- [原有 sample-level 示例](../examples/sample_level_workflow.ipynb)：保留 NA 标签、未观测组合、planned/空样本和真实零 library 的案例。描述性支持表不意味着这些输入都能做 DE；不要直接把该分支送入 DE。

两本 DE 示例均复用原始合成数据、样本表和既有后端；T/B 是演示分组，不是真实细胞类型验证。顺序为 counts → composition → pseudobulk → 目标组设计 → 独立或配对 DE；不自动保存、没有总 workflow 包装。原 seed 与人为效应不用于追求显著性，也不保证后端所有随机行为。

## 结果读法

结果保留完整 source feature 轴和原顺序。`passed_filter=False` 的六个统计列是真 NaN；Cook/独立过滤或不可估计检验的 NA 原样保留，不补零、不按显著性删行。`log2_fold_change` 为 contrast/reference，即示例的 treated/control；正值表示 treated 较高。BH/FDR 范围仅当前 group 和 contrast 的后端可检验/独立过滤集合，不跨组统一校正。`attrs` 是便利元数据，不是永久审计；真实使用应另行记录来源、设计与版本。

## 后续路线（不在此实现）

已核缺口的后续方向为 ORA / preranked GSEA → signature scoring 候选。轨迹、SCENIC 和细胞通信需分别确定适用后端、输入和验证边界；本模块不指定或实现这些算法，不暗示已有通用接口。
