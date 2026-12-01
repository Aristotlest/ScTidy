# CellRank：独立 transition 与显式 terminal fate

两个入口接受 AnnData / ScTidyObject，返回同类型新对象；inplace=True 一律拒绝。ScTidyObject 的 RunCellRankTransition / RunCellRankFate 及 snake_case 方法仅转发。计算入口无文件/path 缓存、保存、图形、UMAP、自动终末推断或自动重建邻居图；绘图另见下文 `plot_cellrank_result`。

```python
run_cellrank_transition(data, *, expression_source='layer:Ms', velocity_source='layer:velocity',
                       neighbors_key='neighbors', backward=False, n_jobs=1, random_seed=42,
                       transition_key='cellrank_transition', overwrite=False, inplace=False)
run_cellrank_fate(data, *, terminal_states, transition_key='cellrank_transition',
                 n_jobs=1, overwrite=False, inplace=False)
```

## Transition

要求两个现存同轴 layer（expression 非负，velocity 可有负值）、有限真实数值和 neighbors metadata（params、connectivities_key、distances_key 必须有效）。图须同 cell 轴、有限非负、非零行；退化 velocity correlation 行或 backend 非随机矩阵明确报错，不填零。调用真实 `VelocityKernel(attr='layers', xkey=..., vkey=..., conn_key=..., backward=...)` 与 `compute_transition_matrix(model='deterministic', similarity='correlation', ...)`。原生默认使用 vkey 对应 velocity_genes mask（若存在）；其余行为遵循实测 CellRank 2.0.7。random_seed 验证且限定全局 RNG scope，但 deterministic 不是 Monte Carlo，不宣称该 seed 是随机模型参数。backward 使用原生默认 transpose。

输出 `obsp[transition_key]`，验证行和1/有限/非负/邻居 support；不写隐藏 T_fwd/T_bwd。transition_key 不得覆盖任一输入图，即使 overwrite=True。默认已有输出或 cellrank_transition 分析记录即冲突；overwrite 只替换所选输出及本分析记录。审计记录方向、来源、真实 softmax_scale/版本、shape 和 source velocity provenance 是否存在；provenance 存在不是科学正确证明。

## Fate

terminal_states 是必填普通 dict，name→非空 barcode list。名称非空无斜杠、barcode 已知且为字符串，集合内部唯一、集合间不重叠；不接受整数位置。允许单一终末标签（数学上有效时），不自动推断或按细胞数默认 n_states。调用 `PrecomputedKernel(adata, obsp_key=transition_key)` → `GPCCA.set_terminal_states(states=...)` → `compute_fate_probabilities(solver='direct', use_petsc=False, n_jobs=..., show_progress_bar=False)`，无需 GPCCA.fit。两个入口的 `n_jobs` 本版本只支持 1，其他值报 ValueError。

先检查 transition 行随机性，并以反向可达性拒绝不能到达任一终末的瞬态 closed class；不伪造吸收概率。结果 `obsm['cellrank_fate_probabilities']` 是原始 obs index、按输入终末名称顺序排列的 pandas DataFrame。原生 GPCCA term_states/lineages 副作用只在临时副本，不覆盖用户同名数据。默认 output/analysis 冲突报错，overwrite=True 明确替换。终末 sets 以两列 DataFrame 写入 audit，保留 h5ad 名称。用户提供终末定义是科学选择，不是默认自动推断。

示例：`examples/cellrank_workflow.ipynb`。私有环境真实四状态解析 oracle 为 [0.425,0.575]、[0.8,0.2]，终末单位行；80×40 真实公共 velocity 输出经手算 correlation/softmax 与独立 backend 比较。仅合成 CPU 验证，不认证生物 fate、自动终末推断、大数据内存规模或动力学训练。CellRank BSD-3-Clause；依赖 pygpcca 1.0.4 为 LGPLv3+，不是全部依赖统一许可证或对专有使用的法律结论。依赖见 [DEPENDENCIES.md](DEPENDENCIES.md)。


## 绘图（py_scripts `plot_cellrank_result` 移植）

```python
plot_cellrank_result(data)
```

读取 `run_cellrank_fate` 的输出（`obsm['cellrank_fate_probabilities']` 与 `uns['sctidy']['analyses']['cellrank_fate']['terminal_states']`，h5ad 往返后同样可用）及有限的 `obsm['X_umap']`（形状 n_obs×2）。返回 `{'terminal_states': Figure, 'fate_probabilities': Figure}`：每个终末状态一个面板（按 fate 列顺序），最多三列，viridis 散点 + colorbar，与旧脚本布局一致。terminal-state 面板是用户提供 barcode 集合的 0/1 成员指示（替代旧脚本读取的原生 `term_states_fwd_memberships`），不是 GPCCA macrostate 软成员度，也不做终末推断。面板标题使用状态名，旧脚本只用序号。不 show、不保存、不修改输入；`ScTidyObject.PlotCellRankResult` / `plot_cellrank_result` 仅转发。

两张图均按 10×8 英寸、Matplotlib constrained layout 绘制，无尺寸参数（2026-11-26 前的 `figure_width`/`figure_height`/`fate_figure_width`/`fate_figure_height` 已删除）。显示或保存前用 `figures['terminal_states'].set_size_inches(w, h)` 等调整；constrained layout 在每次绘制/保存时重算，事后改尺寸不会裁切标题或使 colorbar 与相邻面板重叠。旧脚本使用 `tight_layout`，因此 10×8 默认图的面板间距与旧脚本略有不同（面板略宽略高、外边距更小），散点坐标与颜色值不变。

未移植：从 seurat_input/work_dir 路径读取结果、旧 `annotation_column`（旧函数只检查存在、从不使用）、`run_cellrank_method`（自动 n_states/终末推断与路径缓存，与上方显式终末合同冲突），以及 `export_cell_results`（只是按 `cr_`/`fate_` 列名写 TSV 的文件写出器；ScTidy fate 结果已是 `obsm` 中的原生 DataFrame）。合成验证见 `tests/test_cellrank_plotting.py`：同一 memberships/fate 输入上与路径导入的 py_scripts 函数比较面板数、散点坐标与颜色值、图尺寸。
