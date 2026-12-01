# RNA velocity

## splice 计数来源

spliced/unspliced 计数的唯一内置来源是 STARsolo Velocyto 矩阵：`fastq_to_object(..., backend='starsolo')` 或已有输出的 `starsolo_workflow.read_starsolo_velocity(run_dir, sample_id=...)`，结果已含 `counts`、`spliced`、`unspliced`、`ambiguous` 层，可直接进入下方模型入口。ScTidy 已删除 velocyto 运行与 velocity loom 读取（velocity 后端快照 `_velocity_backend.py` 已于 U1 移出包）；Cell Ranger 后端只提供表达 counts。若 counts 与 splice 层来自两个 AnnData，用下方 `prepare_velocity_input` 显式对齐。

## 计数层准备（不执行 velocity 推断）

`prepare_velocity_input(data, velocity_data, *, source, spliced_source, unspliced_source, obs_ids=None, feature_ids=None, barcode_map=None, cell_policy='exact', gene_policy='exact', overwrite=False, inplace=False)` 接受 AnnData 或 ScTidyObject，返回与第一个输入相同容器类型的独立对象。来源必须显式指定为 `X` 或 `layer:<key>`；`source` 选择目标对象中写入结果 `X` 的 counts，保持原数值尺度，不归一化。donor 来源经 ID 对齐后写入 `spliced`、`unspliced`；不复制 donor 注释、不推断 assay 等价性。`raw` 可保留为独立 feature 轴，但不能作为本入口矩阵来源。

目标轴原始顺序优先。默认 exact 要求所有请求目标 ID 都在 donor；显式 intersection 才会丢弃未匹配目标 ID。`barcode_map` 仅接受 donor ID→target ID 的普通 dict，未映射 ID 保持原值；不会自动改写 barcode、填补零或按 symbol 合并。计数验证仅覆盖最终选中 cell/feature 的原始矩阵 dtype 和存储值，拒绝非整数、负值、非有限值及无法精确保留的 int64 越界/重复坐标和。实现保持稀疏，不将完整矩阵转稠密。

该入口只准备计数、不训练/拟合、不保存文件、不读 loom、不绘图、不要求 UMAP。输出保留继承的 embeddings、graph、moments 和分析记录，但均须依照 audit 中列出的键重新评估；注册 source 注释不因此自动变得有效。`overwrite=True` 仅允许替换本入口拥有的 splice 层和准备记录。`inplace=True` 一律拒绝。示例见 [API 参考](API_REFERENCE.md) 与 `examples/velocity_input_workflow.ipynb`。

## CPU stochastic 模型入口

```python
run_velocity(data, *, method='scvelo', n_jobs=1, random_seed=42,
             min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30,
             dynamical=False, counts_source='layer:counts', overwrite=False, inplace=False)
```

接受原生 AnnData / ScTidyObject，返回同类型独立副本；`ScTidyObject.RunVelocity` / `run_velocity` 仅转发。所有 `inplace=True`（包括同 shape）均拒绝。没有保存、绘图、UMAP 或自动细胞/基因对齐；先用已验证的准备入口对齐。只有 scVelo stochastic；其他 method 和 dynamical=True 明确 NotImplementedError。不保留旧接口未使用的训练、稠密预算、work_dir、annotation 或 verbose 参数。

### 明确预处理

独立计算 namespace 不读取继承的 PCA、moments、初始 library size 或 log1p 注册信息。调用 scVelo 0.3.4 支持的 `filter_and_normalize(min_shared_counts=..., layers_normalize=['spliced','unspliced'], use_initial_size=False)`，按筛后实际 library size、每层中位数归一化。随后对 **归一化 counts X 的临时副本** 做自然 log1p，再调用 Scanpy `highly_variable_genes(flavor='seurat', n_top_genes=...)`；该成熟实现内部 expm1 恢复线性值计算 dispersion。HVG mask 同步应用于全部主 feature 轴矩阵，保留原顺序；raw 保留独立 feature 轴。**不是声称逐字/数值等价旧 scVelo 0.3.3 HVG**。`n_top_genes=None` 明确不选 HVG，仍 log1p 输出 X。筛后基因不足、n_top_genes 超出可用基因或 n_pcs 不小于 cells/genes 时报错，不静默裁剪。

筛选后输出 X 仅 log1p 一次；显式 seed42 PCA 与 neighbors，然后 scVelo moments → stochastic velocity → velocity_graph。后者实际位于 `uns['velocity_graph']`。Ms/Mu 为 backend dense moments；输入 sparse counts 不主动整体 densify，但不声称大数据内存预算已验证。`spliced` / `unspliced` 是归一化层，`spliced_counts` / `unspliced_counts` 精确保留所选原始 counts。原目标 counts layer（非 X）保持原始所选值；counts_source 不可与任何归一化层或输出重名。数值整数不能把 registry 明确 processed 的来源变成 counts。

原 dtype、pre-consolidation sparse entries、重复和/int64 overflow 验证复用准备入口已验证的私有 counts helper，准备函数本身及测试未修改。允许有限非负整数值和零，拒绝 bool/complex；未知 schema、未知 source kind、malformed registry 不重置。参数严格检验 bool 与 int，非有限浮点不接受。

### 冲突、复制与证据边界

默认拒绝已存在的模型层/backup、velocity_/fit_ feature 列、velocity_/initial_size/n_counts cell 列、默认 X_pca/PCs/pca、neighbors/connectivities/distances、HVG/log1p 与 velocity graph/params 或 velocity 分析记录；准备输入的 spliced/unspliced 不算输出冲突。overwrite=True 只允许这些明确 namespace 替换；不删除任意用户图/分析。继承结果保留，并以 bounded key/status 表标记 requires_reassessment，不自动科学重验证。obs/var/raw.var、nested uns 与 DataFrame metadata 隔离。模型审计可 h5ad 序列化；用户本身不可序列化的任意 object metadata 不自动改写。

NumPy/Python RNG 与 Scanpy n_jobs 在 finally 恢复，threadpoolctl 限制受支持线程池；本版本只支持 `n_jobs=1`（其他值报 ValueError），BLAS/OpenMP 与 numba 在调用期间限为单线程（见 [DESIGN.md](DESIGN.md) Threading 一节）；不承诺限制 GPU。记录实际版本、来源声明、shape、筛除 feature、参数与预处理；有限输出和合成 oracle 通过不证明实验方向、稳态假设、批次合并或真实 fate 合理。

示例见 `examples/velocity_model_workflow.ipynb`，CellRank 独立入口见 [CELLRANK.md](CELLRANK.md)。可选后端只在私有验证 venv 安装和实测，主环境未安装；见 [DEPENDENCIES.md](DEPENDENCIES.md)。生产薄适配器直接调用成熟库；历史 CLI 后端快照及其 SHA-256 常量不再随包分发（2026-11-26 版本统一 U1 移至未打包的 `internal/legacy/`）。

## 批量运行（py_scripts `run_velocity_batch` 移植）

```python
run_velocity_batch(datasets, *, method='scvelo', annotation_column=None, n_jobs=1, random_seed=42,
                   min_shared_counts=20, n_top_genes=2000, n_pcs=30, n_neighbors=30,
                   dynamical=False, counts_source='layer:counts', overwrite=False, output_h5ad=None)
```

`datasets` 是显式的非空 dict：dataset_id（非空字符串）→ 已含 spliced/unspliced 层的 AnnData / ScTidyObject（同一对象不可重复出现）。按 dict 顺序**串行**逐个调用上方 `run_velocity`，返回 `{dataset_id: 结果}`，顺序与容器类型同输入；不跨数据集并行，`n_jobs`（本版本只支持 1）原样转发给每次 `run_velocity`。所有模型参数、默认值、copy-only 及冲突语义均由 `run_velocity` 决定，本入口不另做计算。运行任何模型前先校验全部数据集的类型/registry、splice 层，以及给定 `annotation_column` 时每个数据集该 obs 列无缺失/空白标签（与旧脚本相同的前置检查；该列不参与计算）。

默认不写文件。`output_h5ad` 为显式 opt-in dict：dataset_id → 新的 `.h5ad` 路径（可只覆盖部分数据集；父目录必须存在、路径互不相同）。已有文件一律 FileExistsError，永不替换；`overwrite` 只转发 run_velocity 的字段覆盖开关，与文件无关。写入为临时文件 + 硬链接的原子不覆盖发布。某数据集失败时原异常类型原样抛出，并以 exception note 标出 dataset_id；不返回部分结果，之前已写出的文件保留。

未移植：旧版 Seurat RDS + loom 输入准备、Rscript、barcode_mode/loom_prefix/keep_ambiguous、按文件名推导 dataset ID、`run_mode='auto'` 路径缓存与跳过、UniTVelo/VeloVI 方法循环（ScTidy `run_velocity` 只支持 scVelo stochastic；UniTVelo 后端及 `unitvelo_max_iter` 参数已删除），以及返回结果路径记录。`get_velocity_result_path` / `run_velocity_method` 只服务于该路径缓存布局，ScTidy 无对应语义，未移植。

## 绘图（py_scripts `plot_rna_velocity` / `plot_velocity_result` 移植）

```python
plot_rna_velocity(data, *, color, plot='stream', reduction='umap', smooth=0.8, min_mass=1.0)
plot_velocity_result(data, *, method, annotation_column, smooth=0.8, min_mass=1.0, time_cmap='coolwarm')
```

两者接收内存 AnnData / ScTidyObject（`ScTidyObject.PlotRnaVelocity` / `PlotVelocityResult` 及 snake_case 方法仅转发），直接复用 scVelo 0.3.4 / Scanpy 绘图 API，在**独立副本**上绘制：scVelo 写入的 `velocity_<reduction>`、调色板等只存在于副本，输入不变；不 show、不保存、不改全局设置，调用方管理/关闭 Figure。要求 `layers['velocity']`、与全部细胞对齐的 velocity_graph（uns 或 obsp；仅 obsp 时在副本镜像到 uns 供 scVelo 读取）以及有限的 `obsm['X_<reduction>']`。

- `plot_rna_velocity`：`plot` 为 stream / grid / embedding（scVelo 箭头）或 umap（Scanpy 普通 embedding）；`color` 只能是 obs 列。单个列名返回一个 Matplotlib `Axes`，列表/元组返回 `{color: Axes}`（每个一张图，拒绝空/重复）。每张图按 8×8 英寸绘制；无尺寸参数（旧 `figsize` 及 2026-11-26 前的 `figure_width`/`figure_height` 已删除），显示或保存前用 `ax.figure.set_size_inches(w, h)` 调整。删除 `show`/`close`。
- `plot_velocity_result`：`method` 为 scvelo / velovi（大小写不敏感）；UniTVelo 后端已从 ScTidy 删除，`method='unitvelo'` 抛 ValueError。scvelo 需 obs 中已有 `velocity_pseudotime`、`velocity_confidence`；velovi 需 `latent_time`，并与旧脚本一样在副本上将稀疏 velocity 稠密化为 float32 后重新计算 `velocity_umap`。**指标只显示、不计算**：ScTidy `run_velocity` 不生成 pseudotime/confidence，需调用方显式计算（例如 `scvelo.tl.velocity_confidence` / `velocity_pseudotime`，其根细胞选择属于科学决定）。返回 `{'embedding': Figure（注释+指标 UMAP 面板，10×8 英寸）, 'stream': Axes（注释 stream 图，8×8 英寸）}`；`time_cmap` 仅作用于连续指标面板。无尺寸参数（旧 `umap_figure_width`/`umap_figure_height`/`figure_width`/`figure_height` 已删除），用 `result['embedding'].set_size_inches(w, h)` 与 `result['stream'].figure.set_size_inches(w, h)` 调整。
- 未移植：按 seurat_input/work_dir/output_root 从路径读 h5ad、`umap_seurat_input`/`umap_reduction`/`rscript`/`umap_annotation_column` 外部 Seurat UMAP 投影（依赖 R 桥，ScTidy 为纯 Python），`run_scvelo_plot`/`run_velovi_plot`（仅固定 method 的转发，直接用 `plot_velocity_result(method=...)`）及 `run_unitvelo_plot`（UniTVelo 已删除）。

验证（合成数据）：`tests/test_velocity_plotting_batch.py` 以路径导入 py_scripts 原函数作行为 oracle，比较同一合成结果上的面板标题、散点坐标、stream 线段与图尺寸（ScTidy 图先按默认尺寸绘制，再 `set_size_inches` 到 oracle 尺寸），并检查返回类型、非变异、不写文件和参数错误。图形一致只说明绘图移植一致，不验证速度方向的生物学合理性。事后调整尺寸的依据：在合成数据上，stream / grid / embedding / umap 四种模式及 `plot_velocity_result` 两张图，按默认尺寸绘制后 `set_size_inches` 到 6×4、12×9 与直接以该尺寸创建，保存的 PNG（80 dpi，含 `bbox_inches='tight'`）逐像素相同：stream 密度、箭头缩放（scVelo 用数据坐标）和图例均在绘制时计算，不随创建尺寸固定。
