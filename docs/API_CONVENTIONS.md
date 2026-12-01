# Python API conventions / R 文档映射

## 范围与兼容原则

初始批次只盘点 API、建立文档规范；最近五个 R 入口的后续核对仅补生产 docstring、文档与合成回归测试，不迁移算法、不改变既有默认值、不批量重命名。
完整事实清单见 [PYTHON_R_API_INVENTORY.md](PYTHON_R_API_INVENTORY.md)，机器清单见
[api_manifest.json](api_manifest.json)，均由 `scripts/source_inventory.py` 从根目录源码 AST 生成。
清单描述源码现状，不是所有模块已遵循新规范或完成科学等价验证的声明。
逐参数决策见 [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md)：由根目录源码 AST 列出全部模块与顶层非下划线函数，不含类方法、嵌套函数或导入符号；逐项保留完整当前参数名。

## 命名与参数

| 项目 | 约定 | 既有 API 的处理 |
| --- | --- | --- |
| Python 公共函数 | 使用 `snake_case` | 包尚未发布，已移除全部 PascalCase/旧名兼容别名；每个功能只有一个公开名称。 |
| R-facing 名称 | 仅作为文档中的 R 文件/入口 → Python 模块映射 | 不为追求 R 名称一致而新增包装器、导出或修改 Python 签名。R 名称只出现在映射文档中，不作为 Python 别名导出。 |
| 对象首参数 | 按现有模块保留 `data` / `object` / `adata` | 也保留 reference/query、target/source 等有实际语义的多对象参数；不做机械替换。 |
| 表达来源参数 | 同一“表达来源选择”概念统一使用 `source` | `X`、`layer:<key>`、`raw` 等合法值必须服从各模块实际契约；不能把 layer、assay 或另一个源对象都机械改叫 source。既有差异留待单独兼容性审查。 |
| 随机参数 | 公开参数统一为 `random_seed`（API batch 2） | 旧 `seed`、`random_state`、整数 `rng` 已改名；各函数默认值不变，包装 scanpy/sklearn 时内部映射为 `random_state`；RNG 与随机流不变。 |
| 线程参数 | 同一并行度概念使用 `n_jobs` | 不与 BLAS 线程、进程预算、内存预算混淆；既有参数保留，不暗改并行策略。本版本这些参数只接受 1（见 [DESIGN.md](DESIGN.md) Threading）。 |
| 阈值、计数与列参数 | p/q/FDR 阈值用 `p_value_cutoff`/`adjusted_p_value_cutoff`/`q_value_cutoff`/`fdr_cutoff`；计数用 `n_*`，迭代上限 `max_iter`；obs/表格列用 `*_column`，AnnData 槽位键保留 `*_key` | Naming batch 4（2026-11-30）已全包落实，并把 `cores`/`threads`/`num_workers` 统一为 `n_jobs`；不留旧名别名，记录键与输出列不变。更名表见 [API_PARAMETER_DECISIONS.md](API_PARAMETER_DECISIONS.md#naming-batch-4-2026-11-30)。 |
| 覆盖与内存变异 | `overwrite` 控制既有文件/字段覆盖；`inplace` 控制输入对象原位修改 | 两者不是同义词，不互换；既有 copy/写盘接口保持原科学契约。 |

除下述七个参数外，上述统一用语是文档与后续接口设计规范，不意味着全仓语义重命名。

[逐参数决策清单](API_PARAMETER_DECISIONS.md) 使用 K/R/B/U：K（Keep）为当前名称默认保留，
R（Renamed）仅指下述七个已更名参数，B（Blocked）表示角色、单位或科学尺度差异阻止机械合并，
U（Unresolved）表示候选关系尚需逐函数语义与兼容性审查。B/U 均保持现有签名，**不是已统一**；
K 也不表示已完成科学等价验证。随机流、统计单位、feature 轴、文库角色、内存单位、路径副作用和表达尺度的依据及精确自动分类规则见该清单。

### 安全参数名统一批次

Python 顶层函数使用 snake_case；模块级 PascalCase 别名已全部移除（`ScTidyObject` 的 Seurat 风格薄方法保留）。
以下七个参数已统一（默认值、算法、返回类型及随机流不变）：

| 函数 | 旧参数 → 规范参数 |
| --- | --- |
| `scanpy_workflow.normalize_log1p` | `set_X` → `set_x` |
| `monocle2_clustering.cluster_monocle2_cells` | `explicitCluster` → `explicit_cluster` |
| `_monocle3_mnn.reduced_mnn` | `X` → `x` |
| `ddrtree.ddrtree` | `lambda_` → `lambda_value` |
| `sc_regulon_elastic_net.select_pyscenic_elastic_net` | `Cs` → `cs` |
| `sc_cellchat.infer_cellchat_communication` | `Kh` → `kh` |
| `monocle2_trajectory.run_monocle2_trajectory` | `lambda_` → `lambda_value` |

旧参数名不再作为上述函数的规范签名或运行时关键字别名；传入旧关键字会触发 TypeError，
没有添加 catch-all kwargs。`ddrtree_options` 转发网格同样只接受 `lambda_value`，拒绝 `lambda_`。
这是参数标识更名，不是科学语义统一；不改对象参数、seed/layer/assay 或私有 helper。
为保持结果结构，已有返回 metadata 键 `set_X`、`explicitCluster`、`lambda_`、`Cs`、`Kh` 原样保留，
它们不是可调用的参数别名。类方法 `ScTidyObject.NormalizeData(set_x=...)` 不在这七个顶层函数范围内，
维持既有独立 facade 合同，内部改用 `normalize_log1p(set_x=...)`。

## 返回对象与副作用

- 默认非变异：计算和绘图不应默默改输入、过滤细胞、丢弃基因或保存文件；原位操作必须按已有 API 显式选择。
- 默认返回原生对象：单对象操作保留已有原生对象类型；表格/绘图返回现有原生结果；多结果使用有名称的字典。不得为“统一”而强制封装或改返回类型。
- `overwrite=False` / `inplace=False` 是新写入接口的保守设计默认；这不是宣称每个历史函数都有这些参数或默认值。
- 读写器、导出器及已有有意变异的操作必须遵循各自文档；这些约定不改变其行为或默认值，不因一般原则掩盖例外。

## 科学语义优先于名称统一

**禁止为了命名一致破坏既有科学语义。** 不得隐式变换 counts/log/scale，不猜 assay、单位、物种或实验设计；不得把 NA 当零、把零当缺失；不得改变 feature/cell 轴、稀疏性、分类水平、患者/样本权重、随机数、拟合方法、过滤规则或返回对象。

同名不证明同算法；不同名也不证明缺失。R 文件映射中的“已有对应”仅表明找到相关 Python 模块，不能据此声称完整迁移、全参数兼容、数值等价或像素级等价。例如原生 PCA/kNN label prediction 不能冒充 Seurat anchor transfer；有限原生 CellChat/RCTD 对应不能冒充完整上游包。

## 清单生成边界

- `pathlib.Path.glob('*.py')` 仅扫描仓库根目录，本次为 119 个文件；不读取 build、benchmarks、tests、examples、docs、scripts 中的生产副本或 fixtures。
- 只将 AST `module.body` 中非 `_` 开头的 `FunctionDef` / `AsyncFunctionDef` 视为公开顶层函数；不把 nested helper、类方法或导入符号混入。
- 类、方法、私有定义和可解析的本地别名分开记录；私有模块仍列出以满足完整盘点，但其非下划线函数不因此成为稳定公共承诺。
- 签名通过 AST 直接生成，不执行模块，不手工伪造签名；动态导出/装饰器运行时签名不在此静态清单的证明范围内。
- R 仅扫描指定根目录非 haven’t_revised 的 `*.R`，不遍历子目录、不修改 R 文件。R 映射是文档映射表；未识别对应模块明确标为 `gap`。

复现命令：

```bash
python -B scripts/source_inventory.py \
  --r-root "$SCTIDY_R_SCRIPTS_DIR" --output docs/PYTHON_R_API_INVENTORY.md \
  --manifest docs/api_manifest.json
```

无参数命令仍向 stdout 输出以模块名为键的 JSON；`--output *.json` 可输出同一清单。生成器仅更新显式指定的清单产物，不修改科学源码。

## 最近五个 R 入口：已核对的参数与 gap

以下为实际入口合同，不是可互换关键字表。既有 Python 签名保持不变，不添加 legacy kwargs 或无效选项。完整参数解释同时见对应生产函数 docstring。

| R 入口 | Python 合同与明确差异 |
| --- | --- |
| `add_ucell_score` | `genes` 的命名模块列表对应 `signatures` mapping；单模块使用 `{signature_name: genes}`。`max_rank=1500`、`missing_genes='impute'` 相同；Python `chunk_size=500` 保留（R=100）。`core_count` 对应 `n_jobs=1`，`negative_weight` 对应 `w_neg=1.0`，不是别名。R `layer='counts'` 需显式选择 Python `source='layer:counts'`，Python 默认 `X`；也可选 `raw`。AnnData/ScTidyObject 使用 `add_ucell_score(object, ...)`；bulk DataFrame 使用独立 `score_ucell_bulk`，返回 sample_scores/module_scores/group_scores。支持显式 store_ranks 与 ranks 复用；不提供 assay、bpparam、force_gc。当前 R 与 Python 均默认 `overwrite=True`，False 防碰撞；`inplace=False` 返回独立同类型对象，inplace=True 返回原对象，两者独立。Python 对重复/空白/正负冲突基因严格报错，不冒充 R 的清理行为。 |
| `run_bulk_limma` | Python `counts` 是基因索引 × 样本列的原始整数计数表，`samples` 用样本索引且 ID 集必须精确匹配；`condition`/`biological_unit` 明确列角色，每组至少两个独立单位，只允许 `reference`/`contrast` 两组单比较，始终 TMM→voom。R `expression_data` 是基因列表格，`sample_metadata` 使用显式 ID 列、可有额外行，`comparisons` 是多个 limma 表达式；默认 TPM、可 log2(x+1)，也有 counts 分支及火山图。另有 `run_bulk_limma_expression` 连续表达多比较与火山图、`run_bulk_limma_design` 显式设计/contrast 入口；它们独立于 counts 路径，不能靠改参数名互换。火山图显示比较名、FC/P 阈值与分类数量。Python 保留过滤掉的基因及 NA 统计、命名字典和所有现有诊断。 |
| `plot_expression_violin` | 已核对 `features/groupby/comparisons/sample_metadata/group_order/plot_n_columns/point_size/p_value_label_offset/gene_column/sample_column/log_transform/feature_aliases/random_seed/color_values`：名称已对齐。`gene_column=0` 为 Python 零基索引（R=1）；bulk `log_transform=True` 默认与 R 一致（log2(x+1)，y 标题 `log2(TPM + 1)`）；输入应为 TPM 等线性尺度，已 log 数据须显式 `log_transform=False`；AnnData 细胞忽略该参数（同 R）。None 样式默认按 cell/bulk 分流：列数至多3/5、点大小 .02/1、标注偏移 .03/.12；seed=42，不改全局随机流。颜色仅样式，组顺序不改检验；bulk 样本等权、BH 覆盖全部请求基因×比较并保留 NA，cell 为每 feature BH。AnnData 需明确 source，非生物重复推断。返回既有 plot/stats/df（bulk 加 sample_metadata）字典。 |
| `plot_preranked_gsea_gene` | `gene_set_id` 已是精确 pathway ID；Python 接收全排名 curve 表而非 gseaResult。`gene_id` 是精确原始排名 ID，`gene_label` 仅显示文字，不等于 R `gene_symbol`。可标记非通路成员的全排名 1-based 位置；不改曲线/marker 算法与颜色。现支持可省略 gene、互斥的 gene_id/gene_symbol、调用者提供的 `symbol_map`（R mapIds 导出）或 organism 离线 ENTREZID 映射，以及绑定结果提供的 NES/FDR/show_pvalue 和 gene_marker（列 `entrez_id`）；返回三面板 plotnine `Stack`（2026-11-22，R 绘图数据一致）；绘图本身不重新计算显著性。 |
| `convert_gene_ids_to_symbol` | `convert_gene_ids` 是离线查询；`convert_gene_ids_to_symbol` 是唯一的无聚合重命名入口（DataFrame 返回 `{'bulk_data','mapping'}`，AnnData/ScTidyObject 返回同类型对象），支持一输入行一映射行、确定性碰撞命名和显式 AnnData 引用策略，详见 GENE_ID_RENAMING.md。AnnData raw 保留独立轴，不伪造 Seurat old_assay。 |

库存仍由原生成器直接再生成：签名与 manifest 不手工改写；已有“对应”仅是文件级映射，上表与 docstring 才说明这些边界。当前批次以 AST 重新生成 manifest，并更新 label transfer 的模块映射；文件级映射不代表全参数或数值等价。
