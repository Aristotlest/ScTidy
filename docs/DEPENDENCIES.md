# 按能力依赖与实测环境

## 能力清单
| 能力 / 清单 | 说明 |
|---|---|
| RNA velocity `velocity_analysis` | 基础依赖为 anndata/numpy/pandas/scipy；scvelo 仅调用时懒加载。UniTVelo 后端已移除；VeloVI 未接入。 |
| [p0](../requirements/p0.txt) | pipeline 编译/CLI 仅标准库，python -S 可运行 CLI |
| `object_display.glimpse`（无需额外清单） | 导入及内置对象展示仅标准库；从 sys.modules 识别已加载的 pandas/numpy/scipy.sparse/anndata，不主动导入科学栈；无 rich/Jupyter 依赖 |
| [tables](../requirements/tables.txt) | `sctidy.verbs` 处理 pandas DataFrame 只需 pandas/numpy；不导入 AnnData/SciPy |
| [interactive](../requirements/interactive.txt) | IPython 仅交互启用需要；导入 interactive 本身不强制 IPython |
| [anndata](../requirements/anndata.txt) | single_cell、ScTidyObject、object_io 实际需要 numpy/pandas/scipy/anndata；科学模块经内部导入同样需要这些基础包 |
| R object bridge（Python 标准库） | `r_object_bridge` 延迟使用 subprocess/shutil/tempfile 调用 Rscript；R 环境按来源另需 SeuratObject、SingleCellExperiment/SummarizedExperiment、Matrix、jsonlite。它们不是 Python 包，不安装；不需要 zellkonverter/pyreadr |
| [scanpy](../requirements/scanpy.txt) | QC/normalize/HVG/PCA 等调用懒加载 scanpy；仅 import 模块不需要 scanpy |
| [hvg-v3](../requirements/hvg-v3.txt) | seurat_v3 另需 scikit-misc（import 名 skmisc） |
| [neighbors-umap](../requirements/neighbors-umap.txt) | neighbors/UMAP 实际 umap-learn（import 名 umap） |
| [leiden](../requirements/leiden.txt) | Leiden 固定 igraph，不是 leidenalg，不 fallback |
| [de](../requirements/de.txt) | 仅 Milo `run_milo_da(solver='pydeseq2')` 需 pydeseq2；两 pseudobulk DE 入口（`method='deseq2'` 与 `'edger_qlf'`）使用内置原生 DESeq2 1.54.0 / edgeR 5.0.0 移植，不需 pydeseq2 或 Scanpy |
| [plotting](../requirements/plotting.txt) | 仅绘图需 matplotlib；汇总不需 matplotlib/scanpy，但 visualization→scanpy_workflow→single_cell 仍需全部科学基础 |
| [validation](../requirements/validation.txt) | notebook 验证需要 nbformat/nbclient/ipykernel/jupyter-client；unittest/runner 主入口仅标准库 |
| [ci-constraints](../requirements/ci-constraints.txt) | CI 测试任务的 pip 约束：`.[test,scanpy,plotting]` 解析出的包固定为 sctidy 开发环境版本（pandas 2.3.1、numpy 2.2.6、anndata 0.12.0 等）；不是完整环境锁 |

表格直接使用 pandas；`sctidy.verbs` 的 DataFrame 能力只需 pandas/numpy；项目不直接 import polars 或 tidypyrs。pyarrow 仅在 `run_pyscenic_cistarget` 读取 cisTarget Feather 排名库时懒加载（extra `regulon`）。
**精确固定**：`pyproject.toml` 的核心依赖和每个 extra 都写成 `==` 精确版本（等于 sctidy 开发环境的实测版本，一份清单见 [tested-primary](../requirements/tested-primary.txt)），构建依赖也固定为 setuptools/wheel 的具体版本。这样 `pip install` 不会把 pandas 3、anndata 0.13 等未适配的新版本带进来；代价是与其它要求不同版本库的项目共存时需要放宽约束（`pip install --no-deps` 或覆盖 constraints）。传递依赖仍未锁定，CI 用 [ci-constraints](../requirements/ci-constraints.txt) 固定。

该清单不是第三方传递依赖闭包。distribution 名由 importlib.metadata 核实：
`scikit-misc` 对应 skmisc，`igraph` 对应 igraph，`umap-learn` 对应 umap，`jupyter-client` 对应 jupyter_client。

RNA velocity 的 `ScTidyObject.RunVelocity` 基础依赖为 AnnData/NumPy/pandas/SciPy；scVelo 仅调用时可选导入。UniTVelo 后端已删除（不再接受 `method='unitvelo'`）；VeloVI 当前接口暂不支持。

## 原生移植（不再是运行时依赖）

以下上游包已移植到 `sctidy/` 内部，原包仅作为测试 oracle（未安装时对应 oracle 测试 skip）；许可与来源见 `NOTICE.md` 与 `licenses/<dir>/NOTICE.md`。

| 能力 | 原运行时依赖 | 现状 | Oracle 测试 |
|---|---|---|---|
| `run_pyscenic_grn` / `run_pyscenic_aucell` / `run_pyscenic_cistarget` / `finalize_pyscenic_regulons` | pyscenic、arboreto、ctxcore、dask、distributed（及旧 loompy） | `_grn_native.py`、`_pyscenic_native.py`、`_ctxcore_native.py`；只需核心依赖，cisTarget 另需 pyarrow；不再需要 `DASK_DATAFRAME__QUERY_PLANNING` | `tests/test_regulon_native_oracle.py` |
| `run_cellphonedb_statistical` | cellphonedb 5.0.1（及 geosketch、fbpca、ktplotspy、pyCirclize、biopython、numpy-groupies） | `_cellphonedb_native.py`；只需核心依赖 | `tests/test_cellphonedb_native_oracle.py` |
| GSVA `gsva_analysis` | inmoose（limma） | 使用已 vendored 的 `_vendor/limma` | `tests/test_gsva_score_comparison.py` |
| Scrublet `threshold_minimum` | scikit-image | `_vendor/scrublet/_threshold.py` | `tests/test_vendor_threshold_minimum.py` |
| CNV `run_infercnv` / `score_cnv` / `score_ithgex` / `score_ithcna`（`sc_cnv`） | infercnvpy 0.6.1（及其 scanpy、tqdm 运行路径） | `_vendor/infercnvpy`（BSD-3-Clause，逐块串行）；只需核心依赖 | `tests/test_infercnv_vendor.py` |
| BANKSY `build_banksy_matrix`（`spatial_banksy`） | pybanksy 1.3.5（及其 scanpy、leidenalg、igraph、umap、matplotlib、seaborn 运行路径） | `_vendor/banksy`（GPL-3.0，仅特征构建闭包；PCA/Leiden 用 ScTidy 现有函数）；只需核心依赖 | `tests/test_banksy_vendor.py` |
| Milo `build_milo_nhoods` / `run_milo_da` / `annotate_milo_nhoods` / `annotate_milo_nhoods_continuous`（`sc_milo`） | pertpy 1.4.0（及其 mudata、scanpy、scverse_misc、fast_array_utils、matplotlib、seaborn 运行路径；mixed model 另需 formulaic_contrasts） | `_vendor/milo`（MIT，仅邻域构建/计数/DA/注释闭包；不含绘图；`solver='edger'` 分支改用 `_vendor/edger` 纯 Python 移植，不用 R/rpy2）；邻域与注释只需核心依赖，DA 需 `de` extra（pydeseq2；`solver='edger'` 与 mixed model 只需其依赖 formulaic）；R miloR 2.10.0 仅作 oracle | `tests/test_milo_vendor.py`、`tests/test_milo_edger_oracle.py` |
| Seurat `FindConservedMarkers` 合并 p（`sc_markers.find_conserved_markers`） | 无（R metap 1.14） | `minimump` 公式 `1 - (1 - min p)^m` 在 `sc_markers.py` 重实现；k-means（`spatial_niche.build_niche_assay`）用 `_r_kmeans.py` 移植 R 4.6.2 `stats::kmeans`（Hartigan-Wong）；只需核心依赖 | `tests/test_seurat_marker_tests_r_oracle.py`、`tests/test_spatial_niche_r_oracle.py` |
| Slingshot `run_slingshot`（`sc_slingshot`） | pyslingshot 0.2.0 + pcurvepy2 0.2.1（及 pyslingshot 声明的 matplotlib、seaborn、networkx、tqdm、notebook 运行路径；pyslingshot 声明 numpy<2，已安装版本在环境 NumPy 2.2.6 上仅作测试 oracle 运行） | `_vendor/slingshot`（声明 MIT，上游无许可证文本）+ `_vendor/pcurvepy2`（随发行包的许可证文件为 GPL-3.0，元数据声明 MIT）；仅拟合闭包，不含绘图与 pickle 参数读写；只需核心依赖 | `tests/test_slingshot_vendor.py` |
| pseudobulk DE `method='edger_qlf'`（`run_pseudobulk_de` / `run_pseudobulk_design_de`） | 无（新能力；R edgeR 5.0.0 + limma 4.0.0 仅作 oracle） | `_vendor/edger`（GPL (>=2)，glmQLFit legacy=FALSE + glmQLFTest 的 R/C 源码手工移植，numba 内核；复用 `_vendor/tmm.py`、`_vendor/expression_filter.py`、`_vendor/limma` squeeze_var；同一包另含供 Milo `solver='edger'` 使用的 estimateDisp、glmQLFit legacy=TRUE、glmLRT 移植）；只需核心依赖 | `tests/test_edger_ql_port.py`、`tests/test_edger_estimate_disp.py` |
| Seurat CCA/RPCA 整合 `run_seurat_integration` / `ScTidyObject.IntegrateLayers`（`sc_seurat_integration`） | 无（新能力；R Seurat 6.0.1 `IntegrateLayers` + RANN 仅作 oracle） | Seurat 6.0.1 R/C++ 源码手工移植（MIT），exact 模式：精确 SVD/PCA 与精确欧氏近邻代替 irlba/EigenGramPCA/Annoy；样本树用 `_r_hclust.py`；只需核心依赖 | `tests/test_seurat_integration_r_oracle.py`、`tests/test_seurat_integration_contract.py` |
| Seurat `SCTransform(vst.flavor = "v2")` `run_sctransform` / `ScTidyObject.SCTransform`（`sc_sctransform`） | 无（新能力；R Seurat 6.0.1 `SCTransform` + sctransform 0.4.3 + glmGamPoi 1.26.0 仅作 oracle） | Seurat 6.0.1 R/C++（`SCTResidualStatsAndCorrected`、`SCTPearsonResidualMatrix`）与 sctransform 0.4.3 vst 步骤手工移植（Seurat MIT；sctransform GPL-3）；拟合复用已验收的原生 v2 估计器，其 `glm_gp(~1, offset)` 与 `overdispersion_mle` 为 glmGamPoi 1.26.0 逐位移植（`_glmgampoi_overdisp.py`，MIT；DESeq2 来源函数 LGPL (>= 3)），`nlminb` 为 R 4.6.2 PORT 逐位移植（`_r_nlminb.py`，GPL (>= 2)；numba 内核，无 numba 时纯 Python 回退且逐位一致）；R 随机流用 `_r_random.py`；只需核心依赖 | `tests/test_sc_sctransform_r_oracle.py`（opt-in）、`tests/test_sc_sctransform_contract.py`、`tests/test_glmgampoi_overdisp_exact.py` |
| SingleR 单参考注释 `run_singler`（`sc_singler`） | 无（新能力；R SingleR 2.16.0 `SingleR()` 仅作 oracle） | SingleR 2.16.0 R 代码（GPL-3）与 assorthead 1.8.0 中 singlepp / singler_classic_markers / topicks / quickstats / tatami_stats / scran_aggregate C++ 头文件（MIT）手工移植，numba 内核（`_singler_core.py`）；仅 classic markers、单参考、`aggr.ref=FALSE`；只需核心依赖 | `tests/test_singler_r_oracle.py`、`tests/test_singler_contract.py` |
| fastMNN / reducedMNN 批次校正 `run_fastmnn`（`sc_fastmnn`） | 无（新能力；R batchelor 1.30.0 `fastMNN()` / `reducedMNN()` 仅作 oracle） | batchelor 1.30.0 R 代码（GPL-3）、BiocNeighbors 2.8.0 `findMutualNN`、BiocSingular 1.30.0 `ExactParam` 与 assorthead 1.8.0 中 knncolle 3.1.2 / knncolle_kmknn 0.2.1 / kmeans 4.0.7 / aarand 1.1.0 C++ 头文件（MIT）手工移植（`_fastmnn_core.py`、`_knncolle_kmknn.py`、`_mt19937_64.py`，numba 内核）；exact 模式：精确 SVD 代替 irlba；精确近邻，`nn_method='kmknn'`（默认，同 R 默认 `KmknnParam()`，含并列顺序）或 `'exhaustive'`（同 `ExhaustiveParam`，并列按较小索引）；只需核心依赖（numpy/scipy/numba） | `tests/test_fastmnn_r_oracle.py`、`tests/test_fastmnn_contract.py`、`tests/test_knncolle_kmknn.py` |
| ORA 在线 KEGG 下载 `_ora_data` | requests | 标准库 `urllib` | `tests/test_overrepresentation_clusterprofiler.py` |

adjustText 未 vendored：plotnine 自身也直接 import 外部 adjustText，vendoring 不能移除该依赖，因此保留为 `plotting` extra 的可选包（`monocle2_volcano_plotting` 懒加载）。

pyproject extras：`regulon = [pyarrow]`；CellPhoneDB 统计分析为原生移植，无 extra（空的 `cellphonedb` extra 已于 2026-11-26 删除）；`gsea`/`ora = [gseapy]`；`doublets = [xgboost, networkx]`。

## R oracle 测试开关

R 不是运行时依赖。多数 R oracle 测试在其固定 `Rscript` 存在时自动运行（`tests/conftest.py` 的守卫在缺失时 skip，并给含 `Rscript` 的模块加 `r_oracle` 标记）。少数 oracle 较慢、需要额外 R 库或依赖仓库外的固定 R 输出，属于 opt-in，统一由 `tests/r_oracle_switch.py` 控制：

| 变量 | 作用 |
|---|---|
| `SCTIDY_RUN_R_ORACLES=1` | 运行全部 opt-in R oracle；目录型 oracle 未显式设置时使用 `PINNED_ORACLE_DIRS` 中存在的开发机固定目录，否则 skip |
| `SCTIDY_SKIP_R_ORACLES=1` | 优先级最高：不运行任何 R oracle（CI 使用） |
| `SCTIDY_RUN_NETWORK_TESTS=1` | 运行标记为 `network` 的联网测试（实时 KEGG REST；KEGG R oracle 中 clusterProfiler 另从 YuLab 服务器下载分类表）；仓库不含 KEGG 数据 |
| 旧别名 | `SCT_RUN_R_ORACLE`、`SCT_OPTIONS_R_ORACLE`、`SCT_RESIDUAL_R_ORACLE`（=1 时启用对应模块）；`SCTIDY_SOUPX_RLIB`（含 CRAN SoupX 的 R 库；本机默认 `soupx_rlib` 为参考 R 库，SoupX 1.6.2）；目录变量 `SCT_PUBLIC_DESIGN_ORACLE`、`SCT_SAMPLING_ORACLE`、`SCT_GLMGAMPOI_ORACLE`、`SCT_1B_REFERENCE_DIR`、`SCT_OVERDISP_VISIUM_CAPTURE`（Visium step-1 glmGamPoi 捕获目录） |

不设任何变量时行为不变：opt-in oracle 被 skip。clean-room 模块（`sc_ambient_rna`、`_kernel_pls`、`_glmnet_irls`）的黑盒 oracle 分别为 `tests/test_ambient_rna_soupx_r_oracle.py`（opt-in，`SCTIDY_RSCRIPT` + SoupX 1.6.2）、`tests/test_kernel_pls_r_oracle.py`（`SCTIDY_RSCRIPT` + pls 2.9.0）和 `tests/test_glmnet_irls_r_oracle.py`（`SCTIDY_RSCRIPT` + glmnet 5.2）；SoupX、pls、glmnet 均不是项目依赖，也不随包分发。

## 实测与限制

主测试环境：CPython 3.12.16。
NumPy 2.2.6、pandas 2.3.1、SciPy 1.15.2、AnnData 0.12.0、IPython 9.1.0、Scanpy 1.11.3、scikit-misc 0.5.2、umap-learn 0.5.9.post2、
igraph 0.11.9、PyDESeq2 0.5.4（仅 Milo `solver='pydeseq2'`）、Matplotlib 3.10.3；可选 G02 后端 scvelo 0.3.4、cellrank 2.3.3、pygpcca 1.0.4、Jinja2 3.0.3；完整版本列表见 `requirements/tested-primary.txt`。

主环境 `pip check` 通过（2026-11-09）。

`scripts/validate.py environment` 只采集有限项目包、解释器/prefix 和 pip check，不读取密钥或全部环境变量。缺少 Scanpy 的环境中相关测试 skip，不代表 Scanpy 兼容通过。

```sh
python scripts/validate.py environment --output-dir /path/outside/repo/environment
```

## STARsolo
需要独立现代 STAR（推荐 2.7.11b）、用户准备的 STAR 索引和未压缩 whitelist；gzip FASTQ 执行需 zcat。不可拿 Cell Ranger 2.7.2a 当现代 STARsolo。Python 读取使用 scipy/numpy/pandas/anndata/threadpoolctl；dry-run 无需外部二进制，reader 不调用外部工具。

### Optional scDblFinder-style runtime

`sc_doublets` 需现有 numpy/scipy/pandas/anndata、scikit-learn>=1.4、
xgboost>=2（CPU）、threadpoolctl；无 R、GPU 或算法 fallback。
隔离验证所用版本为 sklearn 1.7.1 / xgboost 3.4.1。
版本实际记录到报告；最低版本组合尚未独立验证。详见 [SCDBLFINDER.md](SCDBLFINDER.md)。

## Task3 optional Harmony

[requirements/harmony.txt](../requirements/harmony.txt) is a historical external backend reference; the production adapter uses the internal Harmony source closure. AnnData/NumPy/pandas/SciPy are the scientific base imports. See [HARMONY_INTEGRATION.md](HARMONY_INTEGRATION.md).

## G02 optional scVelo / CellRank tested environment

在项目测试环境中验证的组合：scvelo 0.3.4、cellrank 2.3.3、pygpcca 1.0.4、Jinja2 3.0.3。安装将 Jinja2 从 3.1.6 调整为 3.0.3，并新增 scvelo、cellrank、pygpcca 及 docrep、pygam、rich 等传递依赖；NumPy、SciPy、pandas、AnnData、Scanpy和Python未变。`pip check`通过。

G02 后端合成数据验证：scVelo stochastic velocity、CellRank deterministic transition、用户显式终末状态 fate。针对测试：50 passed、0 skipped。只证明固定小型合成数据及当前版本组合可运行，不代表真实数据验证、其它版本兼容、GPU/PETSc/SLEPc或大规模性能通过。运行警告包含 scVelo 对新NumPy行为的deprecation提示及CellRank multiprocessing fork警告。pygpcca为LGPLv3+；完整依赖许可和再分发仍须单独审查。

测试命令：
`python -B -m pytest -p no:cacheprovider -q tests/test_velocity_analysis.py tests/test_cellrank_analysis.py -rs`
