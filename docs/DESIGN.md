# ScTidy design and data contracts

This page summarises the design principles and the data contracts that ScTidy functions follow. Module-specific behaviour is documented in the individual pages under `docs/`.

## Design philosophy

`ScTidyObject` draws inspiration from the tidyverse in R: consistent data semantics, predictable verbs, and composable workflows. It adapts these principles to single-cell analysis in Python while retaining native `AnnData` as its sole data container. Rather than introducing a new storage format or reimplementing established algorithms, `ScTidyObject` provides a lightweight semantic interface to `AnnData` and the Scanpy ecosystem.

### Clear semantics on native data

Expression representations, cell metadata, feature metadata, embeddings, and analytical results have distinct, documented roles. A small, versioned registry records their locations and meanings without duplicating underlying data. Expression may reside in `.X` or named layers in `.layers`; layers share cell and feature axes and do not represent separate modalities. Existing data remain native, and missing provenance is treated as unknown rather than inferred.

### Predictable, verb-oriented operations

The method interface uses familiar Seurat-style names where appropriate, while the underlying function API uses Python-style `snake_case`; both share the same implementation. Important choices, including expression sources and grouping, are explicit. This naming convention is a design direction, not a claim that every method is implemented; consult the API documentation for actual availability.

### Non-mutating operations by default

Data-modifying methods return an independent `ScTidyObject` by default; explicit `inplace=True` modifies the current object. Return types follow purpose: data transformations return objects, accessors return native structures, statistical summaries return tables, and plotting returns native plotting objects. This is not strict immutability: native data remain writable through the escape hatch, and large copies carry an explicit memory cost.

### Native interoperability and an explicit escape hatch

`ScTidyObject` is a thin wrapper, not a replacement for `AnnData`; `.adata` exposes the underlying native object for compatible tools. Existing `.h5ad` files require neither mandatory restructuring nor fabricated provenance. External tools may modify native data without updating the registry. Validation can detect inconsistencies, but does not silently repair them or guarantee detection of every change. Interoperability depends on each tool's actual input requirements, not a blanket compatibility promise.

### A human-first interface

The interface is designed for experimental biologists and R/Seurat users moving to Python. Clear errors, explicit defaults, and lightweight validation help users understand their data and operations without hiding scientific choices or introducing unnecessary abstractions.

> `ScTidyObject` is not a replacement for `AnnData` or Scanpy. It is a lightweight, opt-in semantic contract built on top of them.

## Threading

This release runs single-threaded. Each public function and each computing `ScTidyObject` method runs inside `sctidy._threads.single_thread()`, which, for the duration of the call:

- limits BLAS and OpenMP thread pools (OpenBLAS, MKL, BLIS, libgomp/libomp and others detected by threadpoolctl) to one thread, including runtimes that are first loaded during the call;
- sets numba's thread count to 1;
- sets torch intra-op threads to 1 if torch is already imported (ScTidy never imports torch for this).

The caller's settings are restored when the call returns or raises. Nested calls do not re-apply or restore limits; only the outermost call does. The tidy verbs (`verbs`, `_tidy_frame`, `tidy_table`), the pipeline compiler and simple accessors are not wrapped because they do no numerical work and must stay importable without scipy.

Worker parameters that already existed (now all named `n_jobs` after naming batch 4; formerly also `num_workers`/`threads`, in scDblFinder, velocity, CellRank, UCell, pySCENIC GRN/AUCell/cisTarget, CellPhoneDB, preranked GSEA and GSVA) keep their default of 1 and reject any other value with `ValueError`. Third-party calls that take a worker or thread argument receive 1 explicitly. Default-path numerical results are the same as before.

`scipy.optimize.linprog(method='highs')` is called without a `threads` option. HiGHS fixes its thread configuration at the first LP call in a process, and passing a thread option later can make subsequent solves fail; the separation checks in the Monocle 2 and glmGamPoi-style models therefore rely on the solver default, and a regression test runs the first LP inside the single-thread scope.

External vendor executables (Cell Ranger, STAR, Space Ranger, SAW) run as separate processes and keep their own core settings (`--localcores`, `--runThreadN`, `--threads-num`), resolved by `resolve_fastq_resources`; see [FASTQ_RESOURCES.md](FASTQ_RESOURCES.md).

Parallel execution is planned for a later release. Internal parallel paths (joblib in the GRN and CellPhoneDB ports, the vendored pyUCell chunk executor) are kept but are not reachable from the public API in this release.

## 不破坏的数据契约

- AnnData 是当前单细胞原生容器；未来可选 MultiOmics 使用 MuData。可选门面不替代标准容器，不新增自定义异常。
- obs/var 是权威 metadata；对外表格默认使用原生 pandas.DataFrame，不新增 Tibble/自定义包装容器，不维护第二份数据。
- ID 必须唯一、非缺失、非空白字符串；symbol 不替代 feature ID。
- sample、library、patient 不自动等同，生物单位由用户声明。
- X 不自动代表 counts，raw 不自动代表原始计数且可有不同 feature 轴。
- source 显式选 X/layer/raw；layer 写入目标与 source 不混用。
- NA、有效零、未观察组合不同，不能填假零或字符串化缺失。
- 稀疏矩阵不默认全量 dense；fetch/DE 的预算不是总内存限制。
- HVG 只标记，不删除 feature。
- get 只读；set 明确 ID 对齐、覆盖和部分写入策略。
- inplace=True 的写操作返回同一 AnnData；inplace=False（默认）返回独立对象。构造器和只读 accessor 的 copy 不变。
- view 原位写拒绝；backed 应显式 to_memory，禁止隐式磁盘加载/写入。
- subset 返回副本，raw feature 轴遵循 AnnData 例外。
- 继承图是诱导子图，旧 uns 不自动有效；调用方需重评估。
- 普通嵌套 metadata 隔离不等于任意自定义对象或全部 uns 保证。
- 验证/候选提交边界失败不半写，不承诺内存耗尽、并发、磁盘事务或恶意对象副作用回滚。
- 原生对象可被用户直接修改，无全局保护、全面自动审计或自动失效追踪。

## 表格接口

- pandas 是默认表格底座；轻量 tidy 函数接收/返回原生 DataFrame，配合现有 `>>>`，不另建包装容器。
- DataFrame 表格操作统一为 `sctidy.verbs`（同时接受 ScTidyObject/AnnData 与 pandas DataFrame）：filter/select/mutate/arrange/distinct/rename/slice_head/slice_sample/count/group_by/summarise/join/separate/unite 及值函数 case_when/recode/coalesce/str_c/n；纯 pandas 核心在私有 `_tidy_frame.py`，对象侧与公开签名在 `verbs.py`。只取 dplyr 中常用且语义明确的部分，并在易出错处收紧（join 默认检查 many-to-one、NA 键不匹配、键类型须一致；recode 检查不存在的键；混合值类型报错）。`tidy_table.py` 只保留共享的元数据拷贝/校验辅助。bind_rows、pivot_longer、pivot_wider 只接受 DataFrame（拼接时值类型须一致、行名须唯一；pivot_wider 重复组合报错），对象先取 `obj.meta` 或 `fetch`。
- AnnData、稀疏矩阵、Scanpy、DESeq2/edgeR 移植保持原生科研计算；不为表格风格全量 dense 或复制全矩阵。
- 表格操作须明确 ID 对齐、NA 与有效 0、分类水平、行序、分组 NA 与未观察组合的语义；join 须明确键基数、未匹配项与行数膨胀的检查和处理；写入须显式按 ID 回填，不隐式回写。
- 后续不把 tidypyrs 引入或保留为项目必需依赖，也不为其专门转换类型。
- `get_metadata/get_features/get_embedding/fetch_data/summarize_composition` 输出 pandas；前三者没有 `format` 参数，`fetch_data/summarize_composition` 仅接受 `format='pandas'`。写入输入仅接受原生 pandas.DataFrame，其他表格需调用方显式转换。
- 项目不直接依赖或导入 tidypyrs、polars、pyarrow，不提供兼容转换。第三方依赖内部可选使用 pyarrow 不构成本项目直接依赖。
- tidy 操作每次返回独立 DataFrame，保留 index、行序及 pandas dtype；普通 object metadata 尽力逐格 deepcopy。pandas `deep=True` 本身不递归复制任意嵌套自定义对象，本 API 同样不承诺此类对象的递归隔离。

## 推断与展示边界

- 组成仅描述，不把 cells 当独立重复。
- 设计 full_rank 不是统计充分性或效应可估性的完整证明。
- 独立 DE 拒绝重复主体；配对 DE 要求每主体每条件恰一个样本。
- 两重复/两 pair 只是硬下限，不保证功效、因果或真实科学适用性。
- DE 保留全 source feature、未拟合真实 NA、Cook/独立过滤 NA。
- BH 只当前 group/contrast 后端可检验及独立过滤集合，不跨组。
- DESeq2 移植的 parametric trend 失败时按 DESeq2 自动改用 `fitType="local"`（locfit 1.5-9.12 local trend，已移植，`sctidy/_vendor/deseq2/_locfit.py`）并发出 UserWarning；适配器不额外重试。
- attrs 及最新 uns 配置仅便利，不是永久审计轨迹。
- UMAP 是探索展示、Leiden 是图 partition，不自动注释细胞类型。
- 表达阈值比例不等于生物检测率或 marker 推断。
- 绘图不 show/save，不改生产 backend/rcParams；调用方管理 Figure。

## 交互契约

- 启用必须单独一个 cell，然后才可输入 >>>；结束显式 disable。
- RHS 必须调用，上游默认首参数，单个直接 _ 可定位。
- 原生 >>、字符串、注释保持原义，可信源码单次顺序求值。
- 关闭原位恢复可识别自有 guard，保留第三方元素，不恢复旧列表快照。
- 第三方保留的 wrapper 关闭后仅委托原函数。
- pipeline_enabled 检查直接 hook 身份，不证明所有扩展/前端行为。
- shell_futures=False 创建新 compiler，不支持 >>>。
- 含 >>> 的 cell 优先管道，不能同时依赖 doctest 提示符剥除。
- IPython 原生 Unicode 分隔符完整性探测限制不由本适配修复。
- Positron、任意扩展、自定义 compiler 未作普遍兼容承诺。
