# 子群分析 7.1：direct / rerun

`sc_subcluster.run_subcluster_workflow`；`ScTidyObject.RunSubclusterWorkflow` 薄转发。原生 AnnData 输入返回 AnnData，wrapper 输入返回 wrapper。始终返回独立 child，不提供 inplace，不回写父对象。不自动选细胞类型、resolution 或生物学标签。7.2 按样本拆成 Python list、7.3 不等大小对象 barcode 标签转移待分别实现和验证。

两条路线均显式给定 `groupby`、非空 `groups`、`resolutions`；`mode` 必须为 `direct` 或 `rerun`。多个 groups 合并成一个目标细胞集合共同聚类，按父对象顺序保留。字符串与数值标签不做字符串强转（`1` 与 `'1'` 不合并），拒绝 bool、空白、缺失请求和不存在的组；源列缺失值不入选。seed 默认 42，可覆盖，传给所有随机后端。

## direct

```python
from sctidy.sc_subcluster import run_subcluster_workflow
child = run_subcluster_workflow(
    parent, mode='direct', groupby='main_cluster', groups=['A'],
    resolutions=[0.3, 0.6], neighbors_key='parent_neighbors',
    cluster_prefix='direct_sub', random_seed=42,
)
```

`find_subclusters(data, *, groupby, groups, neighbors_key, resolutions, cluster_prefix='subcluster', random_seed=42)` 为可单独调用的引擎。`neighbors_key` 必须显式引用已有 `uns` 图配置，含独立的 `distances_key`、`connectivities_key`，指向合法 sparse 图。先验证完整父图（包括未选细胞），再通过现有 `single_cell.subset` 得到精确诱导子图，调用现有 `cluster_leiden_multiresolution`。不建邻居图，不做预处理、PCA、整合或 UMAP。

至少两个选中细胞且诱导 connectivity 有正边。允许断连和孤立节点；igraph 原样处理孤立点，不补边。完全无边则按现有后端校验明确报错。输出 `<cluster_prefix>_scanpy_leiden_res_<r>` categorical 列（默认 `subcluster_scanpy_leiden_res_0_5`）（`r` 来自 `_api_utils.format_resolution`，0.8 -> `0_8`），所有 labels 仅对应 child。继承的 embedding 是全对象坐标的切片，未针对局部信号优化，也不是新局部 UMAP。旧 registry、图和聚类均保留为历史上下文，需要重新评估。

## rerun

```python
child = run_subcluster_workflow(
    parent, mode='rerun', groupby='main_cluster', groups=['A'],
    counts_source='layer:counts', resolutions=[0.3, 0.6],
    n_top_genes=2000, n_comps=20, n_neighbors=15,
    output_prefix='rerun_sub', target_sum=10000.0,
    scale=False, allow_dense=False, max_dense_bytes=1_000_000_000,
    integration_method='none', batch_column=None, harmony_n_clusters=None,
    min_dist=0.5, spread=1.0, random_seed=42, hvg_flavor='seurat',
)
```

参数需适合 child 的实际规模，PCA 分量严格小于选中细胞数与有效 HVG 数；UMAP 至少 4 个细胞。`rerun_subclustering` 引擎签名与上例 route 参数一致，独立函数不含 `mode`。统一入口只把 route 参数传给所选引擎，误用其他路线参数会报 TypeError，不静默忽略。

链路为明确 counts 源 → normalize_total/log1p → HVG（`hvg_flavor`）→ 可选 scale → centered arpack PCA → 可选 harmonypy → fresh neighbors → 多分辨率 igraph Leiden → graph UMAP。`hvg_flavor='seurat'`（默认，保持既有行为）在 lognorm 层排序 dispersion，与 R 的 vst 不等价；`hvg_flavor='seurat_v3'` 在选中子集的原始 counts 上计算 loess（span 0.3）截断标准化方差，即 Seurat `FindVariableFeatures(selection.method='vst')` 的算法，需 scikit-misc，缺失时报错不回退。`benchmarks/seurat_vst` oracle（Seurat 5.4.0，240/140 细胞、200 HVG）中 mean/variance/expected/standardized 相对误差 ≤1e-13、HVG 集合一致；近并列基因（相同计数模式）的逐名次可能与 R 互换，第 n 名边界恰有并列时集合可差个别基因。`seurat_v3` 写 `<prefix>_variances/variances_norm/highly_variable_rank/highly_variable_nbatches`，不写 dispersions 列。不删基因，不改原 X、原 layers/counts/raw。归一化写 `<prefix>_lognorm`，局部 HVG 统计写 `<prefix>_highly_variable/means/dispersions/dispersions_norm` 与 `uns[<prefix>_hvg]`；保留 inherited HVG。PCA family 为 `X_<prefix>_pca` / `varm[<prefix>_pca]` / `uns[<prefix>_pca]`。局部图为 `<prefix>_neighbors` family，labels 为 `<prefix>_<resolution>`，新局部 UMAP 为 `X_<prefix>_umap`。

`scale=True` 可选，写 `<prefix>_scaled`，不回归 metadata。稀疏 scaling 需 `allow_dense=True` 并受 `max_dense_bytes`（字节）限制；默认不触发 densification。`counts_source` 必填，可为 X、layer 或同主 feature 轴的 raw；raw 若 feature 轴不同不能作 rerun 源，但始终完整保留。拒绝已声明非 counts 的源，不猜测 counts。零 library 依现有 normalize 规则保留并警告；退化 PCA 等明确报错，无算法兜底。

Harmony 选 `integration_method='harmony'` 并显式 `batch_column`，需要至少两个实际 batch；单 batch 报错，请显式选 none，不复制 PCA 冒充校正结果。可给 `harmony_n_clusters` 支持小型合成对象（例如 3）；保留现有 harmonypy 0.0.10 版本约束，缺依赖或不支持版本报错、不安装、不回退。校正 embedding 为 `X_<prefix>_harmony`，不校正 counts。batch/condition 混杂仍需人工判断；不实现 Seurat Assay5、JoinLayers 或 IntegrateLayers。

## 保留与差异

所有新输出在 child 继承槽位和 registry 中必须未占用；不提供 overwrite，也不覆盖 active identities、旧 cluster、PCA/图 family 或 annotation。可换新 output prefix。普通嵌套 pandas/list/dict metadata、obs/var/varm/obsm/uns/raw.var 均独立；源 IDs、feature 轴、layers 与 raw 保留，父对象不变。`uns['sctidy']['subcluster']` 记录路线、选组、细胞 IDs、seed、图与 embedding 语义。旧 downstream 输出只是历史信息，未认证有效；新输出请按新名字明确读取。

R `run_seurat_subclustering` 重新处理 subset。R `find_seurat_subclusters` 实际先用继承 reduction 在全对象上调用 FindNeighbors，再 FindSubCluster，返回全父对象；Python 根据本任务合同要求已存在图、直接切出 child，因此容器和图准备语义不同。两路线都用 Python 既有 Leiden 后端，不是 Louvain/Leiden 两算法替代，也不声明 Scanpy fuzzy graph 等同 Seurat SNN 或 partitions 相等。

可执行线性合成示例见 `examples/subcluster_workflow.ipynb`。验证仅为有限 Python 合成测试和指定 notebook 代码单元。
