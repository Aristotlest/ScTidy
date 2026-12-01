# 内置 Harmony 源码闭包

## 范围与入口

生产入口仍为 `sc_integration.run_harmony`（wrapper 方法 `ScTidyObject.RunHarmony`），从 `_vendor.harmony.harmony` 调用固定 **harmonypy 0.0.10** 算法。内部 `UPSTREAM_VERSION` 替代外部 distribution metadata 查询；不再要求能导入外部 `harmonypy`。NumPy、pandas、SciPy、scikit-learn、AnnData 等科学依赖仍保留，未安装、卸载或修改环境。

`_vendor/harmony/harmony.py` 与固定归档中的文件逐字节相同，仅包含原四个算法定义 `run_harmony`、`Harmony`、`safe_entropy`、`moe_correct_ridge` 及原 imports/logger。未纳入 lisi 或上游完整包。KMeans、inv、熵、块更新、dtype、收敛及随机化行为均未调整；原 logger 重复加载可增加 handler 的行为也未清理。

现有 batch factorization、输入检查、copy/inplace、失败原子性、RNG 恢复与 metadata contracts 均保留。provenance 仍记录 `backend='harmonypy'`、`backend_version='0.0.10'` 及既有字段；归档来源另外记录在 manifest，不更改业务 metadata schema。不提供多线程全局 RNG 隔离保证。

## 来源与许可证

固定来源、归档 hash、源码 hash 和许可证 hash 见 `_vendor/harmony/SOURCE_MANIFEST.json`。

- archive SHA256: `27bd39a6f9ada1708ffa577e46c9b7363d1e2fd62740e477ce11fd61819a54df`
- harmony.py SHA256: `4ae9995b5425bff9f998b41cd842aa816e4131af69f1251d90b4cd4b728b6105`
- LICENSE SHA256: `3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986`

源码版权头和完整 GPL-3.0-or-later 许可证原样保留在 vendor 目录。项目根许可证未更改。组合分发须满足 GPL 兼容性、对应源码及相关义务；技术验证不等于法律结论。

## 验证与复现

仅使用小型合成输入。`tests/test_internal_harmony.py` 的 oracle 按以下顺序解析：(1) `HARMONY_EVIDENCE_DIR` 下的固定 source archive（harmonypy-0.0.10.tar.gz，SHA256 校验）；(2) 否则使用已安装的 harmonypy 发行包，仅当版本恰为 0.0.10 且 `harmonypy/harmony.py` 字节与固定 wheel RECORD 哈希（`sha256=SumZW1Qlv_n5mLQc2EKqgW5BMa9p8SUdkLTNS3KLYQU`，12783 字节）及已安装 RECORD 条目一致时接受；(3) 两者皆无时明确 skip。oracle 源码在独立 namespace 中执行，不 import harmonypy，不下载。adapter 全等价测试以 oracle 替换当前 adapter 导入的 vendored backend 运行，与未替换运行逐项精确比较（history 时间戳以固定时钟消除）。接入前 adapter 备份 `sc_integration.py.before` 的历史源码比对与历史 adapter 分支已在版本统一 U1（2026-11-26）退役。

```bash
# HARMONY_EVIDENCE_DIR=<directory with the pinned archive> is optional (see above)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
timeout 110s python -B tests/test_internal_harmony.py
```

生产测试比较 archive namespace oracle 全状态、输出和 shape/dtype，包括多 seed、默认/显式 nclust、参数、受限迭代及默认迭代/收敛设置。覆盖 AnnData/ScTidyObject、copy/inplace、轴、嵌套 metadata、失败/RNG/输入边界。fresh process 在实际正式入口运行前阻断外部 harmonypy import 与版本查询，并确认模块来自生产路径。测试 mock 已改指内部模块，固定版本拒绝分支也保留测试。

不运行下游 neighbors/UMAP 或自定义 Scanpy PCA 链；未使用真实数据，不声明生物学有效性、跨硬件/依赖版本一致性、性能或 R Harmony parity。官方直接输入带未观测类别的 categorical batch 的 shape bug 保留（archive 与生产实现同样失败）；adapter 原有 factorization 不受此输入形式影响。

## 边界

只内置 Harmony 固定最小闭包。GSVA 等依赖 R/Bioconductor 对象语义、方法选择或大型依赖链的组件不适合按此方式直接内置，继续使用显式外部后端与版本/输入合同。
