# Regulon reference-resource registry

`sc_regulon_resources.py` 是独立的 SQLite 元数据工具，不是运行/结果数据库；仅依赖 Python 标准库与 pandas，不导入 pySCENIC、ctxcore 或 pyarrow。不接入 facade，不自动建库、下载、选择参考库或保存分析结果。

```python
from sctidy.sc_regulon_resources import create_resource_db, register_resources, query_resources

create_resource_db("/explicit/existing/directory/resources.sqlite")
register_resources("/explicit/existing/directory/resources.sqlite", [{
    "species": "human", "assembly": "hg38", "resource_kind": "ranking",
    "path": "/original/resources/hg38_rankings.feather",
    "window": "500bp_up_100bp_down", "version": "v10_clust",
    "source_url": None, "source_date": None,
}])
resources = query_resources("/explicit/existing/directory/resources.sqlite",
                            species="human", verify_hash=True)
```

## 约定

- `create_resource_db(db_path)`：显式创建新库，父目录须存在；已有文件不覆盖，返回绝对 `Path`。
- `register_resources(db_path, resources)`：非空 list/tuple，每项为元数据字典；返回 `None`。仅允许 `human/hg38` 和 `mouse/mm10`，kind 为 `ranking`、`motif_annotations` 或 `tf`。必填 `species/assembly/resource_kind/path/version`，ranking 还必填 `window`；其他类型 window 可为 `None`。版本与窗口由调用方明确声明，无科学默认值。
- `source_url/source_date` 可缺省或为 `None`。日期若已知须为真实来源日期 `YYYY-MM-DD`，不能用本地 mtime 或获取日期冒充官方发布日期。URL 是来源声明，不证明文件的官方身份；未知就留空。
- 可传 `expected_sha256`（小写64位 hex）：登记仍流式读取真实文件，仅在匹配时写入；调用方摘要不能代替实测。数据库保存绝对原路径、SHA256、字节数和实际校验时间。资源不复制、不转换、不清洗。全部验证先于 SQLite 写入，同批写入使用一个事务。
- 逻辑身份为 `(species, assembly, resource_kind, window, version)`；同身份、路径、字节及来源完全相同则幂等不写。身份或路径相同但内容/元数据不同会报错，不静默覆盖；独立不同来源集合请明确使用不同 version。
- 空文件、缺失文件、`.part`、声明的物种/assembly 不匹配及明显矛盾的 assembly 文件名均拒绝。Feather 保留原格式；检查 V2 头尾 envelope 防明显截断，**不等于原生 Arrow/ctxcore 格式、索引或生物学身份验证**。使用前须在独立 backend 环境完成原生预检；本工具不强迫安装该环境。motif `.tbl`/TF 文件只登记，不解析或修改内容。
- `query_resources(db_path, *, species=None, assembly=None, resource_kind=None, verify_hash=False, limit=None)` 返回单个 DataFrame，按身份/路径确定性排序。只检查选中记录的可读性、大小和 ranking envelope；缺失或不一致报错。`limit=0` 有效，bool 不可冒充整数；`verify_hash` 必须是严格 bool。
- `available=True` 表示此次可读性/大小检查通过。未重新散列时 `hash_verified` 为 nullable boolean `NA`，不能声称当前字节与旧摘要相同；只有 `verify_hash=True` 当次比较通过才为 True。`hash_checked_at` 是登记时的校验时间，不是最新查询时间。不写缓存或更新数据库；检查之后的外部文件变化不在保证范围内。
- `license_status` 固定为 `unverified`，不提供许可认证入口；来源 URL/下载校验通过都不等于拥有重新分发许可。资源和登记库均不随代码自动打包。

## 当前边界

本模块最初版本仅增加资源 registry、合成 unittest 与本文档，未改当时的 API manifest、GRN/CTX/AUC/pipeline/facade；后续 registry API 已纳入 manifest，仍不自动接入分析或 facade。registry 的 Python 3.12 可运行本身不代表 CTX 可运行。后续主环境 Python 3.12.16 的原生合成 GRN → CTX → regulon → AUCell 链已通过 45/45 检查，依赖两项本地兼容补丁：pySCENIC `transform.py` 三处 `np.object` 改为 `object`，ctxcore `__init__.py` 由 `pkg_resources` 改用 `importlib.metadata`；并在导入前显式设置 `DASK_DATAFRAME__QUERY_PLANNING=False`。原 111 个发行包版本保持不变，新增 37 个发行包，兼容修复期间全部 148 个版本不变。这不表示上游未打补丁的软件可直接运行，也不构成真实生物学数据验证。内存预估是运行前估计，不是硬性 RSS 上限；本 registry 本身不执行分析内存保护。
