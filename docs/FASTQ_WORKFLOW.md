# FASTQ → counts + velocity 输入（Cell Ranger / STARsolo）

## 推荐：一次执行，原生 AnnData 衔接下游

统一入口复用既有后端与 reader，不新增 workflow 或数据容器。`backend` 必须显式指定，无默认值：`'cellranger'`（Cell Ranger count，仅表达 counts，无 velocity 层）、`'starsolo'`（STARsolo `--soloFeatures Gene Velocyto`，counts 加 spliced/unspliced/ambiguous）或 `'both'`。缺失或未知值抛出列出三个选项的 `ValueError`；`'velocyto'` 抛出说明已删除 velocyto/loom 支持、改用 STARsolo 的 `ValueError`。`run=False`（默认）返回计划；`run=True` 的单后端返回一个 `ScTidyObject`，通过 `adata = result.adata` 直接进入当前 QC、聚类、marker 和 plotnine。`backend='both'` 返回 `{'cellranger': obj, 'starsolo': obj}`，各自 `.adata` 独立，不合并后端计数。用户无需手动定位 MTX，也无需为了保存而再次调用 reader 读取大型矩阵。

RNA velocity 的 spliced/unspliced 计数只来自 STARsolo Velocyto 矩阵（`Solo.out/Velocyto/filtered|raw`）。ScTidy 不再运行 velocyto，也不读取 velocity loom；Cell Ranger 只负责表达 counts。

```python
from pathlib import Path
from sctidy.fastq_workflow import fastq_to_object

# Explicit execution: inspect a dry-run plan with the same arguments first.
result = fastq_to_object(
    'S1', '/data/S1_fastqs', None, '/results/unique_run',
    backend='starsolo',
    starsolo_genome_dir='/refs/STAR-2.7.11b-index',
    starsolo_whitelist='/refs/3M-february-2018.txt',
    starsolo_chemistry='10x_3prime_v3',  # Confirm from experiment metadata.
    run=True,
)
adata = result.adata
bam_path = Path(adata.uns['sctidy']['fastq_workflow']['bam'])
assert bam_path.is_file()  # Native BAM is retained, not converted into H5AD.
# Optional, explicit save of the already loaded AnnData; no matrix re-read.
destination = Path('/results/S1.h5ad')
if destination.exists():
    raise FileExistsError(destination)
adata.write_h5ad(destination)
```

默认执行不保存 H5AD；也可在统一入口显式传 `output_h5ad`，其已有无覆盖规则不变。原生 `adata.write_h5ad` 本身可能覆盖，因此示例先检查路径；这不是并发原子无覆盖保证，应使用独占的新输出目录。BAM/BAI 和厂商原生文件不因使用 AnnData/H5AD 而删除。BAM 路径保存在 `uns['sctidy']['fastq_workflow']['bam']`，STARsolo 验证生成的 BAI 路径也登记为 `bai`。

`X` / `layers['counts']` 为表达原始计数；STARsolo 后端的 `spliced`、`unspliced`、`ambiguous` 三层必需，并按同一双轴对齐。Cell Ranger 后端只有 `counts`，`uns['sctidy']['fastq_workflow']['velocity_layers']` 为 `False`。表达 counts 不要求等于 splice 层之和。QC 显式使用 `source='layer:counts'`；归一化写独立 `lognorm` 层，不覆盖 counts，不猜 species。下游变换沿用默认非变异语义；`.adata` 本身是可写原生引用，不提供额外不可变保证。

可执行示例见 [`notebooks/fastq_tiny_validation.ipynb`](../notebooks/fastq_tiny_validation.ipynb)：使用 bundled tiny 软件测试 FASTQ、显式 chemistry 和兼容参考，一次统一调用自动读入，然后完成 counts QC、过滤、lognorm、HVG/PCA、neighbors/UMAP/Leiden、marker 与实际 plotnine 绘制。显式保存直接写已有 AnnData，并做数值回读核对。输入 hash、唯一输出目录、临时 symlink 清理和逐阶段测量保留。统一调用的外部计算、BAM 检查和矩阵读取合并计为 `fastq_to_object_with_children_and_read`，不伪造其内部阶段时间或内存。该 tiny STAR 软件执行不代表真实科研数据或 Cell Ranger/Space Ranger 厂商流程验收；不同后端的合成合同测试也不代表真实厂商执行。以下说明只适用于其原范围。

真实厂商执行（2026-11-28，公开数据）：Cell Ranger 10.0.0 经 `fastq_to_object(backend='cellranger', chemistry='SC3Pv3', run=True)` 处理 10x PBMC 1k v3 公开 FASTQ（GRCh38-2024-A），得到 1,221 细胞 × 38,606 基因；读入的 AnnData 与 `scanpy.read_10x_h5` 独立读取同一输出逐值一致。这是公开数据上的厂商工具执行验证，不是科研数据验收。同一 FASTQ 经 `backend='starsolo'`（STAR 2.7.11b、samtools 1.21、同一 GRCh38-2024-A 参考自建索引、`starsolo_chemistry='10x_3prime_v3'`）真实执行：1,229 细胞 × 38,606 基因，counts/spliced/unspliced/ambiguous 四层与直接读取 Solo.out MTX 逐值一致，BAM/BAI 经 samtools 校验；与 Cell Ranger 共有 1,216 细胞（Jaccard 0.985），细胞总 UMI Spearman 0.984。两后端 barcode 原始约定不同（Cell Ranger `AAAC…-1`，STARsolo 无后缀）；ScTidy 读取 STARsolo 时在 obs 名中补 `-1`，`original_barcode` 保留各工具原值，因此两后端 obs 名可直接对齐。SAW 8.3.0 `saw count` 在 ScTidy 之外以相同参数真实执行一次（Stereo-seq 公开小鼠脑芯片 SS200000135TL_D1，`--skip-cellbin --no-bam`）；ScTidy 读取其 `tissue.gef` 与 geftools 导出的 GEM，在 bin 1 与 bin 50 得到完全一致的 AnnData（详见 [SPATIAL_WORKFLOW.md](SPATIAL_WORKFLOW.md#stereo-seq-boundary-saw-83-saw-count)）。`execute_stereoseq_workflow(run=True)` 本身仅由合成 `saw` 替身测试覆盖。

`fastq_workflow.py` 提供单样本 10x Gene Expression 编排：Cell Ranger `count` 生成 filtered matrix 与保留的 BAM，并读成仅含表达 counts 的原生 AnnData；`starsolo_workflow.py` 的 STARsolo 后端同时生成 Gene counts 与 Velocyto spliced/unspliced/ambiguous 矩阵。输出是 counts / velocity 输入数据，不是 velocity 模型；不执行 QC、归一化、整合/batch correction、moments 或 velocity model。保存 h5ad 需显式传 `output_h5ad`。

旧流程参考一个内部 Snakemake 流程（`sc_workflow.smk`、`rename_fastq4cellranger.py` 与 `sc_workflow.yaml`）。旧脚本针对 SRR 命名/单 lane，rename 脚本直接改名有源文件风险，部分 local 资源参数已过时。本实现只接受 `sample_Sn_Lnnn_R1/2_nnn.fastq[.gz]` 配对，不重命名、不拼接多样本。

此路线不承诺支持通用非 10x、多模态或多样本数据；plate、snRNA、5′ protocol、VDJ、ATAC 或 multiome 需另行验证。`run=False` 仅生成计划，不检查工具可执行性、不运行分析；`run=True` 会实际消耗计算资源。Cell Ranger 后端启动前只要求 `cellranger` 可用；STARsolo 后端要求 STAR、samtools（gzip FASTQ 另需 zcat）。不再需要 velocyto。Cell Ranger 不能通过 pip 安装；若 `cellranger` 不在 PATH，需要显式提供其可执行文件路径。

### 已删除的 velocyto/loom 接口与迁移

| 旧接口 | 新做法 |
| --- | --- |
| `fastq_to_object(..., backend='velocyto')`（旧默认） | `backend` 必须显式；需要 splice 层用 `backend='starsolo'`，只要表达 counts 用 `backend='cellranger'`。`'velocyto'` 抛 `ValueError`。 |
| `fastq_to_object(..., gtf=, repeat_mask=, velocyto=, samtools_threads=, samtools_memory_mb=)` | 参数已删除（仅服务 velocyto），传入即 `TypeError`。`samtools` 保留，仅用于 STARsolo BAM 校验/索引。 |
| `plan_cellranger_workflow` / `execute_cellranger_workflow` 的 velocyto `run10x` 步骤 | 只规划/执行 Cell Ranger count；同样删除上述 velocyto 参数；计划不再含 `gtf`、`repeat_mask`、`loom_dir`、`velocity_enabled`。 |
| `run_velocity_quantification(...)` | 已删除；用 `fastq_to_object(..., backend='starsolo')` 或 `starsolo_workflow.run_starsolo` 从 FASTQ 计数。 |
| `merge_cellranger_velocity(...)`、`read_cellranger_velocity(...)` | 已删除；已有 STARsolo 输出用 `starsolo_workflow.read_starsolo_velocity(run_dir, sample_id=...)`；已有 counts 与 splice 两个 AnnData 用 `velocity_analysis.prepare_velocity_input` 对齐。 |
| `fastq_to_h5ad(...)`（Cell Ranger + loom） | 保留为 `fastq_to_object` 的薄封装：必须显式 `backend` 与 `output_h5ad`，`run=True` 返回原生 AnnData（both 返回按 backend 的 dict）。 |

```python
from sctidy.fastq_workflow import fastq_to_object
plan = fastq_to_object("S1", "/data/S1_fastqs", "/refs/cellranger", "/results/count",
                       backend="cellranger")  # 默认 run=False：只生成 Cell Ranger count 计划
# result = fastq_to_object(..., backend="cellranger", run=True)  # 仅 counts，无 velocity 层
# include_introns 是 Cell Ranger 参数，不等价于 spliced + unspliced。
```

### Cell Ranger 匹配与输出约定

计划仅选取文件名 prefix 与 `sample_id` 完全相同的 FASTQ；其他格式错误的 FASTQ 会拒绝，其他可解析样本不会混入。lane/chunk 按 R1/R2 配对。bcl2fastq / `cellranger mkfastq` 输出的 index read（`_I1_` / `_I2_`，同一命名格式）被容忍：不参与配对，不传给 STARsolo；Cell Ranger / Space Ranger 仍按 `--fastqs` 目录和 `--sample` 自行处理（2026-11-28，由公开 10x FASTQ 目录暴露）。Cell Ranger 后端读取 filtered counts（H5 存在则唯一优先，损坏时报错不回退 MTX），仅保留 Gene Expression features（其他 feature type 警告后排除），obs 为 `sample_id:barcode` 并保留 `original_barcode`，var 保留 Cell Ranger feature 注释；`X` 与 `layer:counts` 记录为 Cell Ranger filtered gene-expression counts。默认不覆盖已有输出，临时文件通过硬链接原子创建目标。运行前拒绝已存在的 Cell Ranger run directory。

Cell Ranger 继续固定传 `--create-bam true`。原因：BAM 不再是 velocity 输入，但项目对可产 BAM 的厂商后端（Cell Ranger、Space Ranger、STARsolo）统一保留 BAM 作为原生产物（见 [FASTQ_RESOURCES.md](FASTQ_RESOURCES.md)），供 QC、重比对/基因型拆分等外部分析使用；ScTidy 本身不再读取 Cell Ranger BAM。改为不生成 BAM 属于跨后端策略变更，需要另行决定。

### 厂商子进程环境与日志清理（2026-11-29）

ScTidy 包装的厂商程序（Cell Ranger、Space Ranger、SAW 8.3、STARsolo 的 STAR 与 samtools）不再继承完整进程环境，启动时只传白名单变量，值原样传递：`PATH`、`HOME`、`USER`、`LOGNAME`、`SHELL`、`LANG`、`LANGUAGE`、`LC_*`、`TZ`、`TMPDIR`/`TMP`/`TEMP`、`LD_LIBRARY_PATH`，以及线程变量 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`NUMEXPR_NUM_THREADS`、`VECLIB_MAXIMUM_THREADS`、`BLIS_NUM_THREADS`；Cell Ranger / Space Ranger 另传 Martian 运行设置 `MRO_*`。白名单内名称若仍匹配凭据模式（KEY、TOKEN、SECRET、PASSW、CREDENTIAL、COOKIE、AUTH、SESSION、PRIVATE，不区分大小写）也会丢弃。线程设置保持原样：Cell Ranger 与 STARsolo 仍把上述 6 个线程变量固定为 1；Space Ranger 与 SAW 只透传调用方已有的线程变量。包装器只用本地 `--localcores/--localmem` 模式，不支持集群模式，因此不传调度器变量；`PYTHONPATH`、`LD_PRELOAD`、`MROFLAGS`、代理变量、conda 激活变量等均不传。`--version` / `count --help` 探测使用同一最小环境。依据：10x 启动器按自带 `env.json` 自行设置 `PATH`/`PYTHONPATH`/`LANG`/`LC_CTYPE` 等并取消 `PYTHONPATH`、`LD_PRELOAD`、`MROPATH`；SAW 8.3 启动器自行设置 `PYTHONPATH`、`LD_LIBRARY_PATH`、`LIBRARY_PATH`；本机 SAW 8.3.0、Space Ranger 4.1.0、Cell Ranger 10.0.0 及其自带 STAR/samtools 在最小环境下 `--version`/`count --help` 均正常返回（2026-11-29，只读探测，不代表完整计数运行）。

运行后清理（成功或失败都会执行，先于输出验证报错）：

- Cell Ranger / Space Ranger：Martian（本机观察到 v4.0.14）把一部分环境以 `<时间戳> [environ] NAME=value` 写入流水线目录顶层 `_log`，同一 `_log` 还打包在 `<sample_id>.mri.tgz` 中。两处的每条 `[environ]` 行保留时间戳、标签与 NAME，值替换为 `<redacted by ScTidy>`；`.mri.tgz` 只改写其中的 `_log` 成员，其余成员原样复制。本地真实运行的按名检查未在 `_jobinfo`、`_perf`、`_sitecheck` 等其他文件中发现环境转储。
- STARsolo：STAR `Log.out` 只记录命令行和参数，samtools 不写环境；仅做启动白名单，不做日志清理。
- 另外，日志中任何其他行若包含父进程凭据模式变量的完整值（长度 ≥ 8），该值也替换为同一占位符（纵深防御；值本身不记录、不返回）。改写为原子操作（同目录临时文件 + replace），保留文件权限，不删除任何行；符号链接日志拒绝改写。

运行记录：返回的 plan 增加 `log_redaction`，为逐文件记录列表，每项含 `path`、`exists`、`environ_lines`、`secret_value_lines`、`redacted_lines`（压缩包另有被改写的 `members`），只记录路径和计数，不记录任何值。`run_cellranger_workflow` / `execute_cellranger_workflow` 的返回值带有该字段；失败时报错信息给出被清理的行数。

## 分阶段上游接口（10x GEX）

`run_cellranger_workflow` 单独规划/运行 Cell Ranger count；`plan_cellranger_workflow` / `execute_cellranger_workflow` 是等价的规划 + 规范重建执行接口（同样仅 count）。默认均为 `run=False`；dry-run 不写文件、不启动子进程，也不检查工具是否可执行。显式 `run=True` 才会启动外部计算。

```python
from sctidy.fastq_workflow import run_cellranger_workflow
sample_id = "S1"
fastq_dir = "/data/S1_fastqs"
transcriptome = "/refs/cellranger"
output_dir = "/results/count"
count_plan = run_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir)
# 检查计划后显式执行：
# count_result = run_cellranger_workflow(sample_id, fastq_dir, transcriptome, output_dir, run=True)
```

Cell Ranger 生成的 filtered H5 已包含表达矩阵、barcode 与 feature 注释；读取优先使用它，不需另行导出 MTX 或 `meta.tsv.gz`。Cell Ranger 原生产物（包括它自己生成的 MTX 与 BAM）不会删除。`matrix_path` 优先指向 H5（计划阶段为期望路径），另有 `bam`、`matrix_h5`、`matrix_dir`、`steps` 与 `tools`。

已有 STARsolo 输出时，直接读取 counts 与三层 splice 矩阵：

```python
from sctidy.starsolo_workflow import read_starsolo_velocity
obj = read_starsolo_velocity("/results/solo/S1", sample_id="S1")  # 只读，不运行外部工具
adata = obj.adata  # layers: counts, spliced, unspliced, ambiguous
```

### 历史验证边界

已删除的 Cell Ranger + velocyto loom 路线曾有合成测试 `53 passed`，该记录只适用于已删除的旧范围，不代表当前接口。外部工具仅 mock，无真实 FASTQ。


## 资源自动解析与手动上限

共享 API `fastq_resources.resolve_fastq_resources(...)` 返回 JSON 可序列化命名 dict；Cell Ranger、STARsolo、Space Ranger（Visium/Visium HD）与 SAW（Stereo-seq）计划均通过 `resources` 提供该政策，顶层 `max_concurrent_samples=1` 供调用方队列读取。没有后台线程池，也不能阻止多个独立进程同时运行；调用方必须串行提交重型 FASTQ 样本。32 GB 机器默认绝不建议两个重型任务并发。

所有这里的 GB 按 1024³ bytes（GiB），samtools MB 按 1024² bytes（MiB）计算；不是每核内存。`memory_gb=None` 自动读取物理内存（不是当前空闲内存）：Linux 优先 `/proc/meminfo`，Darwin 使用系统 `sysctl`，Windows 使用标准库 ctypes 的 GlobalMemoryStatusEx；读取失败明确报错，不回退到假定 64GB。`total_memory_gb` 可注入测试/计划用物理容量，不探测真实机器。

实测：32 GB 内存是 FASTQ 上游的实际最低配置。自动模式按检测到的物理容量（GiB）分两档，两档统一预留 8 GiB：

| 检测物理容量 GiB | 档位标签（`tier`） | 任务预算 `memory_gb` | 默认 `n_jobs` |
| --- | --- | --- | --- |
| < 28 | 无；`ValueError` | — | — |
| 28 – < 56 | `'32 GB class'` | min(floor(总容量 − 8), 24) | 4 |
| ≥ 56 | `'64 GB class (auto ceiling)'` | min(floor(总容量 − 8), 56) | 8 |

常量：`MIN_FASTQ_TOTAL_MEMORY_GB=28.0`、`FASTQ_TIER_64_MIN_GB=56.0`、`FASTQ_TIER_BUDGET_CAP_GB={32: 24, 64: 56}`、`MIN_FASTQ_MEMORY_BUDGET_GB=20`。例：29.5 → 21 GiB/`n_jobs=4`；31.3 → 23；48 → 24（档位封顶）；62.5 → 54/`n_jobs=8`；256 → 56/`n_jobs=8`（档位封顶）。28 GiB 下限允许标称 32 GB 机器报告略小于 32 GiB。低于 28 GiB 时报错，信息给出检测到的 GiB，并建议：在更大机器/服务器上运行上游再导入计数矩阵，检测有误时传 `total_memory_gb`，或在 cgroup/调度器限制内显式传 `memory_gb`（≥ 20）。16 GB 个人电脑应在别处运行上游，只在本机导入矩阵。WSL2：Linux 虚拟机必须看到至少 28 GiB；WSL2 默认只分配主机内存的一部分，32 GB Windows 主机因此不适合。预算或默认 `n_jobs` 被档位上限截断时，`reason` 注明（例如 "Auto budget capped at the 64 GB tier; set memory_gb/n_jobs explicitly to use more."）。`n_jobs=None` 时默认值取分档值（manual 模式为 2）与本进程可用 CPU 数（`os.sched_getaffinity(0)`，否则 `os.cpu_count()`，均不可得时用分档值）的较小者；返回 dict 记录 `available_cpus`，触发上限时 `reason` 注明。显式 `n_jobs` 保持不变；返回 dict 与计划均以 `n_jobs` 记录。

显式 `memory_gb=20` 触发 manual 模式，原样给整数 vendor 参数 `--localmem 20`；正有限小数向下取整，绝不超过用户上限。manual 模式要求 `memory_gb >= 20`（低于即 `ValueError`，提示同上，不探测主机），没有上限（如 `memory_gb=112, n_jobs=16` 原样使用）。手动模式不读取物理内存，不被 `total_memory_gb` 覆盖；`total_memory_gb=None` 表示未知，预留为 0，因为用户提供的是任务上限而非机器容量。显式参数如 n_jobs=2、memory_gb=64、bam_sort_memory_gb=4 不被重写。

自动与手动模式都必须生成 BAM；ScTidy 已删除 `create_bam` Python 参数，旧关键字调用直接 `TypeError`，无兼容开关。Cell Ranger / Space Ranger 固定传递厂商 `--create-bam true`；STARsolo 固定 `--outSAMtype BAM SortedByCoordinate`，执行 samtools quickcheck、index 和 idxstats。计划中的 `create_bam=True` 只是固定输出描述，不能控制执行；修改计划也不能绕过规范重建。资源不足明确拒绝，不通过跳过 BAM 降低预算。`run_cellranger_workflow`、`plan_cellranger_workflow` / `execute_cellranger_workflow`、统一单细胞入口与 `backend='cellranger'` 均只运行 count；STARsolo 仍生成 Gene/Velocyto 矩阵，不因资源模式改变目标。SAW 8.3 默认 `no_bam=False` 保留 annotated BAM（执行后检查 `outs/bam/annotated_bam/*.bam` 存在，不解析），`no_bam=True` 是显式的 SAW 专用存储豁免，并记录为 `resources['create_bam']=False`。空间 mock 测试只验证软件合同，不代表真实 Space Ranger/SAW 验证。

`resolve_fastq_resources` 已删除原仅服务 velocyto 步骤的 `samtools_threads` / `samtools_memory_mb` 参数与返回字段，传入即 `TypeError`；FASTQ 入口同样不接受这两个参数。STARsolo 排序默认 min(4, 预算/4) GB，单排序线程，显式值须不超过预算一半。参考预算检查另行计入已知 `Genome+SA+SAindex` 文件总大小、必需的 BAM 排序预算以及 2GB 最低运行工作区；达到任务预算即拒绝。Cell Ranger 仅检查 transcriptome/star 下可见的这三个文件；缺失/其他参考结构的未知开销不能推断。文件大小只是下限，索引/解压/计数的实际 RSS 可能更高。政策不是 cgroup/硬 RSS 保证，也不能保证厂商要求满足；大参考应按厂商要求改用更大主机，而不是静默超配。不会安装工具、重建索引、自动保存或自动检测 FASTQ assay/chemistry。

```python
from sctidy.fastq_resources import resolve_fastq_resources
resources = resolve_fastq_resources(total_memory_gb=32)  # auto: 24 GiB, n_jobs=4, 1 sample, mandatory BAM
manual = resolve_fastq_resources(memory_gb=20, n_jobs=2)  # no host memory probe; mandatory BAM
# Space Ranger: plan_visium_workflow(..., total_memory_gb=32) -> --localcores 4 --localmem 24 on a host with >=4 CPUs
# SAW 8.3: plan_stereoseq_workflow(..., memory_gb=160, n_jobs=20) -> --threads-num=20 --memory=160
#   (--memory is SAW's Snakemake mem_gb pool; >= 70 required, so auto tiers are refused)
# Splice counts come from the STARsolo backend; check reference and actual peak RSS.
# plan = fastq_to_object(..., backend='starsolo', total_memory_gb=32)
```

## STARsolo 与统一 backend 契约

`fastq_to_object` 的 `backend` 无默认值，必须显式为 `'cellranger'`、`'starsolo'` 或 `'both'`。单 backend 执行返回 ScTidyObject；both 先 Cell Ranger 后 STARsolo 顺序执行并返回 `{'cellranger': ScTidyObject, 'starsolo': ScTidyObject}`，不跨 backend 混合 counts 或 splice（只有 STARsolo 对象含 splice 层）。both 使用 `output_dir/cellranger/sample` 和 `output_dir/starsolo/sample`；单 backend 使用 `output_dir/sample`。所有输入、工具、run directory 和显式保存路径均在任何计算前预检。第二路线失败会明确报错，保留第一路线原生产物和已显式保存的对象，不声称事务回滚。

默认 `run=False` 不写文件、不运行子进程、不要求安装工具。STARsolo 成功产生坐标排序 BAM 后，工作流用顶层 `samtools`（默认 `samtools`）执行 `quickcheck`、`index -@ N -b BAM BAM.bai` 和 `idxstats` 验证；BAI 固定为 `Aligned.sortedByCoord.out.bam.bai`，失败会报错并保留 BAM。索引额外线程按核心预算为 `max(0, n_jobs-1)`。`read_starsolo_velocity` 只读已有结果，不创建索引；历史 BAM 缺少 BAI 时仍可导入。STARsolo 必须显式提供 `starsolo_genome_dir`（不是 Cell Ranger transcriptome，绝不自动推断兼容）、未压缩 `.txt` `starsolo_whitelist`，以及 `starsolo_chemistry='10x_3prime_v2'` 或 `'10x_3prime_v3'`。未知 chemistry 不猜测；5prime 未验证，拒绝。`starsolo_strand` 显式为 Forward（默认）、Reverse 或 Unstranded。STAR 可用 `star` 指定路径；需要支持 Velocyto/EmptyDrops_CR 的现代 STAR，推荐正式 2.7.11b，不使用 Cell Ranger 附带的旧 2.7.2a。STAR genome index 必须与执行的 STAR binary 版本兼容；例如 Cell Ranger 生成的旧 index（versionGenome 2.7.1a）可能被 STAR 2.7.11b 拒绝。工作流不自动重建或修改任何参考索引，须由用户提供兼容索引。

```python
from sctidy.fastq_workflow import fastq_to_object
sample_id = "S1"
fastq_dir = "/data/S1_fastqs"
transcriptome = None  # STARsolo 不访问 Cell Ranger 参考
output_dir = "/results/solo"
starsolo_genome_dir = "/refs/STAR-2.7.11b-index"
starsolo_whitelist = "/refs/3M-february-2018.txt"
starsolo_chemistry = "10x_3prime_v3"  # 必须由实验信息确认，非自动猜测
plan = fastq_to_object(sample_id, fastq_dir, transcriptome, output_dir,
    backend='starsolo', starsolo_genome_dir=starsolo_genome_dir,
    starsolo_whitelist=starsolo_whitelist,
    starsolo_chemistry=starsolo_chemistry, run=False)
plan
# 检查计划后以相同参数显式 run=True 执行；只有 output_h5ad 才保存。

transcriptome = "/refs/cellranger"
plan_both = fastq_to_object(sample_id, fastq_dir, transcriptome, "/results/both",
    backend='both', starsolo_genome_dir=starsolo_genome_dir,
    starsolo_whitelist=starsolo_whitelist, starsolo_chemistry=starsolo_chemistry,
    output_h5ad={'cellranger': '/results/cr.h5ad', 'starsolo': '/results/solo.h5ad'},
    run=False)
# run=True 返回 results；results['cellranger'].adata（仅 counts）与 results['starsolo'].adata 独立。
```

both 的 output_h5ad 必须是恰有两个 backend 键的 mapping（或不保存）；两路径不可相同、不可覆盖。单 backend 可传路径。父目录必须已存在。新模块公开 `plan_starsolo_workflow`、`run_starsolo`（默认仅计划）和 `read_starsolo_velocity`（仅读取，不运行外部工具；可显式保存，overwrite=False）。

STAR 使用 R2 在前/R1 在后、按 lane/chunk 配对的逗号列表；只允许一致 plain 或 gzip，去除压缩后缀后重复 slot 拒绝。CB 16、UMI v2=10/v3=12、barcode read length 0，Gene+Velocyto、EmptyDrops_CR、坐标排序 BAM、NoSharedMemory。索引须已有 Genome/SA/SAindex/genomeParameters.txt，不建索引。资源按上述共享解析器决定；启用 BAM 时排序为单线程，不超过预算一半。索引主文件大小加排序内存和工作区达到预算会保守拒绝；文件大小不是 RSS，这些参数不是总 RAM 硬限制。子进程 shell=False、流式日志、局部数值库线程 1，环境为上文白名单最小环境（STAR `Log.out` 无环境转储，不做日志清理）。

读取以 `Solo.out/Gene/filtered` counts 的细胞和 feature ID 为权威，优先从存在的 `Solo.out/Velocyto/filtered` 三个必需层 spliced/unspliced/ambiguous 按双轴 ID 子集重排；只有整个 filtered 目录不存在才使用 `Solo.out/Velocyto/raw`。filtered 存在但损坏、缺文件或缺目标 ID 会报错，不回退 raw。执行后的输出验证使用相同选择策略，不要求未使用的 raw 存在。支持 gzip MTX/侧表与 2/3 列 features，始终稀疏；严格检查目标 ID，不按 symbol、不剥 barcode/Ensembl 后缀、不造零层，重复 symbol 保留。X/counts 是 Gene counts，不要求等于 splice 层之和。保留原 barcode、sample:barcode obs 与 gene_ids/gene_symbols var；obs 名按 Cell Ranger 约定补 GEM 后缀：STARsolo 原样写出的无后缀 barcode 在 obs 名中追加 `-1`（已有 `-数字` 后缀的不改），`original_barcode` 保留 STARsolo 原值（与 BAM CB 标签一致），追加数记入 provenance `obs_barcode_suffix_added_cells`，因此 `backend='both'` 两个对象可直接按 obs 名对齐。全部 source 注册 counts，splice counting_definition 按实际 filtered/raw scope 描述。

provenance 的 `velocity_matrix_scope` 为 `filtered` 或 `raw`；`extra_velocity_cell_count` / `extra_velocity_gene_count` 是所选源中超出 Gene/filtered 目标 ID 的数量，不保存庞大的 extra barcode/feature 字符串列表。版本读取 STAR Log.out 开头可辨识的 `STAR version=...`（或冒号）格式，缺失为 unknown；不额外调用 --version。独立 reader 不从 UMI 长度猜测协议，`protocol='unknown'`；可辨识时仅记录 `observed_umi_length`。统一入口执行时会登记用户显式提供的 starsolo_chemistry。命令/参考/协议/路径/定义保存在 uns['sctidy']['fastq_workflow']，不生成 velocity 模型。

通过统一入口实际运行 STAR 2.7.11b 的验证：使用 tinygex L001230610 FASTQ reads 与独立兼容 tiny reference 成功完成 STARsolo，得到 1088 cells、273 genes 和 195606 条 BAM records；约 103 秒，child RSS 峰值 720360 KiB。输出 h5ad 保存并读回后逐层一致，原 FASTQ hash 不变。该内存数据仅对应 tiny reference，不用于预测人类参考的内存需求。

