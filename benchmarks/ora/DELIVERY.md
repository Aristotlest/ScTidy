# ORA 本批交付记录

> 历史记录（2026-11-19，clusterProfiler 4.14.6 / OrgDb·GO.db 3.20）。2026-11-27 起 ORA 复刻 clusterProfiler 4.22 / enrichit 0.2.7，GO 快照为 `annotations/go_3.24.sqlite`，见 README.md 与 docs/OVERREPRESENTATION.md。

已完成 marker 表入口、实时 KEGG、离线 GOALL 3.20、Wang simplify，以及有界 R 对照。
本记录只描述当前批次；未做全仓测试、安装依赖、提交或推送。
指定 7 个 validation 历史快照已按授权撤回；不纳入变更清单。
`add_enrichment_gene_symbols` 实现未改，原本地集合内核只改公开名称为 `enrich_gene_sets`。

## GO 来源与包体积

选择方案 (a)：org.Hs.eg.db / org.Mm.eg.db / GO.db 均为 3.20.0，包含 GOALL 祖先传播；
跨证据码去重而不筛证据码。Wang 使用 GOSemSim 2.32.0 导出的原始有序关系图，祖先数量来自 GO.db。
运行时只读 Python SQLite，不依赖 R，不联网获取 GO。源版本和 SHA256 在 SQLite metadata 表中。
选择理由是与本机 R 参考数据库语义对齐，且压缩后体积可控。
GO SQLite 为 **25,370,624 字节**；单个标准 ZIP_DEFLATED wheel 数据成员为 **13,491,811 字节**。
后者是单文件压缩实测，未构建完整 wheel，不冒称完整 wheel 大小差。
源码新增量即使不压缩也小于 80 MB 限制；fixture 实际文件总和为 **410,646 字节**。

## 同时段 R 对照

R：2026-11-19 11:19:35–11:21:41 UTC；Python：11:20:16–11:20:46 UTC。
独立下载的 hsa/mmu KEGG term–ENTREZID 配对集合对称差均为 0。
以下 term 集合以 (cluster, ID) 为键；简化前后分别比较。

| 项目 | 交集 | 仅 R | 仅 Python | p 最大相对差 | p.adjust 最大相对差 | qvalue 最大相对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hsa_go_all | 1340 | 0 | 0 | 8.457e-13 | 6.981e-14 | 7.11e-13 |
| hsa_go_significant | 664 | 0 | 0 | 8.457e-13 | 6.981e-14 | 7.11e-13 |
| hsa_go_simplified | 204 | 0 | 0 | 7.626e-14 | 6.981e-14 | 7.531e-14 |
| hsa_kegg_all | 108 | 0 | 0 | 1.043e-14 | 8.877e-15 | 6.357e-14 |
| hsa_kegg_significant | 44 | 0 | 0 | 1.043e-14 | 7.52e-15 | 6.357e-14 |
| mmu_kegg_all | 108 | 0 | 0 | 9.378e-15 | 9.714e-15 | 8.283e-15 |
| mmu_kegg_significant | 49 | 0 | 0 | 9.378e-15 | 9.714e-15 | 8.283e-15 |

所有比较项的 Count、GeneRatio、BgRatio、Description 及 geneID 成员集合均一致，qvalue NA 位置无差异。
显著 hsa KEGG 44、mmu KEGG 49、hsa GO BP 664；GO simplify 后均为 204 条。
完整每项绝对/相对误差记录在本地 `comparison.json`（含 KEGG 派生数据，不随仓库发布）。

## 验证命令及真实结果

改前命令（统一线程环境，指定 sctidy Python -B）：
`-m pytest tests/test_overrepresentation.py -q`：退出码 0，7 passed，11 subtests passed，14 warnings。
最终限定命令：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CONDA_NO_PLUGINS=true \
python -B -m pytest \
  tests/test_overrepresentation*.py tests/test_enrichment_gene_symbols.py \
  tests/test_wheel_packaging.py -q \
  -o 'markers=network: live KEGG REST integration'
```

最终退出码 **0**：**73 passed、0 failed、11 subtests passed、14 warnings，47.20 秒**。
两项 hsa/mmu KEGG network 测试实际运行。warnings 全部为上游 Matplotlib/Pyparsing 弃用提示。
网络 marker 通过本命令配置覆盖注册，遵循最后要求，pyproject 仅新增模块/数据条目。
包装测试为静态模块登记检查；另已检查 GO 数据登记与 pyproject 无其他语义改动。
R oracle、Python live、快照构建均真实完成；没有重跑这些已完成的长任务。

## 与 R 仍不同的点

- SYMBOL 映射复用原 human 3.23.1 / mouse 3.23.0 快照，R oracle 用 3.20.0；未覆盖基因可能不同。
- KEGG 随时间更新，进程内缓存而非持续刷新；静态 category/subcategory 仅为 4.14.6 展示标签。
- SciPy 与 R 浮点算法、pandas 行索引及部分输入校验/警告不同；不声称逐位 parity。
- qvalue 的 pi0/q 算法与常见失败一致；不计算无用的 lfdr 密度/样条，不保证额外病态平滑失败一致。
- 显式 universe 保留 R 的注释 query 分母行为；n>N 时 Python 清楚报错，不传播 R 的未定义概率。
- 不复刻 R 非默认全局选项 enrichment_force_universe=TRUE；仅合成验证，未使用真实科研数据。

## 文件清单与 diff

下表基于开工隔离备份逐文件文本比较，不使用 git 查询；二进制按实际字节列出。
本报告自身也是新增文件；完整最终数量由交付消息记录。

| 路径 | 文本 + / − 或二进制大小 |
| --- | ---: |
| `_ora_data.py` | +96 / −0 |
| `_ora_go.py` | +63 / −0 |
| `_ora_kegg_categories.py` | +580 / −0 |
| `_ora_stats.py` | +69 / −0 |
| `annotations/go_3.20.sqlite` | 25,370,624 bytes |
| `benchmarks/ora/README.md` | +106 / −0 |
| `benchmarks/ora/build_go_snapshot.py` | +16 / −0 |
| `benchmarks/ora/compare.py` | +50 / −0 |
| `benchmarks/ora/comparison.json` | +238 / −0 |
| `benchmarks/ora/export_reference_data.R` | +17 / −0 |
| `benchmarks/ora/fixture/hsa_go_all.tsv.gz` | 69,168 bytes |
| `benchmarks/ora/fixture/hsa_go_significant.tsv.gz` | 37,162 bytes |
| `benchmarks/ora/fixture/hsa_go_simplified.tsv.gz` | 13,781 bytes |
| `benchmarks/ora/fixture/hsa_kegg_all.tsv.gz` | 8,423 bytes |
| `benchmarks/ora/fixture/hsa_kegg_membership.tsv.gz` | 121,140 bytes |
| `benchmarks/ora/fixture/hsa_kegg_names.tsv.gz` | 4,625 bytes |
| `benchmarks/ora/fixture/hsa_kegg_significant.tsv.gz` | 4,050 bytes |
| `benchmarks/ora/fixture/mmu_kegg_all.tsv.gz` | 8,836 bytes |
| `benchmarks/ora/fixture/mmu_kegg_membership.tsv.gz` | 130,689 bytes |
| `benchmarks/ora/fixture/mmu_kegg_names.tsv.gz` | 4,563 bytes |
| `benchmarks/ora/fixture/mmu_kegg_significant.tsv.gz` | 4,700 bytes |
| `benchmarks/ora/fixture/qvalues.tsv.gz` | 123 bytes |
| `benchmarks/ora/fixture/versions.txt` | +9 / −0 |
| `benchmarks/ora/fixture/wang.tsv.gz` | 3,196 bytes |
| `benchmarks/ora/markers.tsv` | +81 / −0 |
| `benchmarks/ora/run_oracle.R` | +47 / −0 |
| `benchmarks/ora/run_python.py` | +34 / −0 |
| `docs/API_PARAMETER_DECISIONS.md` | +1 / −1 |
| `docs/API_REFERENCE.md` | +1 / −1 |
| `docs/DEVELOPMENT_GUIDE.md` | +2 / −2 |
| `docs/OVERREPRESENTATION.md` | +102 / −5 |
| `docs/PYTHON_R_API_INVENTORY.md` | +3 / −2 |
| `docs/REGULON_ANNOTATION.md` | +1 / −1 |
| `docs/api_manifest.json` | +66 / −4 |
| `gene_annotation_db.py` | +88 / −0 |
| `overrepresentation.py` | +106 / −2 |
| `pyproject.toml` | +3 / −2 |
| `requirements/ora.txt` | +3 / −1 |
| `sc_regulon_annotation.py` | +2 / −2 |
| `tests/test_enrichment_gene_symbols.py` | +1 / −1 |
| `tests/test_overrepresentation.py` | +18 / −18 |
| `tests/test_overrepresentation_clusterprofiler.py` | +136 / −0 |
| `tests/test_overrepresentation_oracle.py` | +66 / −0 |

| `benchmarks/ora/DELIVERY.md` | 新增，本报告 |

## 执行身份与证据限制

实际执行端 Codex，单 writer，无子任务派发；交付时停止写入。
会话审计 01a1f37c-b568-7853-a4fc-995033971776 的请求模型为 `gpt-6.1-sol`，
session metadata 的 model_provider 标识为 `qiuqiu`。这是请求/路由标识证据，不能据此声称底层服务商。
当前可读本次审计未给出实际请求 host、底层 provider、上游返回模型或回退链，故这些身份项无法核验；
不把系统角色声明、配置默认值或模型自称当作实际返回证据。
本次为实现端自检与数值 oracle 对照，不冒称另一主控的独立验收。
