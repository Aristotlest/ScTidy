# Offline SQLite Gene Annotation

公开低层转换现为 `convert_gene_ids`；同物种默认行为不变，显式 MGI 人鼠转换与本地构建器见 [GENE_HOMOLOGY.md](GENE_HOMOLOGY.md)。高层 feature annotation 始终使用 `target_species=None`，不转换 QC 物种。

日常分析入口是 [annotate_sc_features](SC_FEATURE_ANNOTATION.md)：调用时只传 `species`，自动按 species 使用模块目录下的内部数据库；不要传数据库路径。低层 `build_gene_annotation_db(source_path, db_path, ...)` 是未来随软件/数据 release 定期维护数据库的开发者工具，建库时允许指定本地源与目标路径；`convert_gene_ids(..., db_path=...)` 的显式路径仅用于维护、开发和合成测试，不属于高层分析 API。当前尚未打包，未来打包后再迁移到 package resources。

无在线更新、cron 或自动下载。当前数据库是 OrgDb release snapshot，不保证与生成 counts 的参考版本一致。支持 Entrez、Ensembl、canonical SYMBOL，不做任意 ID 转换或 alias 扩展；候选不会合并 counts 行。高层只接受 hsa/human、mmu/mouse，缺少内部数据库明确报错，不 fallback。

## Synthetic, executable OrgDb-shaped example

```python
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from sctidy.object_io import create_sc_object
from sctidy.sc_features import annotate_sc_features
from sctidy.gene_annotation_db import build_gene_annotation_db, convert_gene_ids

with TemporaryDirectory() as directory:
    source = Path(directory) / 'fixture.sqlite'
    db = Path(directory) / 'index.sqlite'
    with sqlite3.connect(source) as c:
        c.executescript('''CREATE TABLE metadata(name TEXT,value TEXT);
        CREATE TABLE genes(_id INTEGER,gene_id TEXT);
        CREATE TABLE gene_info(_id INTEGER,gene_name TEXT,symbol TEXT);
        CREATE TABLE ensembl(_id INTEGER,ensembl_id TEXT);''')
        c.executemany('INSERT INTO metadata VALUES (?,?)', [('TAXID','9606'),('DBSCHEMA','HUMAN_DB')])
        c.executemany('INSERT INTO genes VALUES (?,?)', [(1,'101'),(2,'102')])
        c.executemany('INSERT INTO gene_info VALUES (?,?,?)', [(1,'Demo','DEMO'),(2,'Mito','MT-DEMO')])
        c.executemany('INSERT INTO ensembl VALUES (?,?)', [(1,'ENSG000001'),(2,'ENSG000002')])
    build_gene_annotation_db(source, db, species='human', source_version='fixture-1')
    print(convert_gene_ids(['ENSG000001','101','DEMO','missing'], db_path=db, species='human'))
    import pandas as pd
    counts = pd.DataFrame([[2, 1]], index=['cell1'], columns=['ENSG000001','ENSG000002'])
    obj = create_sc_object(counts)
    obj = annotate_sc_features(obj, species='human')
    print(obj.features[['gene_symbol','gene_label','qc_mt']])
```

## Build from locally available OrgDb SQLite

Normal use does not require running the builder. The delivered independent databases are `annotations/hsa.sqlite` and `annotations/mmu.sqlite`. Copy either database to a machine where it is needed; neither R nor the original OrgDb package or source files are required there. Provenance records the source path, which need not exist on the destination machine.

To rebuild, an OrgDb SQLite source is needed locally. The target parent directory must already exist. The following source paths are from the build machine and are only an example; build once, never once per sample:

### Current database source

The active databases at `annotations/hsa.sqlite` and `annotations/mmu.sqlite` were built on 2026-11-27 from `org.Hs.eg.db` 3.24.6 and `org.Mm.eg.db` 3.24.6 (Bioconductor 3.24), the OrgDb release used by the R 4.6.2 oracle environment, so Python symbol mapping and the R oracles read the same annotation release. The OrgDb SQLite files were copied into `annotations/releases/20261127-bioc324/` and converted with `build_gene_annotation_db`; every mapping pair (ENTREZID, ENSEMBL, SYMBOL) matches the source (`all_mapping_pairs_match: true` for both species). The source metadata reports `EGSOURCEDATE` and `ENSOURCEDATE` 2026-Oct22. Mitochondrial symbols keep their prefix (human `MT-` 37 symbols, Entrez 4512 = `MT-CO1`; mouse `mt-` 37). The update report with source and database hashes is `annotations/current-release.json` (copy in the release directory); the previous 3.23 databases and their record are kept there as `*.previous.sqlite` and `previous-current-release.json`.

Compared with the previous 3.23.1/3.23.0 snapshot, human Ensembl pairs drop from 47,792 to 38,549 (9,383 removed, 140 added; 3,134 of the removed IDs remain with another symbol) and the human symbols reachable from an Ensembl ID from 39,386 to 38,517; mouse Ensembl pairs change by 892 removed and 136 added. Entrez and symbol pairs change by a few hundred per species. These are upstream OrgDb changes.

### Why the shipped databases are not the 3.20.0 baseline

The R oracles run in the R 4.6.2 / Bioconductor 3.24 environment, whose OrgDb release is the shipped snapshot. The legacy R environment (Bioconductor 3.20) is kept unchanged and is no longer an oracle. Its OrgDb 3.20.0 sources were also rejected as a snapshot on 2026-11-26: there, mitochondrial genes have symbols without the `MT-`/`mt-` prefix (Entrez 4512 is `COX1` rather than `MT-CO1`; human `MT-` symbols drop from 37 to 0, mouse `mt-` from 37 to 2), and the `qc_mt` flag of [annotate_sc_features](SC_FEATURE_ANNOTATION.md), which matches `^MT-`/`^mt-` on the annotated symbol, would silently give `pct_mt` close to 0.

### Old environment source (3.20.0 reproduction only)

The legacy R environment remains unchanged at R 4.4.3, Bioconductor 3.20, with OrgDb 3.20 packages. Its old source provenance is OrgDb package version 3.20.0; metadata TAXID 9606/10090, schema HUMAN_DB/MOUSE_DB, EGSOURCEDATE 2024-Sep20 and ENSOURCEDATE 2024-May14. The example below documents how to reproduce the old 3.20.0 databases from that environment; it did not create the current databases and is not the recommended procedure for rebuilding the current release. Its output paths match the active paths, so the default `overwrite=False` will reject the existing files; explicitly enabling overwrite would replace the current databases with the old snapshot.

```text
from pathlib import Path
from sctidy.gene_annotation_db import build_gene_annotation_db

Path("annotations").mkdir(exist_ok=True)
build_gene_annotation_db('<R library>/org.Hs.eg.db/extdata/org.Hs.eg.sqlite', 'annotations/hsa.sqlite', species='human', source_version='3.20.0')
build_gene_annotation_db('<R library>/org.Mm.eg.db/extdata/org.Mm.eg.sqlite', 'annotations/mmu.sqlite', species='mouse', source_version='3.20.0')
```

日常调用不指定路径：`annotate_sc_features(obj, species='human', strip_ensembl_version=True)`。源代码目录中的内部库随软件/数据 release 更新；不自动联网更新。

`convert_gene_ids` returns native DataFrame with `gene_symbol`, preserves repeated queries/candidates and returns NA for misses. Auto checks canonical symbol first, then species-specific Ensembl prefix and numeric Entrez; it does not guess aliases. Explicit `from_type` is available. Version stripping is Ensembl-only, species-scoped, and union-preserves normalization collisions. Exact lookup remains default. Indexed exact/normalized ID columns and parameterized bounded IN batches avoid repeated full-table scans. The reported 44.46 MiB/25.35 MiB sizes and 0.732 s/0.687 s median times for three 30,000-ID queries are measurements of the old OrgDb 3.20.0 snapshot only, not the current databases. Timings measure database lookup only, not object copying, and are not a general performance guarantee. Source is opened read-only; output is an independent minimal mapping database. `annotate_sc_features` records provenance in the existing feature annotation registry and does not store query results or alter feature IDs/counts. 高层注释只使用内部 SQLite；低层显式路径只供维护和测试。

## `map_gene_ids`：SYMBOL / ENSEMBL / ENTREZID / UNIPROT 互转

```python
from sctidy.gene_annotation_db import map_gene_ids

m = map_gene_ids(['TP53', 'EGFR'], from_type='SYMBOL', to_type='UNIPROT', species='human')
```

- 所有方向都经 Entrez GeneID 中转：SYMBOL/ENSEMBL/ENTREZID 来自 OrgDb 3.24.6 快照；UNIPROT 只用 reviewed（UniProtKB/Swiss-Prot）条目，取自 UniProt release 2026_04 官方 `by_organism/*_idmapping_selected.tab.gz`。源文件、URL、Last-Modified 与 sha256 记录在 `annotations/uniprot_idmapping.sources.json`，本地副本在 `annotations/releases/20261201-uniprot-2026_04/`（不入库）。两个来源版本不同，少数 UniProt GeneID 不在 OrgDb 中（human 0、mouse 2），其统计写在快照 metadata `uniprot_stats`。
- 精确、大小写敏感查找；SYMBOL 只认官方符号，不扩展 alias。ENSEMBL 输入总是先去掉末尾 `.版本号` 再查，`from_id` 保留原样。
- 输出长表 `from_id`、`to_id`，保持输入顺序与输入重复；一对多每个目标一行。未映射的 ID 保留一行、`to_id` 缺失，并给一条汇总 `UserWarning`（`bitr` 则直接丢弃）。
- 多对多控制：中转后在函数内对每个输入 ID 的目标去重，中间经过多少个 Entrez 都不会让行数相乘；输出行数不超过"输入 ID 数 × 各自不同目标数"。

合并到其他表时避免多对多膨胀：

```python
# 输入列表有重复 ID 时去掉重复对
m = m.drop_duplicates(['from_id', 'to_id'])
# 先把一对多折叠为一格（与 ORA genes 列同一 "/" 惯例），合并就是严格多对一
collapsed = (m.dropna(subset=['to_id']).groupby('from_id', sort=False)['to_id']
              .agg('/'.join).rename('uniprot').reset_index())
table = de_table.merge(collapsed, left_on='gene', right_on='from_id', how='left',
                       validate='many_to_one')   # 意外多对多会直接报错
```

只有数据库带 `xref` 表（`metadata.xref_schema_version = '1'`）时可用；UNIPROT 方向还需建库时传入 `uniprot_path`、`uniprot_reviewed_path`、`uniprot_version`，否则报错并给出重建提示。
