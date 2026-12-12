# Official native table import and selection provenance

The new `communication/_cellchat_native.py` adapts the bounded standard Wilcoxon branch of
`identifyOverExpressedGenes`, native-complex `identifyOverExpressedInteractions`,
`subsetData`, `extractGene` and `extractGeneSubset` from CellChat (Suoqin Jin and
contributors), https://github.com/jinworks/CellChat, installed package **2.2.0**,
RemoteSha **623f48f7bb0ddf3b317055d1581150fcc5fad4e3**, GPL-3.

Exact upstream source files `db-selection-utilities.R`, `db-selection-database.R`
and `db-selection-modeling.R` are source-availability material, not runtime code.
They were downloaded at the declared installed commit and parsed without executing
them; selected function bodies were compared with the actual installed namespace.
Hashes and package DESCRIPTION evidence are in DB-SELECTION-SOURCES.json.

The communication core (`communication/cellchat.py`) is pinned to the same commit; its earlier
pin was 75253cd0c9e68410e6e721a6d3a0419a1d7e358f (kept as `modeling.R` for history).
LR expression/complex, coreceptor and agonist/antagonist helper bodies are identical
at both commits; triMean's wrapper differs (75253cd collapse::fquantile versus
623f48f stats::quantile) and the core follows 623f48f. No full-version equivalence
is claimed. A real installed R computeCommunProb synthetic TGFB complex/multi-gene
cofactor oracle validates the bounded native bridge; the live CellChat 2.2.0 oracle
in tests/communication/test_sc_cellchat_r_oracle.py covers the flattened core.

Validation reference (2026-11-27): the R 4.6.2 / Bioconductor 3.24 reference
environment installs CellChat 2.2.0.9001 from the 75253cd tarball. Its
`utilities.R` and `database.R` are byte-identical to the bundled 623f48f files
(same sha256), and its exported human/mouse CellChatDB tables are byte-identical
to the 623f48f exports; the selection artefacts were regenerated there.

## Database permissions decision

Installed DESCRIPTION and repository LICENSE declare GPL-3; README describes the
manually curated CellChatDB v2 and underlying literature. No independently verified
DB-specific grant covering all third-party annotations/curation was established.
Therefore **no official DB tables, R serialized DB files or full resources are
bundled or redistributed**. The usable public import accepts explicit
caller-supplied tables and pinned metadata. Callers remain responsible for obtaining
resources and complying with applicable database/third-party redistribution terms.
Package source GPL-3 is not represented as separate DB clearance.

The validation-only official exports remain outside the production distribution.
No new dependency, R production statistical backend, automatic download or saving
is introduced. See docs/CELLCHAT.md for supported schema and unsupported branches.
Preserve attribution, source and full GPL-3 text when redistributing adaptations;
this notice does not relicense the root project.
