# 特征源码只读审查（稳定快照）

范围：仅 `_scdblfinder.py` 与已 glob 确认的 `upstream-review/stable-.defaultProcessing.R`、`stable-selFeatures.R`、`stable-.evaluateKNN.R`；上游目录为 `$SCTIDY_VALIDATION_DIR/scdblfinder/development-v2/upstream-review/`。不运行模型、不修改生产代码。下列实验均为建议，未执行；差异不等于性能缺陷。

## 1. 归一化 / PCA（已完成）

- Python `_normalize`（28–34 行）明确仅用于特征选择：总量归一到 10000 后自然对数；`_pca_normalize`（37–49 行）按正总量均值计算 size factor 后取 log2。`_score_library`（286–307 行）先选基因，再合并真实/模拟数据，再归一化，以 `PCA(..., svd_solver='arpack')` 降维，维数限制在 `min(n_components, min(z.shape)-1)`。
- 稳定 `.defaultProcessing`（1–19 行）默认仅在细胞数 ≤50000 时调用 `normalizeCounts`（3–10 行），默认 dims=20（12–14 行），随后调用 `scater::calculatePCA(..., BSPARAM=BiocSingular::IrlbaParam())`（14 行）。
- **差异 1（可确认）**：Python PCA 前始终执行本地归一化；R 默认路径有 50000 细胞开关。`normalizeCounts` 与 `calculatePCA` 的依赖实现未查，不能据此声称小数据归一化公式、PCA 中心化/缩放完全相同或不同；Python 注释“Pinned R processing rule”不是验证证据。
- **可证伪实验**：未来固定同一选基因后的合并矩阵及维数，选 >50000 细胞规模，对 R 的 doNorm=NULL/FALSE/TRUE 与 Python 路径导出 PCA 输入及距离矩阵；若默认 R 输入与强制归一化输入相同且距离无变化，则“开关造成表征变化”的机制假设在该数据上不成立。用输入矩阵与距离而非 PC 符号比较；此实验不主张任何路径一定提升 AP。

## 2. 基因选择

- Python `_select_features`（69–85 行）无簇时按原始均值降序；有簇时按每簇原始总量排序，交错去重取前 n。R `selFeatures`（1–25 行）在默认 propMarkers=0 时采用相同类型规则，并在聚合失败时退回全局均值（19–21 行）。聚合依赖 `sumCountsAcrossCells` 未查；簇遍历顺序也未跨语言核验，不能宣称逐基因完全一致。
- **差异 2（非默认能力缺口）**：R 暴露 propMarkers/FDR.max，并在非零 marker 配额时调用 `scran::findMarkers(test.type="binom", assay.type="counts")`（26–36 行）；Python 函数无此参数和分支。不能把此差异说成默认路径漏选 marker；默认 R 同样不走此分支。
- **可证伪实验**：未来固定 counts、簇及 nfeatures，比较 R propMarkers=0 与预先指定的非零比例所选基因，固定模拟样本、划分和训练配置，再检验稀有簇召回及整体 AP。若选择集无变化，或独立验证中稀有簇召回无提高，则该 marker 配额改进假设不成立；不以训练集指标挑配额。
- 澄清：`_normalize` 的注释不能代替调用证据；这里 `_select_features` 直接使用原始 counts，并不调用它。

## 3. KNN

- Python `_exact_neighbors`（158–178 行）精确欧氏距离检索，排除自身，以距离/索引处理并列；`_knn_features`（181–200 行）构造 weighted、distanceToNearestReal、各 k 的人工邻居比例。R `.evaluateKNN`（1–37 行）在第 3 行明确调用 `findKNN(..., BNPARAM=AnnoyParam())`；共有的距离加权公式见 R 17–20 行、Python 194–198 行。R 还返回其他诊断列，但训练端是否使用未查，不能视为 Python 漏掉训练特征。
- **差异 3（检索后端）**：精确检索与 Annoy 后端不同；Annoy 参数默认值及 `findKNN` 内部实现未查，不声称具体召回率或随机性。Python 注释宣称 k 网格稳定，但上游网格生成函数不在本次范围，未核验。
- **可证伪实验**：未来给两端完全相同的 PCA 坐标、ctype 与 k，先比较邻居集合，再比较共有三类特征；固定下游模型及划分，只替换邻居结果。若集合及共有特征一致，则该数据上的检索差异机制被否定；若不一致但独立验证 AP 无提高，也不支持“替换检索可改善性能”。并列距离单列审计，避免把索引排序差异误当表征改进。

## 边界

仅以上三项差异；均为静态源码证据和待验证假设。未查依赖、不查训练/模拟机制、不推断默认参数在外层是否被覆盖。没有运行实验或修改生产文件。
