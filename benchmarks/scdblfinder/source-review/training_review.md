# scDblFinder 1.20.2 训练与模拟机制审查

## 结论边界

本审查是稳定源码与ScTidy当前实现的静态对照，不是因果分析、性能验证或最新开发版声明。上游证据取自`$SCTIDY_VALIDATION_DIR/scdblfinder/development-v2/upstream-review/stable-*.R`存档；它用于审查的scDblFinder 1.20.2 stable快照，development-v2不是上游最新版本。Python证据是本仓库当前`_scdblfinder.py`、`_scdblfinder_cluster.py`。没有改算法、没有运行检测器/模型。

Part1独立父审计（本地开发记录 `part1-cluster-comparison/independent/PARENT_AUDIT.md`，不随仓库发布）确认60/60预测与ID/metrics/stability复核匹配。三seed mean AP中Python random hm-12k为0.885419，R random为0.931185；Python cluster kidney为0.499946，R cluster为0.610502；Python cluster在PBMC-1A也低于Python random（0.406724 vs 0.538961）。hm-6k混合物种上cluster则高（Python 0.987012 vs random 0.939563）。因此不能把cluster改动说成通用增益，也不从AP差异推断真实生物原因。父审计指出R序列化Booster可读为类但readRDS后native handle不可操作；训练证据限定于当时CV/Booster收据。

## 关键机制对照

| 机制 | stable 1.20.2 R源码 | ScTidy当前实现 | 对诊断的含义 |
|---|---|---|---|
| 特征与排除 | `.scDblscore`：stable-.scDblscore.R:14-32默认`.defTrainFeatures`，显式feature只允许全包或全排除；:43-53以cxds与ratio初始score启动；:66-71每轮排除real高分、不可识别artificial及`!include.in.training`，再拟合 | `_scdblfinder.py`:319-343构造predictor schema/先验score；:344-388维护训练mask并逐轮按阈值排除；:418-429记录轨迹 | 训练mask是分数生成过程的一部分，会改变下一轮模型，不只是最终阈值后处理。不能单独比较预测终点来归因。 |
| CV与最终训练 | `.xgbtrain` stable-.xgbtrain.R:1-26，默认5折、最多200轮、early stopping=2；CV subsample=.75，final `xgboost()`不传subsample（R默认）；使用`nrounds=0`选best iteration | `_cross_validate` `_scdblfinder.py`:208-236显式StratifiedKFold五折、200轮/两轮停；:390-400 CV subsample=.75、最终训练移除subsample；明确参数含depth4、eta.3、exact | 主要语义有意对齐，但fold分配、XGBoost实现/API与随机流仍可能不同。不能把同seed等同fold/训练轨迹。Part2应输入同一折索引后再比CV结果。 |
| class weights | stable `.xgbtrain`中未设置`scale_pos_weight`或样本权重；`.scDblscore`剔除样本后直接按real/doublet标签训练 | `_scdblfinder.py`:341-342标签0/1；:395-400无权重DMatrix训练 | 当前没有“类别权重不匹配”证据；不要把调class weights当首要改进。先由共享labels/counts/masks/folds定位差别。 |
| 阈值与训练排除 | `.scDblscore` stable:57-67调用stringency .7阈值作训练排除，real超1/3则截至20%，低分artificial过1/4则截至10%；stable:95-105最终阈值分类。`.optimThreshold` stable-.optimThreshold.R:11-27为`1+real calls`与期望率偏差平方、FNR及纳入训练real的FPR成本；`.FNR/.FPR/.prop.dev`对应稳定公式 | `_threshold` `_scdblfinder.py`:239-261枚举离散score阈值，按预期率偏差、FNR、FPR成本；:376-388做strict训练排除和比例上限；:446-452最终阈值 | 两者意图接近，但R以连续`optimize`、`>` call，Python离散枚举且`>=`；并对类别/非有限边界另有实现。对照阈值前必须固定相同score、include mask、expected rate及score并列处理，记录阈值、call IDs和三项cost，不要只调阈值追AP。 |
| random artificial | `getArtificialDoublets` stable-getArtificialDoublets.R:5-9对非cluster按library size 5%-95% trimming；:29-49 random pair生成、拒绝self pair、按默认`halfSize=resamp=.25`造双细胞；非cluster random分支在:37-40；stable-createDoublets.R:12-14先混合未调整pair，:35-48 half-size/Poisson | `_simulate` `_scdblfinder.py`:88-118 global trim、拒绝self pair并补足目标数；同一个抽样subset实施half-size与Poisson；固定数量契约与R抽样矩阵/自配对处理不同 | randomS5差异优先按实际合成counts、父索引、保留/调整/Poisson子集对齐。先问hm12落差是否在共同artificial matrix可消失；不先叠加生成器。 |
| cluster artificial与来源过滤 | `getArtificialDoublets` stable:10-20按cluster分别trim，小cluster(<10)用0至max；:51-82混合random与getCellPairs/meta-cell；:83-100可造triplet。`createDoublets` stable-createDoublets.R:12-30部分adjust size及cluster median；`scDblscore` stable:73-80按origin difficulty/不可识别规则剔除 | `_scdblfinder_cluster.py`:11-20 cluster trim；:23-40跨cluster组合抽样及quota；:43-119调整、half/Poisson和顺序记录；:132-173显式ordinary/metacell/triplet；`:176-193`按origin排除。核心模型在`_scdblfinder.py`:368-386纳入active origin mask | 已有clusterA-E是有意语义/实现调整，不能作为隐含待修复bug；尤其父样本顺序、配额和rounding并非逐项exact parity。Part1显示组织依赖方向，进一步区分生成与训练必须共享实际输入，不盲目生成器叠加或集成模型。 |

## 不超过三项可证伪假设

1. **Random hm12差距主要在训练输入/特征构造阶段，而非阈值本身。** 证伪方式：按Part2 A阶段向双方回放完全相同有序real+artificial counts及parent provenance；若score排序差距仍在，再进入B/C。若只改共同输入后差距消失，回查feature/embedding来源。Part2锚点固定hm12 seed42，并保留seed17复核；不要拿随机配对seed强行相同。
2. **Cluster kidney回退可能由来源过滤/训练active mask与标签平衡共同改变，而不是“cluster模式不适合”。** 证伪方式：在共同counts/features/labels上冻结每轮R/Python real与artificial exclusion mask，先比较B阶段未加权预测/每轮score；若同mask下差异消失，来源/排除链条是候选机制；否则进入C比较fold与trainer。按Part1同一冻结cluster labels和counts，另以PBMC-1A为回退锚、hm6为正向控制。不得套用已失败的C1均衡firstparent。
3. **最终阈值/compare符号可改变call集合，但不能单独解释固定score的AP差异。** 证伪方式：固定每一端同一score向量、include mask、raw/corrected rate与FN allowance，仅替换阈值搜索/`>` vs `>=`，报告阈值、call IDs、FPR/FNR/deviation与AP；若AP仍声称变化，检查排序输入是否被一并改变。之后才把观测到的训练排除效应与阈值效应拆开。

## 接入Part2的诊断接口

Part2当前协议（本地开发记录 `part2-stage-diagnosis/IMPLEMENTATION.md`，不随仓库发布）规划A共同counts/origin、B共同features+labels、C共同folds/weights/masks。以上假设只作为解释层次，不能改变其冻结面板或偷看truth：A导出双方消费的相同有序counts、feature ID、cell ID、人工细胞父源/类型，并哈希；比较模拟矩阵和后续rank/call。B对相同有序design matrix/schema、labels回放各自训练路径，逐轮记录threshold、real/art exclusions、active masks、scores。C固定同一有序fold train/test indices、样本权重（当前预期均无）、有效训练行、XGBoost参数及选中rounds；如原生API不能重放，注明诊断clone边界和实现漂移。每阶段都验证导入数据不重归一化、cell/feature顺序和mask索引完全一致，并把source/input/config hashes与Part1原生结果区分记录。

共享折诊断不要用相同seed替代显式fold IDs。阈值与mask具有迭代依赖时，在B里记录逐轮状态，C使用共同状态重放CV/fit；固定scores的纯阈值对照另列，避免混淆模型训练和决策边界。若特定阶段差异仍在，先报“未定位/运行库差异”，不推因果。不得读取拒绝日志、truth.private或任何被拒证据；仅依赖允许的源码、Part1父审计和Part2实施说明。

## 审查建议

- 近期最高信息增益是完成Part2共同输入与mask/fold对照，不是改训练算法。
- Part2若确认差异集中在fold分配/early-stopping，应优先提出固定fold及CV收据的可重复验证；若集中在模拟输入，先精确定位哪类parent/count transform对回放终点有影响，再单机制验证。
- 不建议无条件删QC：stable 1.20.2的`:scDblscore` `w <- unique(c(w1,w2,which(!d$include.in.training)))`明确把调用层排除纳入训练；要讨论QC必须定位其对共同features/labels/mask的作用并有可证伪对照。
- 任何未来改进需在预声明开发面板验证方向一致与保留集复核；当前静态审查不宣称任何机制已导致提升。
