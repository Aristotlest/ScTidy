# 内置 FCM 后端

`timecourse_analysis.run_mfuzz` 现使用 `_vendor.fcm`，来源为官方 PyPI
`scikit-fuzzy==0.5.0` sdist，而非重新实现算法或复制整个包。

## 来源与许可

- 元数据：https://pypi.org/pypi/scikit-fuzzy/0.5.0/json
- 精确归档 URL、PyPI 公布 SHA256、核验时间和文件 hashes：
  `_vendor/fcm/source-manifest.json`。
- 下载后核验归档 SHA256；选中源码和许可证与当前已装 0.5.0 逐字节一致。
- `_cmeans.py` 仅提取 `_cmeans0`、`_distance`、`_fp_coeff`、`cmeans`，
  函数源码不变；只保留必要 imports，归一化使用内部相对 import。
- `normalize_columns.py` 和 `LICENSE.txt` 原样保留。BSD-3-Clause 完整归属、
  条件和免责声明见 `LICENSE.txt`；改动说明见 `NOTICE`。
- 不含 `cmeans_predict`、模糊控制器或其他上游模块。

## 合同不变

未改变输入检查、样本 SD（ddof=1）标准化、默认 seed、全局 NumPy RNG 恢复、
Schwämmle–Jensen m 估计、内存预算、严格 `membership > min_membership`、
FPC、迭代上限告警或结果结构。诊断的 `backend` 和 `backend_version` 保留
`skfuzzy.cluster.cmeans` / `0.5.0` 作为上游算法身份，以维持完整输出兼容；
实际执行位置为内部 `_vendor.fcm.cmeans`，不能据此声称运行时加载外部包。

## 验证与限制

唯一验证解释器：`python`。

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_vendor_fcm.py tests/test_timecourse_analysis.py
```

新增测试涵盖 18 个直接上游 seven-slot 精确 oracle、多 seed/default m/固定 m/
非收敛/阈值边界下完整 adapter dict、DataFrame 顺序及 dtype/NA 和 RNG/输入不变，
以及屏蔽外部 `skfuzzy` 的 fresh-process `run_mfuzz`。
原合同测试仅调整后端 mock 路径，仍保留已装上游作独立 oracle。

生产不再依赖外部 scikit-fuzzy，但仍依赖 NumPy、SciPy、pandas；减少一个上层
运行依赖不等于零依赖。未卸载或安装任何包。当前没有 packaging 配置，未验证
`pip install`。其他文档中外部后端的历史描述不代表当前 import 路径；本次不扩大
改动范围。科学证据限于固定 synthetic 输入的数值与合同等价性，不代表真实数据
聚类结果已有生物学验证。
