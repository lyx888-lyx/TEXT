# V42A | MOSI 原始音视频时序互补性验证

## 目的与界限

用真实时序、片段内乱序、跨视频错配三组可比较的输入，检验时间变化在文本、解释和全局统计之外能否提供增量信息。再把同一增量用固定规则加到三个已锁定的 Shared+PBR 预测上，检验能否改善现有模型。该实验是 CPU 诊断，零次神经网络参数更新。历史 V41A 的 native 是 V27 Shared+PBR 原生重放，不使用 V41A 梯度干预预测。

## 在服务器运行

保留原来的 V28 工作区，运行目录为 /code/TEXT-audit。只提取此分支的 TEXT_probe_v42a.py。需要原有 cmdpad 环境、历史数据文件、core/dataset.py 和 audit_outputs/v41a_bert_role_gradient 下的原始文件。脚本核对 V41A 报告、清单、12 份任务报告和数组、原始数据 SHA256，按历史口径重算原生八指标。run 自动执行 preflight。默认搜索 /data4t/lyx/datasets/TEXT/mosi_unaligned_50_reason.pkl 和项目 datasets 目录，也可用 --data 指定可信的同一文件。

```bash
python -u TEXT_probe_v42a.py self-test
python -u TEXT_probe_v42a.py run
```

完整结果包为 TEXT_v42a_temporal_evidence_results.tar.gz。已有同名输出会生成带时间戳的新目录和包。预检未通过时看终端报错。进入实验后异常会尽量保存失败包。无需在当前工作树合并研究分支。

## 输入核对

历史 loader 使用 text_residual_bert、audio_clue_bert、visual_clue_bert。脚本重建音频和视觉的 50 帧窗口，再与原始 Train loader 逐元素核对。记录两模态各自开始位置、非全零帧数、内部全零帧、截断损失、原始长度字段和截断后有效 token 数。可用时比较 text_bert 与主文本输入。统计不涉及原始话语内容解读。pickle 是整体文件，反序列化时会加载整个容器，只索引 train，不计算原始 Valid/Test 的特征、标签统计或指标。

时序特征使用窗口内非全零行作为近似支持集。全零行可能是真实观测，移除后也会改变帧间隔。音频和视觉分别编码，未假设帧级同步。输入检查如有异常，应先说明数据局限。共同错误样本只用于事后报告。

## 固定方法

- 每折仅用 Fit 拟合一次各方案。按历史视频组隔离 Fit、Selection 和 Outer。文本与两条解释分别构造仅用 Fit 词表和 IDF 的 TF-IDF，作为低成本词汇对照。所有线性核岭回归使用固定 alpha=1。只使用 Fit 标签，不拟合主模型的样本内预测残差。
- global 在词汇对照上增加每个模态的非零行数、各通道均值、标准差、最小值和最大值。ordered 再添加片段内标准化后的线性趋势、二次变化、平均绝对差和一阶滞后乘积。标准化统计由 Fit 估计。
- shuffle0–4 独立重排片段内帧，始终保持一行的各通道一起移动。donor0–4 只替换动态部分，音视频动态特征取自同一个其他视频片段。各分区分别生成无标签一一映射。每个对照均重新拟合相同规格探针。shuffle 和 donor 汇总分别为五次单独打分的均值。
- ordered_add 为 native 加上 ordered 减 global，增量限于正负 0.25。乱序与错配使用同一规则。global_add 为 native 加上 global 减纯词汇探针，限幅相同。比较的是两次拟合的预测差，包含重新拟合引起的权重变化。三个种子共用每折的探针，三个 native 各自打分。估计结果仅适用于这些特征与固定组合，不代表训练新网络的上限。
- 固定所有方案后输出 Selection 文件哈希锁，再运行 Outer。Selection 用 D/E 等权均值，Outer 为每个种子拼接两折不重合的样本后评分，再对三个分数求均值。D/E 已被多次查看，只作为开发数据。训练内探针与历史神经模型不得混称为同一类模型。

## 结果判读

1. direct_probe.csv 比较 ordered 与 global、shuffle、donor，检验时间顺序是否有可识别信息。
2. comparison_per_seed.csv、comparison_mean.csv、metric_gain.csv 比较 ordered_add 和 shared_pbr 及各个对照。base 表示 v3.4a。增益正数均表示改善。预测在前的加权 F1 与原历史口径一致，标准真值在前的加权 F1 另列于阶段 JSON。
3. Selection 两类比较均要求平均 MAE 不退化。Outer 的直接探针应优于三个对照。ordered_add 相对原生 MAE 改善至少 0.001，相对两类随机对照各改善至少 0.0005，D/E 各折均改善，至少两颗种子改善。相对原生 Corr 降幅不能超过 0.0005，分类和 F1 各项降幅不能超过 0.002。这些是探索性决策阈值，不代表统计显著性。
4. 查看 report.json、by_video.csv 和 input_audit.json。关注修正与新增错误、强弱分组、逐视频移除敏感性和 5000 次按折分层的视频重采样区间。区间只反映现有模型和视频组条件下的不确定性。通过仅支持下一轮研究设计，失败也不能排除其他动态特征的可能性。

## 本地验证范围

真实 V41A 原生数组与指标对齐通过。合成时序和模拟文本、真实历史分区与开发集标签走通拟合、汇总、筛选和压缩包校验。用模拟的 PyTorch 数据集基类检查了仓库 loader 的 NumPy 截断逻辑。本地没有原始 MOSI pickle 和完整 cmdpad 环境，真实时序增益仍待服务器实测。
