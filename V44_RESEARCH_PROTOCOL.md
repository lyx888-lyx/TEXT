# V44 — 完整视觉解释上下文验证（冻结）

## 运行命令
在原本 cmdpad 环境、/code/TEXT-audit 工作区运行。无需 checkout、合并、清理或覆盖历史脚本/结果。物理 GPU 默认 1,2,3。

```bash
(
  set -eo pipefail
  cd /code/TEXT-audit
  git fetch origin research/text-eaca-complete-clue-context-v44
  git show 223a889da58d3943557dadd11eaefd2a3d97d152:run_v44_mosi.sh | bash
)
```

通过环境变量 V44_GPUS 指定其他 GPU（如 export V44_GPUS=1,2）。不要在相同 GPU 启动两遍。启动器检查旧 V28 HEAD 5a17ae9ed747d1444373bd5d9195d82bb3a0ad14，读取固定提交源码到唯一路径，检查 SHA256，先 preflight 再 run。需要 V43 已使用的历史 V27 六个权重、V28 三个权重、原数据/BERT、V38A 脚本、V42A window_audit.npz 及先前历史依赖。依赖不齐直接停止。V44 不修改模型的已跟踪源码，也不重新保存历史权重。

## 假设和对照
V43 确认 861/1284 条 Train 视觉解释在 50 位内没有活动 SEP 且其后仍有 token。复看 V33 Outer，完整解释的 donor 错配有害，截断解释组错配平均有益，此关联尚不能证明缺尾是原因。V34A 全局视觉衰减已失败，不重跑，不调衰减比例。

单一候选 complete_context 在视觉解释被截断、原始 mask 连续、CLS 正确、唯一 SEP 位于最后有效位且第 50 位之后至少有两个普通 token 的样本上，将已存在的完整 token 序列送入原 BERT，再取前 50 个 contextual embeddings 供原生投影与反向交叉注意力使用。文本、音频解释、原始音视频和其余网络不变。保留全部 50 个 token 的位置、下游结构/参数和摘要位置。具体 eligible 数由 preflight 打印；不假定所有 861 条都满足条件。

五组固定干预（仅 complete_context 可晋级）：
- native：历史前缀
- masked_tail：与完整输入相同的长矩阵，尾部全部掩码和置零；控制输入形状和数值实现影响
- sep_only：用原 SEP 替换前缀第 50 位；控制缺 SEP 及一个词被替换
- reverse_tail：保持前 50 位及最后 SEP，将有效尾部普通 token 倒序，控制尾部词集合和长度。不当作候选，因倒序仍可能包含相同情感词。
- complete_context：使用真实完整视觉解释。未支持样本保持原生。它只让尾部通过 BERT 的上下文传播影响前 50 个隐藏向量，并不直接把尾部 token 作为新的融合 K/V。

对每折三个种子的 Selection 先锁定，再跑 Outer。校验权重与历史预测逐条一致、无关样本完全一致、每个视觉分支命中次数、输出有限。所有非原生干预都先计算全批原生 BERT，再只替换支持样本的视觉隐藏状态。无训练、无正式 Valid/Test 评分。输出按种子、折和合并三种子平均的八项历史指标及两个标准加权 F1；与 v3.4a、Shared、PBR、Shared+PBR 的历史开发对照自动导出（若 V42A 历史比较 CSV 可核验）。

固定筛选：候选在 D/E Selection 和 Outer 均优于原生、masked_tail、sep_only；合并 Outer 三种子平均 MAE 改善至少 0.003，至少两种子改善；Selection/Outer 其他七项均值及两种标准 F1 不退。反序控制为描述性，辅助区分具体上下文顺序和仅额外情感词，不据此挑方案。只有通过才后续评审重训和正式 Valid，不能认为已超论文。D/E 已经反复查看，非全新盲评；严禁用历史正式 Test 选择实现或参数。

正常完成无论通过或失败都生成 TEXT_v44_<时间>_<PID>_results.tar.gz。最终输出 V44_CONTEXT_PASS_REVIEW_ONLY 或 STOP_SAFE_V44_CONTEXT_SCREEN_FAILED；运行异常尽量打包失败日志。上传整个包即可。

## 已验证和限制
真实源码 model/bert.py、TEXT_train_v3.py 中三次调用同一 BERT 编码器、下游固定位置均核对过。Python 编译、NumPy 变换与 eligibility 单测、用 NumPy 测试替身验证 hook 只触及视觉输入且退出恢复、将 V43 真历史预测输入 V44 汇总验证 90 个 per-seed 行和 120 个历史比较行、失败筛选测试、bash 语法均通过。当前本地没有真实 BERT / torch / CUDA 权重运行环境，因此尚未执行真实模型 forward，服务器 preflight 和逐条重放是后续必要检查。V44 是冻结候选和诊断脚本，不是已训练的新模型。
