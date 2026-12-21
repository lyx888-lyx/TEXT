# V58B：独立原始语言专家与证据效用可行性

## 目的

借鉴 UAER (Utility-Aware Adaptive Expert Routing for Multimodal Sentiment Analysis)
中独立专家与相对效用监督的思路。V58B **不训练路由器**，先解决专家互补性不足和极性共同错误。
不是 UAER 完整复现，不把普通专家融合或 Oracle 当作新模型性能。

V56 强度改善但三种子极性退化；V57B 两个联合监督输出趋同，停止该路线。
V27 缓存重新核验：D/E Outer seed18 base vs Shared+PBR 的回归 oracle 有空间，
但共同极性错误多。冻结原文替换 (V46/V47) 不等价于独立训练原文专家。

## 固定实验

- 原始 Train 的 1284 样本及 52 个视频；使用锁定 V27 D/E，同组不得跨 fit/selection/outer。
- D: 850/173/261，E: 849/197/238。Outer 不重叠，共 499。重复探索的开发折，不是正式 Test 或严格完整 OOF。
- 仅 seed18，重用 V27 四组历史对照 (base=v3.4a, shared, base_pbr, shared_pbr)，不修改、不重训。
- 独立原始语言专家：原 raw_text 同 V47 token catalog（50 token，1284 与原 text_bert 完全匹配），
  local BERT-base-uncased CLS -> 128 -> GELU -> Dropout(.1) -> 1；无解释、音频或视频输入。
- MSE + 历史固定 PBR（.25 cap，lambda=1），AdamW，BERT 2e-5 / head 1e-4，梯度裁剪 1，
  batch64，3 epoch warmup + cosine，最多80 epoch，最少30 epoch，15 epoch 无改进则停。
  最早最低 Selection exact MAE 权重锁定、严格 replay 后才评分 Outer。
- 原始数据、BERT、历史报告、预测与新 checkpoint 都有 SHA256 绑定。
- 比较八项原始口径指标，另保留标准 weighted F1。等权平均与 oracle 均为诊断，
  不用 Outer 标签训练或校准，不引入深度集成、uncertainty 或路由器。

## 预先锁定的互补性可行性门槛

不是最终模型的八项指标通过线，不自动放行 Test，也不自动训练后两种子。

1. 理想逐样本选择相对两专家中较强者的 MAE 提升：Outer pooled >= .03，D/E 各 >= .015。
2. 原文专家 pooled MAE 不比 Shared+PBR 差超过 .10，Non0 Acc 不低超过 5 个百分点。
3. 至少修复 Shared+PBR 的8个非零极性错误，D/E 各至少2个；四个历史模型共同错误中至少修复4个。
4. 输出固定均权、错误修复/新错、共享错误，以及固定未拟合信号对相对效用的 AUC，仅用于诊断。
   Oracle 与 polarity oracle 不能解释为可部署融合；后续需要独立 group OOF 训练和比较固定融合、直接回归、
   相对效用监督及校准。

## GPU与运行

GPU3 only。先 D/E 各自两次真实 batch64 optimizer step + eval/replay 显存 smoke
（单任务测量），据实际峰值和 nvidia-smi free 决定是否尝试并发 smoke。
只有双任务 smoke 成功且训练开始前还有足够显存才并发。若并发训练 CUDA OOM，仅失败任务
保留其部分产物后串行重试；非 OOM 错误直接停止。可用 V58B_PARALLEL=1 强制串行。
不终止其他用户的任务，不改 batch、AMP 或 optimizer 来掩盖 OOM。

此分支仅新增脚本和研究说明。运行必须留在历史 V28 runtime HEAD
5a17ae9ed747d1444373bd5d9195d82bb3a0ad14；通过 git show 取有 hash 校验的脚本，不 checkout。
每次用新目录，权重保存在 jobs/D/、jobs/E/ 的 single.pth；结果归档不含大权重。
用户只需回传 terminal_result.txt (V58B_RESULT_BEGIN/END)。

本地已通过 Python 语法、CPU 合成数据诊断、真实历史四组缓存 D/E hash 与预测核验。
本地没有 torch/transformers/GPU/原始 pkl；真实模型训练与 GPU smoke 需服务器运行。
