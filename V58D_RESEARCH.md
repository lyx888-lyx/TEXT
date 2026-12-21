# V58D：最后一次低成本的损失对齐融合动作筛选

V58C 8项检查均失败；预测分数路由 pooled Outer MAE .659407，比 Shared+PBR
.667678好，但不及 Base .658207，且多项分类退化。预测分数路由的平均权重 .26849、
标准差 .02892，接近常数融合；效用 AUROC .50768，MC .49827。
已停止 MC 不确定性路由，不进行昂贵 expert-level OOF 重训。

V58D 检验一个具体尚未验证的区别：二元相对效用标签忽略误差差值大小，
且最优凸组合未必是二选一。设锚点 p、原文专家 q、真实 y、
融合预测 p+(q-p)w，w∈[0,1]，则将 y 投影到 [min(p,q),max(p,q)]
的结果是该区间的 oracle。对 y 位于区间外的样本，oracle 仍只用于诊断。
每样本回归损失可精确分解为区间外不可约误差 + |q-p|·|w-w*|，
w* = clip((y-p)/(q-p),0,1)（相同预测时 w 不影响输出）。
这不是硬二分类 win/lose 标签。直接最小化真实融合风险。

- 仅使用 V58C 历史锁定缓存，不提取新特征，不进行 GPU 前向。
- 四组：常数 MAE，常数 MAE+极性风险，仿射 MAE，仿射 MAE+极性风险（主候选）。
  极性风险为非零符号对齐的 label-capped 线性 hinge，cap=.25，lambda=.5；中性惩罚0。
  不等同于训练时 EACA 原 PBR 的平方 margin。
- 仿射 w = intercept + beta·clip(zscore(prediction-only features), -2,2)。
  施加全局 [0,1] 权重约束，固定 L1=.02。全部用线性规划精确优化，
  不搜索超参/输出尺度，不做符号硬覆盖，不引入 MC。
- Selection 逐折视频分组4折 router-only OOF；锁定 D/E 最终拟合后才评分 Outer。
  Selection 被历史专家用于 checkpoint 选择；D/E 多次探索，不是严格 expert-level OOF；
  本轮是诊断，不是独立验证或可发表最终成绩。
- Primary 必须在 Selection OOF 优于锚点及常数风险对照，Outer pooled 比锚点提升至少 .005、
  比精确常数风险对照提升至少 .002、优于 Base，D/E 均有正增益，
  四项二分类至少达到 Base/Shared+PBR 中较高者；Corr/Acc5/7 分别容许 .002 /1pp 的筛选容差。
  不通过则停止 V58 后处理融合路线，不自动尝试更复杂门控，不开放正式 Test。
- 本地 CPU 自检和历史真实视频分组（用 Base 作为替代原文专家，只测试流程）通过；
  未访问服务器 V58B/V58C 实际逐样本缓存、未实际运行用户环境。

保留之前所有分支、权重、结果。输出新目录及文本。只需回传 V58D_RESULT_BEGIN/END。
