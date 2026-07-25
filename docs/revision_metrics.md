# 大修指标与机制证据 / Revision Metrics and Mechanism Evidence

## 中文说明

### 为什么 B 范数不够

LoRA 有尺度不唯一性：`BA = (cB)(A/c)`。因此 `||B||` 增大不等于 `||BA||`
增大，更不等于旧任务受损。新版机制实验把证据链分成三层：

1. 参数/更新：`||A||`、`||B||`、gauge-normalized norms、`||BA||`、
   interval `||Delta BA||`、task-start `||Delta BA||`。
2. 函数扰动：旧任务锚点上的 RMS `||Delta(BA)x_old||`、旧输入 PCA 子空间能量、
   old-task next-token logits KL、最后层表示 cosine。
3. 行为结果：旧任务从 acquisition 时刻到当前阶段的分数变化。

只有第二层和第三层与第一层共同变化时，论文才讨论“有害 residual”。单独的正交
违反或 B norm 曲线不能证明 forgetting。

### Probe 定义

- `ba_norm`: 所有目标层真实 LoRA map 的联合 Frobenius norm。
- `delta_ba_norm`: 相邻 probe 间隔的真实 map 变化。
- `task_delta_ba_norm`: 从当前任务开始到当前 step 的真实 map 变化。
- `output_perturbation_norm`: 旧任务 acquisition prompt 在各 LoRA 层输入上的
  RMS local-map perturbation；按旧锚点数归一。
- `old_task_projection_energy`: task-level `Delta BA` 落在旧输入右奇异子空间的
  Frobenius energy ratio。
- `old_task_logits_kl`: acquisition 模型分布到当前模型分布的 next-token KL。
- `representation_cosine`: acquisition 与当前最后层最后非 padding token 表示的
  配对平均 cosine。
- `score_change_since_acquisition`: `R[t,j] - R[j,j]`。

机制 recipe 每 10 个 optimizer step 记录一次；普通 main run 每 50 步记录一次。
raw A/B norms 与 gauge-normalized norms 在同一 run 中同时生成，因此不重复训练。

### 稳定性与可塑性

对 score matrix `R`：

```text
LA  = mean_j R[j,j]
BWT = mean_{j<T} (R[T,j] - R[j,j])
I   = mean_j (R_single_task[j] - R[j,j])
```

新版图使用 `(LA, BWT)` 与 `(-I, BWT)`。LA 是即时任务获得能力；Intransigence
使用相同模型、benchmark、seed 的 `per_task_lora` reference。最终 AA 仍作为总体
结果报告，但不再作为“纯可塑性”横轴。

### Fisher/Hessian 状态

仓库保留经过测试的 `diagonal_fisher_quadratic` 数学函数，但 GPU runtime 不调度
该 probe。原因是 O-LoRA/Mature 会新增 rank 维度，旧阶段不存在这些坐标，直接把
adapter 参数 Fisher 补零会低估新方向伤害，也不具备 gauge invariance。当前配置
若打开 `fisher_quadratic=true` 会在加载模型前明确失败，而不是生成伪指标。

后续若实现，应优先采用对实际 `Delta(BA)` 的 directional empirical Fisher，或旧
任务 loss 的 Hessian-vector product，并单独报告估计预算与方差。

## English

Because `BA = (cB)(A/c)`, B growth alone is neither update growth nor evidence
of forgetting. The revision reports factor norms, gauge-normalized factor
norms, true map norms, true map changes, old-input local output perturbation,
old-subspace energy, logits KL, representation drift, and behavioral score
change. Claims about harmful residuals require agreement across these levels.

Plasticity is reported with immediate acquisition (LA) and Intransigence
against matched single-task LoRA references. Final AA remains an overall
outcome but is not used as an independent plasticity axis against BWT.

The pure diagonal-Fisher kernel is tested, but no runtime Fisher number is
scheduled. Rank expansion creates coordinates absent from the old adapter,
and zero-padding their Fisher would be misleading and gauge-dependent. The
configuration rejects that probe until a directional effective-map Fisher or
Hessian-vector protocol is implemented.
