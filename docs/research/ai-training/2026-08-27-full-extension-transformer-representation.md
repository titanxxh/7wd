# 完整扩展组件 Transformer policy-value 表征研究

状态：研究决议

日期：2026-08-27

适用规则集：始终且仅为基础游戏 + Pantheon + Agora

## 决议

后续低成本原型应采用 **行动玩家观测封闭的类型化组件 token → 固定 latent
bottleneck Transformer → 混合式合法候选 action-token head + 行动玩家 value head**。

这里的“混合式”是指：动作主体由 action family、参数位置、参数 domain/value、引用的可见
material 状态共同编码，只对当前合法候选打分；再加入一个小容量 action-ID residual/bias，
容纳同族动作的例外。模型内部输出 ragged/padded legal logits，边界适配器再 scatter 为现有
`4512` 维 masked logits。Value 仍为行动玩家视角的 `[-1,+1]` 标量。

第一轮原型只比较同一个 Small trunk 的 dense、纯 compositional candidate、hybrid candidate
三种 policy head；只有 Small 通过观测封闭、可学习性、GPU 吞吐和 CPU 发布可行性门后，才按
Small → Medium → Large 放大。本文不选择最终超参数，不实现模型，不训练，也不读取任何
Selection、Validation 或 Test root。

不推荐：照抄 ZeusAI 的 92M 模型、把 `18134` 当无结构向量、对约 1,400 个输入 token 做多层
全量二次 self-attention、截断旧的可见历史、把一个注册动作拆成多个游戏 timestep，或把裁判
隐藏状态送入可发布 actor/value。

## ZeusAI 能迁移什么，不能迁移什么

ZeusAI 披露的最终网络是 12-layer、12-head、width 768、FFN 3072 的 Transformer Encoder，
约 92M 参数；它把卡牌、奇迹、进度标记等表示为“组件身份 embedding + 位置 embedding”，
另以 token 表示金币和军事轨等状态，并共同输出合法动作 policy 与当前玩家 value。论文明确说
未编码组件费用和效果，而让这些关系从自博弈学习；也明确说技术细节有省略。因此可迁移的是
“组件及语义位置 token、共享 policy/value 表征、搜索访问分布监督”这一结构原则，不是未披露
实现或参数量。[Paolini et al., 2024, §III-A](https://arxiv.org/abs/2406.00741)

关键差异是 ZeusAI 论文把它处理的纯基础版称为无隐藏信息游戏，而官方 FAQ 更直接说明，其
当前方法面对 asymmetric information 很可能不再适用。Pantheon 与 Agora 的完整组合包含玩家
私有发现、私有选择和阴谋信息，所以本项目必须让网络成为
`InformationStateTensor(acting_player)` 的纯函数，不能把 ZeusAI 的 full-state 假设带进来。
[ZeusAI FAQ](https://sites.google.com/view/zeus-ai/faq)

正式研究、原型、训练和诊断都不得运行纯基础版。ZeusAI 在本文只是一手设计证据，不构成可用
checkpoint、数据集或复现实验。

## 本仓库真正的输入与动作合同

### `18134` 不是一个自然的 dense 特征域

当前 information-state tensor 的精确分解为：

| 区域 | 形状 | 宽度 | 语义 |
|---|---:|---:|---|
| header | `138` | `138` | 当前 node/actor/source、Age、先手关系、金币、军事、元老院、pending stack 等 |
| projected placements | `183 × 6` | `1,098` | 可见 material identity、zone、position、owner、flags；未知 identity 为 `0` |
| visible events | `1,207 × 14` | `16,898` | 该玩家可见的动作、私有动作发生、material 发现及其顺序 |
| 合计 |  | `18,134` | 当前观测加完美回忆历史 |

`138 = 42 + 32×3`，`1,207 = 512 + 512 + 183`。这些上限及 tensor 宽度由
[游戏头文件](../../../cpp/game/seven_wonders_duel.h#L21-L62)和
[tensor 常量](../../../cpp/game/seven_wonders_duel.h#L484-L493)冻结；字段写入顺序见
[observation/event encoder](../../../cpp/game/seven_wonders_duel.cc#L5627-L5718)。

`ProjectPlacements` 会把玩家不知道的 material identity 写成 `0`，只保留该玩家可见的公开
位置、owner 和 flags，然后对投影结果排序；`InformationStateTensor` 只附加
`visible_history[player]`。Tokenizer 必须保持这两个过滤结果，不能根据原 material slot、
裁判 serialization 或另一个玩家的 tensor 反推出 identity。
[投影实现](../../../cpp/game/seven_wonders_duel.cc#L5205-L5226)
[完美回忆拼接](../../../cpp/game/seven_wonders_duel.cc#L7181-L7194)

这与 OpenSpiel 的定义一致：information state 是某个玩家视角下的 perfect-recall 表示；不同
ground state 可以因对手隐藏信息不同而属于同一 information state。官方接口还要求 observation
history 与 information state 一致。[OpenSpiel `spiel.h`](https://github.com/google-deepmind/open_spiel/blob/6a1458e8a7d52b1f38265fc7ed85cfb1a3dbc85f/open_spiel/spiel.h)

### `4512` 是 compositional registry，不是 4512 个无关类别

生成 registry 有 41 个动作族、4 个以内的 canonical arguments 和 4,506 个动作；游戏另加
6 个 payment actions，形成 OpenSpiel 的 4,512 动作合同。
[生成 registry](../../../cpp/generated/action_registry.h#L12-L16)
[payment actions](../../../cpp/game/seven_wonders_duel.h#L72-L83)

其中 `construct_wonder` 和 `prepare_conspiracy` 各占 1,456 个笛卡尔组合，
`swap_building` 占 314 个；同一 building、wonder、conspiracy、chamber、Pantheon space 会在
许多动作中反复出现。仓库已经能从唯一 action schema 生成覆盖 4,512 个动作、42 个含 payment
的 family、参数与 material 引用的 versioned descriptors，不应再手写第二份动作表。
[action schema](../../../tools/ai/action_schema.json)
[descriptor 构造](../../../tools/ai/neural_search/structured_model.py#L45-L159)

历史完整扩展数据中单步最多约 90 个合法候选，远小于 4,512；这使 exact legal-candidate
softmax 可行，不需要把一个合法动作拆成多个 timestep。该上限是本项目已有测量，不是 ZeusAI
数字。[现有实现研究](../../reports/ai-training/2026-08-06-regularized-pg-vrpo-implementation-research.md#L497-L513)

### DenseResMlp 证据的正确边界

现有 `dense-resmlp-v1` 是 `18134 → 512`、4 个 residual blocks、4,512-way policy 加
scalar value，共 13,706,657 参数；约 9.29M 参数在第一层 dense encoder，约 2.31M 在 flat
policy projection。它已证明固定 shape、legal masking、TorchScript/C++ inference 和搜索
batching 可以工作，但没有利用上述组件/action 结构。
[模型实现](../../../tools/ai/neural_search/model.py#L15-L78)
[参数与运行时核对](../../reports/ai-training/2026-08-06-regularized-pg-vrpo-implementation-research.md#L48-L71)

T0 机械选择的 raw `g4` 对 OneStep/Greedy 只有 `0.210938/0.312500`；该选择只是历史 learned
population 的 maximin parent，不是强度结论。这个结果不能单独证明 dense 架构导致失败，因为
旧训练目标、数据和搜索同样是混杂变量；它足以证明新路线不应继承旧权重，也不能把 dense
输出层当默认赢家。
[T0 Development](../../reports/ai-training/2026-08-06-t0-population-crossplay-development.md#L120-L133)

## 状态 encoder 取舍

Transformer 的原始优势是用 self-attention 直接连接任意位置，并通过位置表示补充顺序；
Set Transformer 则说明 set element 间的 pairwise/higher-order interaction 可以用 attention
建模，并用 inducing points 将 set attention 从二次成本降为线性于 element 数量。
[Vaswani et al., 2017](https://papers.neurips.cc/paper/7181-attention-is-all-you-need)
[Lee et al., 2019](https://proceedings.mlr.press/v97/lee19d.html)

| 结构 | 优点 | 本项目问题 | 决议 |
|---|---|---|---|
| dense `18134 → hidden` MLP | 最简单；固定 shape；现有导出和 batching 成熟 | 首层独占约 9.29M 参数；不能显式共享 material/action/position 关系；历史每个 slot 是独立权重 | 只保留为 Small 对照，不作为新主结构 |
| 全 token Transformer | 关系表达最直接 | 最坏约 `183 + 1207 + state tokens`，多层 self-attention 对训练 batch 和 CPU 搜索都是二次成本 | 不进入首轮 ladder |
| recent-history + pooled old history | 成本低；已有 prototype | 丢失旧事件顺序和私有完美回忆细节；不能先假设旧历史无决策价值 | 不作为正式 actor 输入 |
| typed tokens + fixed latent bottleneck | 输入仍含完整事件；成本约随 input-token×latent 线性增长；输出 shape 固定 | 需要新的 tokenizer、mask、export 和 closure 合同 | **推荐** |

Perceiver 的一手结论是用非对称 cross-attention 把大输入蒸馏到固定 latent bottleneck，使
Transformer 能处理很长的输入；本项目不照抄其视觉配置，只采用“全量输入、不做 full
input self-attention”的结构原则。[Jaegle et al., 2021](https://arxiv.org/abs/2103.03206)

## 推荐的 tokenization contract

### 1. 全局与阶段 token

把 header 拆为少量有名字的 token，而不是把 138 维整体投影：

- `PHASE`：current node kind、current actor role、source、Age、terminal state；
- `START_RELATION`：game/age starter 相对行动玩家是 self 还是 opponent；
- `ECONOMY[self|opponent]`：coins、Astarte coins；
- `MILITARY`：conflict、Minerva 与四个 military-token 状态；
- 六个 `SENATE_CHAMBER`：chamber identity、双方相对 influence；另有 reserve token；
- `PENDING_TURN`、`PENDING_RULE`；
- 最多 32 个 `PENDING_FRAME`，以 stack depth embedding 保留顺序。

有限枚举字段使用 learned categorical embedding；数值用“field identity + 有界数值投影”，
Small 原型可将 exact bucket embedding 与现有 `signed_log1p` 投影作为受控选择，但不能把这个
选择与 trunk 大小同时改变。

### 2. 183 个 placement token

每一行只从玩家投影后的六个字段构造：

```text
PLACEMENT
+ visible material id (0 = UNKNOWN)
+ material kind/category (仅在 identity 可见时派生，否则 UNKNOWN)
+ zone
+ zone-specific position
+ relative owner (self / opponent / none)
+ public-or-visible flags
```

不要为数组行号添加 absolute positional embedding；排序只是 canonical serialization，
不是游戏空间。真正的位置由 zone-specific position 表示：draft location 分解为 age/row/column，
Pantheon space、senate chamber、wonder/conspiracy foundation、player area 等保留各自 domain，
避免把碰巧相同的整数误当同一位置。可见 material identity embedding 从零学习，不注入卡牌
费用、效果或手写强度。

### 3. 全部可见 event token

每个有效事件 token 包含 event kind、相对 actor（self/opponent/chance）、action family 与最多
4 个可见参数、可见 material、zone/position/relative owner/flags。添加 chronological index
或 distance-from-current embedding；当前推理只看到过去，因此 encoder 可以对这些已发生事件
双向 attention，不需要伪造未来 mask。

**不得只保留最近 256 条。** 现有 structured prototype 对 1,207 个 padded event 逐条重
embedding 的 v1 在 batch 512 上约 3.48 秒/update，随后 v2 改成“全历史低成本统计 + 最近
256 条分箱”；这证明朴素执行形状不可用，但不证明旧历史可以从 information state 删除。
[v1 时延证据](../../reports/ai-training/2026-08-05-rapid-v17-structured-action-prototype-v1-latency-invalid.md#L20-L41)
[v2 encoder](../../../tools/ai/neural_search/structured_model.py#L355-L466)

推荐让固定 latent queries cross-attend 全部有效 global/placement/event tokens，再只在 latents
之间堆叠 self-attention；padding rows 由 mask 排除。这样保留完整可见历史，同时避免在约
1,400 个输入之间反复做全连接 attention。

### 4. 行动玩家相对语义与私有信息

所有 player/owner/actor 字段同时遵循以下规则：

- 当前行动玩家映射为 `self`，另一方为 `opponent`，chance/none 各有独立值；
- 先手、Age 先手和评测座位不直接丢弃，而改为相对关系 token；
- UNKNOWN material/action 保持 UNKNOWN，不从 position、registry row 或另一个视角补全；
- policy 和供搜索使用的 value 只能读取同一个行动玩家 information state；训练专用 full-state
  critic 若未来出现，必须是另一项决策，且不得进入 actor bundle；
- tokenizer 必须是 `(information_state[18134], sorted legal action ids)` 的纯函数。

Rapid v35 已证明“只在原 dense MLP 前加行动玩家 canonical adapter”并没有改善监督泛化；这
关闭的是 adapter-only 配方，不是否定新 token 结构内部使用 self/opponent 语义。
[Rapid v35](../../reports/ai-training/2026-08-05-rapid-v35-actor-canonical-input-no-go.md#L3-L21)

原型必须证明：任意两个可达裁判状态只要行动玩家 `InformationStateString`、tensor 和 legal
actions 相同，就产生相同 token、policy logits 和 actor value；同时分别覆盖私有发现前后、
阴谋、神祇、进度标记、支付、额外回合和双方视角。输入中不得出现 full serialization、
chance tape、兼容 hidden-world identity 或 referee-only derived field。

## Policy head 取舍

Pointer Networks 的核心是以 attention 在随输入长度变化的候选字典中选择元素；AlphaStar 的
官方架构说明也采用 entity Transformer、结构化 action heads 和 pointer network。这些不是
7WD 的现成算法，但为“state entity 表征 + variable legal candidates”提供了直接先例。
[Vinyals et al., 2015](https://proceedings.neurips.cc/paper/5866-pointer-networks)
[Google DeepMind, AlphaStar](https://deepmind.google/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii)

| Policy head | 计算与参数 | 统计共享 | batching/export | 判断 |
|---|---|---|---|---|
| dense 4,512-way linear | 每个 state 计算全部 logits；`d=256` 时投影约 1.16M weights | 只有共享 trunk；每个 action output 独立 | 最容易，完全匹配旧接口 | 必须作为 Small control |
| 纯 legal-candidate tokens | 只算 `K≤约90`；family/argument/material 共享 | 最强，但可能不能表达 registry 中同构动作的固定例外 | 需要 padded IDs、mask 与 scatter | 作为 Small ablation |
| hybrid legal-candidate | candidate compositional score + 小 action-ID residual/bias | 保留共享，同时容纳例外 | 与纯 candidate 相同 | **推荐主头** |

推荐候选 token 由以下字段求和/融合：

```text
action family
+ argument count
+ each (argument position, domain, value)
+ referenced material's contextual placement representation
+ low-rank action-id residual or scalar bias
```

`POLICY` query 与每个 candidate token 通过 scaled dot-product/bilinear interaction 和小 MLP
产生一个 logit；只在 padded legal mask 上归一化。PyTorch 的 SDPA 会在 CUDA 上按输入条件
选择 FlashAttention-2、memory-efficient 或 C++ math backend，但不同 backend 的数值和
determinism 仍须由新运行时合同冻结，不能从 API 存在推断 parity。
[PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
[PyTorch reproducibility note](https://docs.pytorch.org/docs/stable/notes/randomness.html#cuda-scaled-dot-product-attention)

训练/search microbatch 使用按 action ID 升序的 padded `legal_ids[B,Kmax]` 与
`legal_valid[B,Kmax]`。输出适配器以同一 IDs scatter 到 `masked_logits[B,4512]`，非法动作
保持架构常量，保留现有 policy/value 消费语义。不要在模型里以动态 `nonzero(legal_mask)`
作为唯一发布路径；C++ 已经持有排序后的 legal actions，应让新 bundle/protocol 显式传入。

现有 structured-action v2 已证明 versioned descriptors 能吸收 OneStep 排序信号：约 0.95M
参数的 cold model 将 teacher pairwise loss 降约 28%、accuracy 提升约 13.5pp；但其 warm-start
和 BGA 保持失败，所以该结果只支持“descriptor 有信息”，不支持复用权重或原训练配方。
[Rapid v17 v2](../../reports/ai-training/2026-08-05-rapid-v17-structured-action-prototype-v2-no-go.md#L29-L54)

## Value head

用独立 learned `VALUE` query 从最终 latents 读出一个标量，经过 `tanh` 得到行动玩家视角
`[-1,+1]` value；policy 与 value 共享 tokenizer/encoder，但使用独立 query 和末端 projection。
这与 ZeusAI 披露输出及当前 runner 的 `(masked logits, actor value)` 语义一致。

本票不引入 terminal-type 辅助 head、centralized Q、referee full-state critic 或 opponent value。
它们会同时改变监督与信息边界，不能在表示原型中混入。尤其不能因为 value 训练更方便而让
search-time value 看见双方都不知道的未来 material。

## 有界规模梯

以下是进入原型的 **结构范围**，不是最终配置。三档都读取全部有效可见事件、全部 183 个
placement，并只对合法 candidates 打分；不以缩短历史换取更小模型。

| 档位 | `d_model` | heads | latent self-attention blocks | latent count | FF expansion | 目标参数范围 |
|---|---:|---:|---:|---:|---:|---:|
| Small | 128 | 4 | 4 | 32 | 2–4× | 2–4M |
| Medium | 192 | 6 | 6 | 48 | 2–4× | 5–9M |
| Large | 256 | 8 | 8 | 64 | 2–4× | 10–18M |

每头维度均为 32，便于形成可比 ladder；cross-attention refresh 次数、FF expansion 和
action-ID residual rank 只能在 Small 的预注册矩阵中冻结一个值，不能与模型规模同时 sweep。
实现后必须报告精确参数数目，上表范围只用于防止无界扩张。

放大顺序：

1. **Small-head screen**：同一初始化与 trunk，比较 dense、pure candidate、hybrid candidate；
   只判断合同、可学习性、吞吐和发布可行性，不产生强度候选。
2. **Small mechanism confirmation**：在独立允许的数据/完整扩展对局上确认 head 方向；若 hybrid
   未优于 dense，不能仅凭结构偏好淘汰 dense。
3. **Medium**：只放大确认后的唯一 head；若没有跨重复的一致收益，不开 Large。
4. **Large**：只有 Medium 显示额外容量仍转化为完整游戏强度、且 CPU 路线仍有可信余量时才开。

ZeusAI 的 92M 模型不属于这个 ladder：它来自纯基础版、无本项目私有历史合同，并且其 online
推理没有本项目的 CPU 500 ms 完整搜索门。若 Large 后来有明确强度优势却不能发布，“训练
teacher + 发布蒸馏 actor”应成为新的独立决策，而不是在本原型中偷偷加入第四档。

## DGX batching 与资源可行性

推荐执行形状：

```text
typed inputs [B, N<=~1400] --cross-attend--> fixed latents [B, M, d]
fixed latents --self-attention--> policy/value context
legal descriptors [B, K<=~90] --candidate scorer--> legal logits [B, K]
legal logits --scatter adapter--> masked logits [B, 4512]
```

- placement 数固定，event 与 legal-candidate 以 valid mask padding；按 event-length 和 legal-count
  bucket 组 batch，不能按游戏结果或策略强弱分桶；
- action descriptors 是只读 buffer，可按 legal IDs gather；material argument 引用当前 state
  的 contextual placement token；
- fixed latents 让不同历史长度得到相同输出 shape，适合搜索 leaf microbatch；
- 训练报告必须同时记录 examples/s、tokens/s、candidate logits/s、first-compile、steady-state
  forward/backward、peak CUDA allocation、进程 RSS 与系统 UMA 压力；只报参数量不足以证明可行。

DGX Spark 官方规格为 20-core Arm CPU、Blackwell GPU 和 128GB coherent unified memory；UMA
是 CPU/GPU/系统共同使用，不是模型可以独占的 128GB 显存。Small–Large 参数范围在容量上合理，
但实际 activation、batch、搜索队列和同时运行服务必须由资源票实测，本文不宣称吞吐 PASS。
[NVIDIA DGX Spark system overview](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html)

## CPU P95 500 ms 发布路径

当前 C++ route 固定接收 `[B,18134]` 与 `[B,4512]` legal mask，并要求返回
`[B,4512]` float logits 与 `[B]` value；新 candidate artifact 因此需要 versioned legal-ID
输入和外层 scatter adapter，而不是悄悄改变现有 bundle。
[当前 C++ route](../../../cpp/ai/frozen_policy_bundle.cc#L486-L537)
[当前 bundle contract](../../../tools/ai/neural_search/bundle.py#L208-L240)

历史 `DenseResMlp` 的 runtime-frozen CPU 单线程 forward P95 为 2.914 ms，但完整 search
decision 的 500 ms 还包含 tensor 构建、belief worlds、tactical proof、数百次 simulation 和
多次网络调用。因此新模型不能把 500 ms 当作单次 forward 预算；原型必须从完整 runner profile
反推出可用的 actor sub-budget。
[历史 forward benchmark](../../reports/ai-training/2026-08-05-rapid-v20-runtime-freeze-formal-go.md#L45-L61)

发布 artifact 只含 actor-view tokenizer、policy/value encoder、candidate head 和 contract
buffers，不含 optimizer、训练 critic 或 full-state 字段。CPU batch-1 与真实 search batch 都要测，
且最终判定仍用空闲机五进程的完整决策 P95、cold-start、RSS 和 trace hash，而不是网络 microbench。

导出路线应在原型中保留两臂：

1. 现有 TorchScript/libtorch 作为兼容基线；
2. `torch.export` + AOTInductor `.pt2` 的 Arm CPU C++ artifact 作为首选新路线，前提是 pinned
   runtime 的 operator coverage、dynamic shapes、数值 parity、cold start 和 end-to-end P95
   全部通过。

PyTorch 已将 TorchScript 标为 deprecated，并推荐 `torch.export`；AOTInductor 官方路径可把
exported model 编译为供非 Python/C++ 部署加载的 package，并建议 CPU inference 开启 freezing。
[TorchScript status](https://docs.pytorch.org/docs/2.9/jit.html)
[AOTInductor C++ deployment](https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor.html)

这项建议与当前 `CONTEXT.md` 中“统一神经搜索 runner 使用 TorchScript”的既有合同存在潜在
变更点；本研究不修改该合同。只有新原型证明 AOTInductor 在 pinned ARM64 runtime 上更好且
可复现后，后续规格才能版本化 bundle/runner/domain term。若 AOT 不合格，TorchScript 基线仍
可继续承担本轮路线，不得因框架偏好裁掉有效模型。

## 原型必须冻结的证据

后续[“原型化 Transformer 与观测封闭搜索的最小接口”](https://github.com/titanxxh/7wd/issues/42)
至少需要输出以下证据，才能把本研究变成训练规格：

1. tokenizer schema/version/hash，以及 18,134 每个输入字段恰好消费一次或明确作为 padding；
2. 同 information state/legal set 的 compatible hidden worlds 产生相同 token、logits、value；
3. UNKNOWN material、private flags、private events 与 public disclosure 的成对 fixture；
4. 183 material、41 generated families、6 payment actions、42-family descriptor 的全覆盖；
5. padded legal scoring、stable softmax、scatter `4512`、illegal `-1e9`/zero-probability 和
   sorted action-ID tie semantics；
6. dense/pure/hybrid 三头共享同一 Small trunk、初始化、样本、update 与预算的对照；
7. eager、compiled GPU、TorchScript control、AOTInductor candidate、C++ runner 的输出与
   deterministic action parity；不同 dtype/backend 只按预注册 tolerance 判定；
8. Small 的训练 step、search batch、CPU batch-1、cold start、完整 search P95/RSS；
9. 所有实验始终启用基础游戏 + Pantheon + Agora，从零初始化，不读取旧模型权重或封存 roots。

## 结论边界与后续雾区

本票选择了结构族和有界规模梯，没有选择最终 tokenizer 数值投影、latent refresh 数、FF ratio、
head residual rank、dtype、optimizer、搜索或训练预算。它也没有证明 Transformer 比
`DenseResMlp` 强，只说明哪一个受约束的原型能公平回答该问题。

研究后新出现的后续雾区有两项：

- 原型收敛后，需要单独冻结 **新 actor bundle 的 legal-ID/scatter 与 TorchScript/AOTInductor
  ARM64 C++ 发布合同**；这不能由训练 checkpoint 格式顺带决定。
- 只有 Large 明确提高完整游戏强度却无法满足 CPU 门时，才需要新增 **训练 teacher 与发布
  distilled actor 是否分离** 的决策；在观察到该张力前不创建 92M teacher 票。
