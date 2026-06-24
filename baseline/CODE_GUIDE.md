# PCVRHyFormer 代码阅读指南

> 本文档整理自项目源码，涵盖主要思想、模块结构、类与函数功能说明，方便学习、理解和改进。

---

## 目录

1. [项目概览](#1-项目概览)
2. [整体架构与数据流](#2-整体架构与数据流)
3. [文件说明](#3-文件说明)
4. [dataset.py — 数据集模块](#4-datasetpy--数据集模块)
5. [model.py — 模型模块](#5-modelpy--模型模块)
6. [trainer.py — 训练器模块](#6-trainerpy--训练器模块)
7. [train.py — 训练入口](#7-trainpy--训练入口)
8. [utils.py — 工具函数](#8-utilspy--工具函数)
9. [ns_groups.json — NS分组配置](#9-ns_groupsjson--ns分组配置)
10. [run.sh — 启动脚本](#10-runsh--启动脚本)
11. [关键超参数速查](#11-关键超参数速查)
12. [改进建议](#12-改进建议)

---

## 1. 项目概览

本项目实现了 **PCVRHyFormer**，一个用于**电商广告点击后转化率（PCVR）预测**的混合 Transformer 模型。

### 核心思想

传统 CVR 模型通常将用户行为序列做简单池化，丢失了序列内部的时序结构和跨序列的交互信息。PCVRHyFormer 的核心创新在于：

1. **多序列并行建模**：同时处理多个行为域（如点击序列、购买序列等），每个域独立编码后再联合交互。
2. **HyFormer 架构**：将序列特征（Sequence Tokens）与非序列特征（NS Tokens，即用户/物品画像）统一在同一 Transformer 框架下交互，通过 Query-Decode-Boost 三步完成信息融合。
3. **RankMixer Query Boosting**：用无参数的 Token Mixing（reshape + transpose）替代额外的 self-attention，以极低计算代价实现跨 Query 的信息混合。
4. **时间桶嵌入（Time Bucket Embedding）**：将行为时间差离散化为 64 个槽（63 个边界 + 1 个 padding 槽 0），作为序列位置的时间感知补充。
5. **双优化器策略**：Embedding 参数用 Adagrad，其余参数用 AdamW，并支持高基数 Embedding 的周期性冷重启以缓解过拟合。

---

## 2. 整体架构与数据流

`
输入 Parquet 数据
       |
       v
  PCVRParquetDataset  (dataset.py)
  - 读取 user_int / item_int / user_dense / seq_* 列
  - 时间桶计算、padding、OOB 检查
       |
       v  batch dict
  PCVRHyFormerRankingTrainer  (trainer.py)
  - 构造 ModelInput NamedTuple
  - 前向传播 / 反向传播
  - AUC + LogLoss 评估
  - EarlyStopping + 检查点保存
       |
       v  ModelInput
  PCVRHyFormer.forward()  (model.py)
  |
  +-- [1] NS Tokenizer
  |       GroupNSTokenizer / RankMixerNSTokenizer
  |       user_int_feats -> (B, num_user_ns, D)
  |       item_int_feats -> (B, num_item_ns, D)
  |       user_dense     -> (B, 1, D)  [可选]
  |       => ns_tokens   (B, num_ns, D)
  |
  +-- [2] Seq Embedding
  |       每个域: (B, S, L) -> Embedding -> proj -> (B, L, D)
  |       + Time Bucket Embedding
  |
  +-- [3] MultiSeqQueryGenerator
  |       GlobalInfo_i = Concat(NS_flat, MeanPool(Seq_i))
  |       Q_i = FFN(GlobalInfo_i)  -> (B, Nq, D) x S
  |
  +-- [4] MultiSeqHyFormerBlock x N_blocks
  |       每个 Block:
  |         a. Seq Evolution: SeqEncoder(Seq_i) -> Seq_i
  |         b. Query Decode:  CrossAttn(Q_i, Seq_i) -> Q_i
  |         c. Token Fusion:  Concat(Q_1..Q_S, NS)
  |         d. Query Boost:   RankMixerBlock -> 更新 Q + NS
  |
  +-- [5] Output Projection
  |       Concat(Q_1..Q_S) -> Linear -> (B, D)
  |
  +-- [6] Classifier
          Linear -> SiLU -> Linear -> (B, action_num)
          => logits
`

---

## 3. 文件说明

| 文件 | 职责 |
|------|------|
| dataset.py | Parquet 数据读取、特征 Schema 管理、DataLoader 构建 |
| model.py | PCVRHyFormer 模型定义（所有 nn.Module） |
| trainer.py | 训练循环、评估、检查点管理 |
| train.py | 命令行入口，解析参数、组装并启动训练 |
| utils.py | 日志、随机种子、EarlyStopping、Focal Loss |
| ns_groups.json | NS Token 分组配置（fid 列表） |
| run.sh | 快速启动脚本，预设两种配置 |

---

## 4. dataset.py - 数据集模块

### 4.1 主要思想

- 直接读取多列 Parquet 文件，避免预处理为中间格式。
- 预分配 numpy buffer，消除每 batch 的 np.zeros + np.stack 开销。
- 预计算列索引查找表，避免每行字符串查找。
- 使用 file_system 共享策略规避多 worker 下 /dev/shm 耗尽问题。
- 支持 shuffle buffer（多 batch 合并后行级打乱），兼顾随机性与内存。

### 4.2 常量

| 常量 | 说明 |
|------|------|
| BUCKET_BOUNDARIES | 63 个时间差边界（秒），定义 64 个桶（含 padding） |
| NUM_TIME_BUCKETS | 64（= 63 + 1），模型侧 Embedding 表大小必须与此一致 |

### 4.3 FeatureSchema 类

记录每个特征的 (feature_id, offset, length)，用于定位拼接后张量中某特征的片段。

| 方法 | 功能 |
|------|------|
| add(feature_id, length) | 追加一个特征，自动累加 offset |
| get_offset_length(fid) | 返回 (offset, length) |
| feature_ids | 按插入顺序返回所有 fid |
| to_dict / from_dict | 序列化/反序列化 |

### 4.4 PCVRParquetDataset 类

继承 IterableDataset，核心是 __iter__ 按 Row Group 流式读取。

| 方法 | 功能 |
|------|------|
| __init__ | 扫描 parquet 文件、加载 schema、预分配 buffer、构建列索引计划 |
| _load_schema | 解析 schema.json，填充各域元数据 |
| __iter__ | 按 Row Group 迭代，支持多 worker 分片；可选 shuffle buffer |
| _flush_buffer | 合并多 batch、行级随机打乱、重新切分 batch |
| _convert_batch | Arrow RecordBatch 转训练用 tensor dict（核心转换逻辑） |
| _pad_varlen_int_column | 变长 int 列 padding 到 (B, max_len)，返回 (padded, lengths) |
| _pad_varlen_float_column | 变长 float 列 padding 到 (B, max_dim) |
| _record_oob | 记录越界索引统计，可选 clip 到 0 |
| dump_oob_stats | 打印/写入越界统计报告 |

**_convert_batch 处理流程：**

1. 提取 timestamp、label（label_type==2 为正样本）、user_id
2. user_int / item_int：写入预分配 buffer，处理 null/-1 -> 0，OOB 检查
3. user_dense：变长 float 列 padding
4. 序列特征：融合 padding 循环直接写入 3D buffer (B, S, L)，计算时间桶
5. 时间桶：np.searchsorted(BUCKET_BOUNDARIES, time_diff) + 1，padding 位置置 0

### 4.5 get_pcvr_data 函数

工厂函数，按 Row Group 比例切分训练/验证集，返回 (train_loader, valid_loader, train_dataset)。
调用方通过 train_dataset 访问 feature schema 来构建模型。
---

## 5. model.py - 模型模块

### 5.1 ModelInput（NamedTuple）

模型前向传播的统一输入容器：

| 字段 | 形状 | 说明 |
|------|------|------|
| user_int_feats | (B, user_int_dim) | 用户离散特征拼接 |
| item_int_feats | (B, item_int_dim) | 物品离散特征拼接 |
| user_dense_feats | (B, user_dense_dim) | 用户连续特征 |
| item_dense_feats | (B, item_dense_dim) | 物品连续特征 |
| seq_data | dict{domain: (B,S,L)} | 各域序列 id |
| seq_lens | dict{domain: (B,)} | 各域有效长度 |
| seq_time_buckets | dict{domain: (B,L)} | 各域时间桶 id |

### 5.2 位置编码：RoPE 相关

#### RotaryEmbedding
预计算并缓存 RoPE 的 cos/sin 值，forward 直接切片返回，兼容 torch.compile。

| 方法 | 功能 |
|------|------|
| _build_cache(seq_len) | 预计算 (1, seq_len, dim) 的 cos/sin 缓存 |
| forward(seq_len, device) | 返回 (cos, sin) 切片 |

#### rotate_half(x)
将张量最后一维前后两半互换并取反，是 RoPE 旋转操作的基础。

#### apply_rope_to_tensor(x, cos, sin)
对形状 (B, num_heads, L, head_dim) 的张量施加 RoPE：x * cos + rotate_half(x) * sin。

### 5.3 基础组件

#### SwiGLU
门控激活单元：将输入投影到 2*hidden_dim，分成两半，x1 * SiLU(x2)，再投影回 d_model。
比 GELU FFN 参数效率更高，常用于现代 LLM。

#### RoPEMultiheadAttention
带 RoPE 的多头注意力，手动实现 Q/K/V 投影和多头 reshape，使用 F.scaled_dot_product_attention 加速。

关键设计：
- W_g 门控（初始化为 sigmoid(1)≈0.73），对输出做软门控：out * sigmoid(W_g(query))
- rope_on_q 参数控制是否对 Q 也施加 RoPE（CrossAttention 中 Q 不加 RoPE）
- 支持独立的 q_rope_cos/sin（LongerEncoder 跨注意力中 Q 使用原始位置的 RoPE）
- NaN 替换为 0，防止全 padding 样本的 softmax 产生 NaN 传播

| 参数 | 说明 |
|------|------|
| d_model | 模型维度 |
| num_heads | 注意力头数，需整除 d_model |
| dropout | 训练时 attention dropout |
| rope_on_q | 是否对 Q 施加 RoPE |

#### CrossAttention
Query 来自全局 token（Q tokens），Key/Value 来自序列 token。
rope_on_q=False，只对 KV 施加 RoPE。支持 pre/post LayerNorm 两种模式。

### 5.4 RankMixerBlock（Query Boosting）

HyFormer 的核心创新之一。输入 T = Nq*S + Nns 个 token，执行：

1. **Token Mixing**（mode=full）：无参数 reshape + transpose，实现跨 token 的信息混合
   - (B,T,D) -> (B,T,T,d_sub) -> transpose(1,2) -> (B,T,D)
   - 约束：d_model 必须能被 T 整除
2. **Per-token FFN**：共享参数的前馈网络（LN -> fc1 -> GELU -> fc2）
3. **残差连接**：Q_boost = Q + Q_e，再 Post-LN 稳定输出

| mode | 行为 |
|------|------|
| full | Token Mixing + FFN（默认，需 d_model % T == 0） |
| ffn_only | 仅 FFN，无 Token Mixing |
| none | 恒等映射，不创建任何子模块 |

#### token_mixing(Q)
无参数 token 混合：通过 reshape 和 transpose 将不同 token 的子空间信息互换。

### 5.5 MultiSeqQueryGenerator

为每个序列域独立生成 Q tokens：

`
GlobalInfo_i = Concat(NS_flat, MeanPool(Seq_i))  # (B, (M+1)*D)
Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,Nq}(GlobalInfo_i)]  # (B, Nq, D)
`

- NS_flat：所有 NS token 展平拼接
- MeanPool：对有效位置（非 padding）做均值池化
- 每个序列有 Nq 个独立 FFN，参数不共享
- global_info_norm：对大维度拼接向量做 LayerNorm，防止梯度爆炸

### 5.6 序列编码器（三种可选）

#### SwiGLUEncoder（encoder_type=swiglu）
无注意力的轻量编码器：x + Dropout(SwiGLU(LN(x)))。
适合序列较短或计算资源受限的场景。

#### TransformerEncoder（encoder_type=transformer）
标准 Pre-LN Transformer 编码器层：
- Self-Attention（带 RoPE）+ 残差
- FFN（GELU）+ 残差

#### LongerEncoder（encoder_type=longer）
Top-K 压缩序列编码器，专为长序列设计：

- **第一个 Block（L > top_k）**：Cross Attention 模式
  - Q = 最新 top_k 个有效 token（_gather_top_k）
  - K/V = 全部序列 token
  - Q 侧 RoPE 使用原始位置索引（保留绝对位置信息）
  - 输出压缩为 (B, top_k, D)
- **后续 Block（L <= top_k）**：Self Attention 模式
  - 在压缩后的 top_k token 上做自注意力
  - 可选 causal mask

| 方法 | 功能 |
|------|------|
| _gather_top_k(x, mask) | 选取每个样本最新的 top_k 有效 token，返回 token、新 mask、位置索引 |
| forward(x, mask, rope_cos, rope_sin) | 自适应 cross/self attention + FFN |

#### create_sequence_encoder(encoder_type, ...)
工厂函数，根据 encoder_type 字符串创建对应编码器实例。

### 5.7 MultiSeqHyFormerBlock

多序列 HyFormer 核心 Block，每次调用执行一轮完整的 Evolve-Decode-Boost：

`
for i in range(S):
    Seq_i = SeqEncoder_i(Seq_i)          # 序列演化
    Q_i   = CrossAttn_i(Q_i, Seq_i)      # Query 解码

combined = Concat(Q_1, ..., Q_S, NS)     # Token 融合
boosted  = RankMixerBlock(combined)       # Query Boosting

Q_1..Q_S, NS = split(boosted)             # 拆分回各序列 Q 和 NS
`

| 参数 | 说明 |
|------|------|
| d_model | 模型维度 |
| num_heads | 注意力头数 |
| num_queries | 每个序列的 Q token 数 Nq |
| num_ns | NS token 总数 |
| num_sequences | 序列域数量 S |
| seq_encoder_type | swiglu / transformer / longer |
| rank_mixer_mode | full / ffn_only / none |

### 5.8 NS Tokenizer（两种）

#### GroupNSTokenizer（ns_tokenizer_type=group）
按 fid 分组，每组内所有特征 Embedding 拼接后投影为一个 NS token。
- 每个 fid 有独立 Embedding 表
- 多值特征做 mean pooling（忽略 padding=0）
- 每组：Concat(fid_embs) -> Linear(num_fids*emb_dim, d_model) -> LayerNorm -> SiLU
- 输出：(B, num_groups, D)

#### RankMixerNSTokenizer（ns_tokenizer_type=rankmixer）
所有特征 Embedding 按组顺序拼接成一个长向量，等分为 num_ns_tokens 段，每段投影为一个 NS token。
- NS token 数量可自由设置，不受分组数约束
- 若总维度不能整除，自动 zero-pad
- 每段：Linear(chunk_dim, d_model) -> LayerNorm -> SiLU
- 输出：(B, num_ns_tokens, D)

### 5.9 PCVRHyFormer（主模型）

| 方法 | 功能 |
|------|------|
| __init__ | 构建所有子模块，检查 d_model % T == 0 约束 |
| _init_params | Xavier 初始化所有 Embedding，padding_idx=0 置零 |
| reinit_high_cardinality_params(threshold) | 重置 vocab > threshold 的 Embedding（冷重启） |
| get_sparse_params | 返回所有 Embedding 参数（用于 Adagrad） |
| get_dense_params | 返回所有非 Embedding 参数（用于 AdamW） |
| _embed_seq_domain | 对一个序列域做 Embedding + 投影 + 时间桶加和 |
| _make_padding_mask | 由序列长度生成 (B, max_len) bool mask |
| _run_multi_seq_blocks | 执行 Block 栈 + dropout + 输出投影 |
| forward(inputs) | 完整前向传播，返回 logits (B, action_num) |
| predict(inputs) | 推理模式（无 dropout），返回 (logits, embedding) |

**forward 五步流程：**

1. NS Tokenizer：user_int/item_int/dense -> ns_tokens (B, num_ns, D)
2. Seq Embedding：每域 (B,S,L) -> (B,L,D)，加时间桶 Embedding
3. Query Generator：生成初始 Q tokens，每域 (B, Nq, D)
4. Block 栈：N 轮 Evolve-Decode-Boost，更新 Q/NS/Seq
5. 输出投影 + 分类器：Concat Q -> Linear -> SiLU -> Linear -> logits

---

## 6. trainer.py - 训练器模块

### 6.1 主要思想

- Pointwise 二分类训练（BCE 或 Focal Loss），AUC 监控。
- 双优化器：Embedding 用 Adagrad（稀疏更新友好），其余用 AdamW。
- 支持 step 级和 epoch 级两种验证频率。
- 高基数 Embedding 周期性冷重启（参考 KuaiShou MultiEpoch 论文）。
- 检查点目录命名包含 global_step 和超参，便于对比实验。

### 6.2 PCVRHyFormerRankingTrainer 类

| 方法 | 功能 |
|------|------|
| __init__ | 初始化双优化器、各训练配置 |
| train | 主训练循环：epoch -> step -> 验证 -> EarlyStopping -> 稀疏重初始化 |
| _train_step(batch) | 单步训练：前向 -> 损失 -> 反向 -> 梯度裁剪 -> 优化器步进 |
| evaluate(epoch) | 全量验证集推理，计算 AUC + LogLoss，过滤 NaN 预测 |
| _evaluate_step(batch) | 单步验证：调用 model.predict，返回 (logits, labels) |
| _make_model_input(batch) | batch dict -> ModelInput NamedTuple |
| _batch_to_device(batch) | 将 batch 中所有 tensor 移到 device（non_blocking） |
| _handle_validation_result | 判断是否新最优，原子化保存检查点 |
| _save_step_checkpoint | 保存 model.pt + sidecar 文件到 global_stepN 子目录 |
| _write_sidecar_files | 复制 schema.json / ns_groups.json / train_config.json |
| _remove_old_best_dirs | 删除旧的 *.best_model 目录，只保留最新最优 |
| _build_step_dir_name | 构建检查点目录名，如 global_step2500.layer=2.head=4.hidden=64 |

**训练循环关键细节：**

- 梯度裁剪：clip_grad_norm_(max_norm=1.0, foreach=False)，foreach=False 规避 CUDA kernel bug
- 稀疏重初始化：epoch >= reinit_sparse_after_epoch 时，重置高基数 Embedding 并重建 Adagrad，
  低基数 Embedding 的 optimizer state 通过 data_ptr 匹配保留
- 检查点原子性：先判断是否可能新最优，再删旧目录，再让 EarlyStopping 写 model.pt，
  最后写 sidecar，避免产生空目录

---

## 7. train.py - 训练入口

### 7.1 主要功能

命令行入口，负责：
1. 解析所有超参数（argparse），环境变量优先级高于 CLI 参数
2. 创建日志、TensorBoard writer、随机种子
3. 加载数据（get_pcvr_data）
4. 加载 NS 分组配置（ns_groups.json）
5. 构建模型（PCVRHyFormer）
6. 构建训练器（PCVRHyFormerRankingTrainer）并启动训练

### 7.2 关键函数

#### build_feature_specs(schema, per_position_vocab_sizes)
将 FeatureSchema 的 entries 转换为模型需要的 [(vocab_size, offset, length), ...] 格式。
vocab_size 取该特征所有位置的最大值。

#### parse_args()
解析全部命令行参数，环境变量 TRAIN_DATA_PATH / TRAIN_CKPT_PATH / TRAIN_LOG_PATH 优先。

#### main()
完整训练流程的顶层函数。

### 7.3 重要环境变量

| 环境变量 | 对应参数 | 说明 |
|----------|----------|------|
| TRAIN_DATA_PATH | --data_dir | 训练数据目录 |
| TRAIN_CKPT_PATH | --ckpt_dir | 检查点输出目录 |
| TRAIN_LOG_PATH | --log_dir | 日志目录 |
| TRAIN_TF_EVENTS_PATH | -- | TensorBoard 事件目录 |

---

## 8. utils.py - 工具函数

### LogFormatter

自定义日志格式器，每条日志前缀：本地时间 + 距启动的经过时间。
多行消息自动缩进对齐。

### create_logger(filepath)
创建根 logger，同时输出到文件（DEBUG+）和控制台（INFO+），共享同一 LogFormatter。
返回的 logger 附带 reset_time() 方法，可重置计时起点。

### EarlyStopping

高于最优分数 + delta 才算改善（higher-is-better，适用于 AUC）。

| 属性/方法 | 说明 |
|-----------|------|
| __call__(score, model, extra_metrics) | 喂入新分数，自动判断是否改善、保存检查点 |
| save_checkpoint(score, model) | 保存 state_dict 到 checkpoint_path |
| best_score | 当前最优分数 |
| best_model | 最优 state_dict 的内存深拷贝 |
| early_stop | True 表示应停止训练 |
| counter | 连续未改善次数 |

### set_seed(seed)
同时设置 random / PYTHONHASHSEED / numpy / torch CPU / torch CUDA 的随机种子，
并开启 cuDNN deterministic 模式。

### sigmoid_focal_loss(logits, targets, alpha, gamma, reduction)
Focal Loss 实现：FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)。
- alpha：正类权重，正样本稀少时设 alpha < 0.5 可下调正类权重
- gamma：聚焦参数，gamma=0 退化为标准 BCE，gamma=2 为常用值
- 支持 mean / sum / none 三种 reduction

---

## 9. ns_groups.json - NS 分组配置

定义 user_ns_groups 和 item_ns_groups，每个 key 是组名，value 是 fid 列表。

- fid 是列名后缀，如 user_int_feats_1 的 fid=1
- train.py 在运行时将 fid 转换为 schema entries 中的位置索引
- 若文件不存在，每个特征自动成为独立的单元素组

**分组设计建议：** 语义相近的特征放同一组（如同类 ID 特征），有助于 NS token 学到更聚焦的语义。

---

## 10. run.sh - 启动脚本

预设两种配置，注释切换：

| 配置 | ns_tokenizer_type | 说明 |
|------|-------------------|------|
| 默认（激活） | rankmixer | 5 个 user NS token + 2 个 item NS token，无需 ns_groups.json |
| 备选（注释） | group | 由 ns_groups.json 驱动，7 user 组 + 4 item 组，num_queries=1 |

两种配置均设置 --emb_skip_threshold 1000000，跳过超大基数特征的 Embedding 以节省显存。

---

## 11. 关键超参数速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| d_model | 64 | 模型隐层维度，需满足 d_model % T == 0（full 模式） |
| emb_dim | 64 | 每个 Embedding 表的维度 |
| num_queries | 1 | 每个序列域生成的 Q token 数 |
| num_hyformer_blocks | 2 | HyFormer Block 堆叠层数 |
| num_heads | 4 | 注意力头数 |
| seq_encoder_type | transformer | swiglu / transformer / longer |
| hidden_mult | 4 | FFN 内层维度倍数 |
| dropout_rate | 0.01 | Dropout 率（序列 id Embedding dropout 为 2x） |
| seq_top_k | 50 | LongerEncoder 保留的最新 token 数 |
| rank_mixer_mode | full | full / ffn_only / none |
| use_rope | False | 是否启用 RoPE 位置编码 |
| use_time_buckets | True | 是否启用时间桶 Embedding |
| ns_tokenizer_type | rankmixer | group / rankmixer |
| user_ns_tokens | 0 | rankmixer 模式下 user NS token 数（0=自动） |
| item_ns_tokens | 0 | rankmixer 模式下 item NS token 数（0=自动） |
| emb_skip_threshold | 0 | 跳过 vocab > 此值的 Embedding（0=不跳过） |
| seq_id_threshold | 10000 | vocab > 此值的序列特征视为 id 特征，额外 dropout |
| loss_type | bce | bce / focal |
| lr | 1e-4 | AdamW 学习率（dense 参数） |
| sparse_lr | 0.05 | Adagrad 学习率（Embedding 参数） |
| reinit_sparse_after_epoch | 1 | 从第 N epoch 起每 epoch 末重置高基数 Embedding |
| reinit_cardinality_threshold | 0 | 重置阈值（0=不重置） |
| eval_every_n_steps | 0 | step 级验证频率（0=仅 epoch 末验证） |
| patience | 5 | EarlyStopping 容忍轮数 |

**T 的计算：** T = num_queries * num_sequences + num_ns

其中 num_sequences 是序列域数量（如 seq_a/b/c/d 则为 4），
num_ns = num_user_ns + (1 if user_dense) + num_item_ns + (1 if item_dense)。

---

## 12. 改进建议

### 模型结构

1. **序列编码器升级**：当前 transformer 编码器每层独立，可尝试跨 Block 共享权重（类似 Universal Transformer）以减少参数量。
2. **跨序列交互**：当前各序列在 Seq Evolution 阶段完全独立，可在 CrossAttention 后增加序列间 attention，捕捉不同行为域的协同信号。
3. **动态 top_k**：LongerEncoder 的 top_k 固定，可改为按序列实际长度自适应调整。
4. **更丰富的时间编码**：当前时间桶仅加到序列 token 上，可同时加到 Q token 的生成过程中。

### 训练策略

5. **学习率调度**：当前无 LR scheduler，可加 warmup + cosine decay 提升收敛稳定性。
6. **混合精度训练**：加入 torch.cuda.amp.autocast 可显著提升 GPU 吞吐。
7. **梯度累积**：对显存受限场景，可通过梯度累积模拟更大 batch size。
8. **负样本采样**：正负样本极度不均衡时，可在 DataLoader 层面做负采样，配合 Focal Loss 使用。

### 工程优化

9. **torch.compile**：模型已注意 compile 兼容性（RoPE 不做运行时扩展），可直接尝试 torch.compile(model)。
10. **序列 padding 优化**：当前 padding 到固定 max_len，可改为 batch 内动态 padding 减少无效计算。
11. **OOB 监控**：训练结束后调用 dataset.dump_oob_stats() 检查特征越界情况，及时修正 schema.json。
12. **检查点清理**：当前只保留最新 best_model，可扩展为保留 top-K 检查点。

---

*文档由代码自动整理生成，如有疑问请对照源码注释。*
