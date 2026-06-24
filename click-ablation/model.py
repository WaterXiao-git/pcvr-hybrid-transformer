from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import save_emb


class RMSNorm(torch.nn.Module):
    """Root Mean Square Layer Normalization
    
    相比LayerNorm，RMSNorm去掉了减均值的操作，只进行缩放，计算更高效。
    主要优势：
    1. 计算简单，只需要计算平方根均值
    2. 训练更稳定
    3. 参数更少（只有缩放参数，没有偏置）
    """
    def __init__(self, hidden_size, eps=1e-8):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        
    def forward(self, x):
        # 计算RMS: sqrt(mean(x^2))
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        # 归一化并缩放
        return x / norm * self.weight


class FlashMultiHeadAttention(torch.nn.Module):
    def __init__(self, hidden_units, num_heads, dropout_rate, max_seq_len=200):
        super(FlashMultiHeadAttention, self).__init__()

        self.hidden_units = hidden_units
        self.num_heads = num_heads
        self.head_dim = hidden_units // num_heads
        self.dropout_rate = dropout_rate
        self.max_seq_len = max_seq_len

        assert hidden_units % num_heads == 0, "hidden_units must be divisible by num_heads"

        # HSTU: 统一投影层，一次生成U, V, Q, K
        self.projection = torch.nn.Linear(hidden_units, 4 * hidden_units)
        self.out_linear = torch.nn.Linear(hidden_units, hidden_units)
        # 改动1：将attention后的LayerNorm替换为RMSNorm，提高计算效率
        self.attention_norm = RMSNorm(hidden_units, eps=1e-8)
        
        # HSTU: 相对位置偏置 (rab^p)
        # 位置偏置范围: -(max_seq_len-1) 到 (max_seq_len-1)
        self.relative_pos_bias = torch.nn.Parameter(
            torch.zeros(2 * max_seq_len - 1, num_heads)
        )
        torch.nn.init.xavier_uniform_(self.relative_pos_bias)
        
        # 【新增】相对时间偏置：将时间差特征（day, hour, minute buckets）映射到偏置值
        # 为每个attention head学习独立的时间偏置映射
        # 输入：3个时间bucket值，输出：num_heads个偏置值
        self.relative_time_bias = torch.nn.Linear(3, num_heads)

    def forward(self, query, key, value, attn_mask=None, time_diff=None):
        batch_size, seq_len, _ = query.size()

        # HSTU: 统一投影并应用SiLU激活 (Equation 1)
        # U(X), V(X), Q(X), K(X) = Split(φ1(f1(X)))
        projections = self.projection(query)  # [batch_size, seq_len, 4 * hidden_units]
        projections = F.silu(projections)  # φ1 = SiLU
        
        # 分割成U, V, Q, K四部分
        U, V, Q, K = torch.chunk(projections, 4, dim=-1)  # 每个: [batch_size, seq_len, hidden_units]
        
        # reshape为multi-head格式
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if hasattr(F, 'scaled_dot_product_attention'):
            # PyTorch 2.0+ 使用内置的Flash Attention
            attn_output = F.scaled_dot_product_attention(
                Q, K, V, dropout_p=self.dropout_rate if self.training else 0.0, attn_mask=attn_mask.unsqueeze(1)
            )
        else:
            # HSTU: Pointwise Aggregated Attention (Equation 2)
            # A(X)V(X) = φ2(Q(X)K(X)^T + rab^{p,t})V(X)
            scale = (self.head_dim) ** -0.5
            scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
            
            # 添加相对位置偏置
            if seq_len > 1:
                # 创建位置索引矩阵
                positions = torch.arange(seq_len, dtype=torch.long, device=scores.device)
                relative_positions = positions.unsqueeze(1) - positions.unsqueeze(0)  # [seq_len, seq_len]
                # 偏移以确保索引非负
                relative_positions = relative_positions + (self.max_seq_len - 1)
                # 限制索引范围
                relative_positions = torch.clamp(relative_positions, 0, 2 * self.max_seq_len - 2)
                # 获取偏置值并添加到scores
                pos_bias = self.relative_pos_bias[relative_positions]  # [seq_len, seq_len, num_heads]
                scores = scores + pos_bias.permute(2, 0, 1).unsqueeze(0)  # 添加batch维度
                
                # 【新增】添加相对时间偏置
                if time_diff is not None:
                    # time_diff: [batch_size, seq_len, 3]
                    # 计算时间偏置：每对位置(i,j)使用j位置的时间特征
                    time_bias = self.relative_time_bias(time_diff.float())  # [batch_size, seq_len, num_heads]
                    # 扩展为attention矩阵形状: [batch_size, num_heads, seq_len, seq_len]
                    # 对于每个query位置i，所有key位置j使用j的时间偏置
                    time_bias = time_bias.transpose(1, 2).unsqueeze(2).expand(-1, -1, seq_len, -1)  # [batch_size, num_heads, seq_len, seq_len]
                    scores = scores + time_bias

            if attn_mask is not None:
                scores.masked_fill_(attn_mask.unsqueeze(1).logical_not(), float('-inf'))

            # HSTU核心改动: 使用SiLU替代softmax (φ2 = SiLU)
            # 保留用户偏好强度信息，适应非平稳词汇表
            attn_weights = F.silu(scores)  # Pointwise aggregated attention
            attn_weights = F.dropout(attn_weights, p=self.dropout_rate, training=self.training)
            attn_output = torch.matmul(attn_weights, V)

        # reshape回原来的格式
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_units)

        # HSTU: Layer normalization after attention (稳定训练)
        attn_output = self.attention_norm(attn_output)
        
        # HSTU Gating机制 (Equation 3): Y(X) = f2(Norm(A(X)V(X)) ⊙ U(X))
        # 实现特征交互，类似SwiGLU变体
        gated_output = attn_output * U  # element-wise multiplication
        
        # 最终的线性变换 (f2)
        output = self.out_linear(gated_output)

        return output, None


class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        
        # HSTU: 简化为单层线性变换 (f2)
        # f2(X) = W2(X) + b2
        self.linear = torch.nn.Linear(hidden_units, hidden_units)
        self.dropout = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        # HSTU: 直接线性变换，没有额外的非线性激活
        # 因为gating机制已经提供了非线性
        outputs = self.linear(inputs)
        outputs = self.dropout(outputs)
        return outputs


class BaselineModel(torch.nn.Module):
    """
    Args:
        user_num: 用户数量
        item_num: 物品数量
        feat_statistics: 特征统计信息，key为特征ID，value为特征数量
        feat_types: 各个特征的特征类型，key为特征类型名称，value为包含的特征ID列表，包括user和item的sparse, array, emb, continual类型
        args: 全局参数

    Attributes:
        user_num: 用户数量
        item_num: 物品数量
        dev: 设备
        norm_first: 是否先归一化
        maxlen: 序列最大长度
        item_emb: Item Embedding Table
        user_emb: User Embedding Table
        sparse_emb: 稀疏特征Embedding Table
        emb_transform: 多模态特征的线性变换
        userdnn: 用户特征拼接后经过的全连接层
        itemdnn: 物品特征拼接后经过的全连接层
    """

    def __init__(self, user_num, item_num, feat_statistics, feat_types, args):  #
        super(BaselineModel, self).__init__()

        self.user_num = user_num
        self.item_num = item_num
        self.dev = args.device
        self.norm_first = args.norm_first
        self.maxlen = args.maxlen
        # TODO: loss += args.l2_emb for regularizing embedding vectors during training
        # https://stackoverflow.com/questions/42704283/adding-l1-l2-regularization-in-pytorch

        self.item_emb = torch.nn.Embedding(self.item_num + 1, args.hidden_units, padding_idx=0)
        self.user_emb = torch.nn.Embedding(self.user_num + 1, args.hidden_units, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(2 * args.maxlen + 1, args.hidden_units, padding_idx=0)
        
        # 【新增】点击行为embedding: 0=padding, 1=exposure, 2=click
        # 使用较小的embedding维度以节省内存
        self.action_emb_dim = args.hidden_units // 4  # 使用1/4的维度
        self.action_emb = torch.nn.Embedding(3, self.action_emb_dim, padding_idx=0)
        self.action_proj = torch.nn.Linear(self.action_emb_dim, args.hidden_units)  # 投影到完整维度
        
        # 时间差特征的DNN层
        # 输入是3个时间分桶值（day_bucket, hour_bucket, minute_bucket）
        # 通过DNN映射到hidden_units维度作为context embedding
        # 改动2：在time_dnn中引入RMSNorm + SiLU组合，增强非线性能力
        self.time_dnn = torch.nn.Sequential(
            torch.nn.Linear(3, args.hidden_units),
            RMSNorm(args.hidden_units),
            torch.nn.SiLU()
        )
        
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)
        self.sparse_emb = torch.nn.ModuleDict()
        self.emb_transform = torch.nn.ModuleDict()

        self.attention_layernorms = torch.nn.ModuleList()  # to be Q for self-attention
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self._init_feat_info(feat_statistics, feat_types)

        userdim = args.hidden_units * (len(self.USER_SPARSE_FEAT) + 1 + len(self.USER_ARRAY_FEAT)) + len(
            self.USER_CONTINUAL_FEAT
        )
        itemdim = (
            args.hidden_units * (len(self.ITEM_SPARSE_FEAT) + 1 + len(self.ITEM_ARRAY_FEAT))
            + len(self.ITEM_CONTINUAL_FEAT)
            + args.hidden_units * len(self.ITEM_EMB_FEAT)
        )

        # 改动3：user_dnn和item_dnn保持单层结构，引入RMSNorm + SiLU组合
        # User DNN: 单层线性变换 + RMSNorm + SiLU
        self.userdnn = torch.nn.Sequential(
            torch.nn.Linear(userdim, args.hidden_units),
            RMSNorm(args.hidden_units),
            torch.nn.SiLU()
        )
        
        # Item DNN: 单层线性变换 + RMSNorm + SiLU
        self.itemdnn = torch.nn.Sequential(
            torch.nn.Linear(itemdim, args.hidden_units),
            RMSNorm(args.hidden_units),
            torch.nn.SiLU()
        )

        # 改动4：保留最后的LayerNorm不变，保证l2 norm不变，维持推训一致性
        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            # 改动5：将attention_layernorms替换为RMSNorm
            new_attn_layernorm = RMSNorm(args.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = FlashMultiHeadAttention(
                args.hidden_units, args.num_heads, args.dropout_rate, args.maxlen
            )  # 优化：用FlashAttention替代标准Attention
            self.attention_layers.append(new_attn_layer)

            # 改劥6：将forward_layernorms替换为RMSNorm
            new_fwd_layernorm = RMSNorm(args.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

        for k in self.USER_SPARSE_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.USER_SPARSE_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_SPARSE_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.ITEM_SPARSE_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_ARRAY_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.ITEM_ARRAY_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.USER_ARRAY_FEAT:
            self.sparse_emb[k] = torch.nn.Embedding(self.USER_ARRAY_FEAT[k] + 1, args.hidden_units, padding_idx=0)
        for k in self.ITEM_EMB_FEAT:
            self.emb_transform[k] = torch.nn.Linear(self.ITEM_EMB_FEAT[k], args.hidden_units)

    def _init_feat_info(self, feat_statistics, feat_types):
        """
        将特征统计信息（特征数量）按特征类型分组产生不同的字典，方便声明稀疏特征的Embedding Table

        Args:
            feat_statistics: 特征统计信息，key为特征ID，value为特征数量
            feat_types: 各个特征的特征类型，key为特征类型名称，value为包含的特征ID列表，包括user和item的sparse, array, emb, continual类型
        """
        self.USER_SPARSE_FEAT = {k: feat_statistics[k] for k in feat_types['user_sparse']}
        self.USER_CONTINUAL_FEAT = feat_types['user_continual']
        self.ITEM_SPARSE_FEAT = {k: feat_statistics[k] for k in feat_types['item_sparse']}
        self.ITEM_CONTINUAL_FEAT = feat_types['item_continual']
        self.USER_ARRAY_FEAT = {k: feat_statistics[k] for k in feat_types['user_array']}
        self.ITEM_ARRAY_FEAT = {k: feat_statistics[k] for k in feat_types['item_array']}
        EMB_SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
        self.ITEM_EMB_FEAT = {k: EMB_SHAPE_DICT[k] for k in feat_types['item_emb']}  # 记录的是不同多模态特征的维度


    def feat2emb(self, seq, feature_dict, mask=None, include_user=False):
        """
        Args:
            seq: 序列ID
            feature_dict: 预处理后的特征tensor字典，key为特征ID，value为tensor
            mask: 掩码，1表示item，2表示user
            include_user: 是否处理用户特征，在两种情况下不打开：1) 训练时在转换正负样本的特征时（因为正负样本都是item）;2) 生成候选库item embedding时。

        Returns:
            seqs_emb: 序列特征的Embedding
        """
        seq = seq.to(self.dev)
        # pre-compute embedding
        if include_user:
            user_mask = (mask == 2).to(self.dev)
            item_mask = (mask == 1).to(self.dev)
            user_embedding = self.user_emb(user_mask * seq)
            item_embedding = self.item_emb(item_mask * seq)
            item_feat_list = [item_embedding]
            user_feat_list = [user_embedding]
        else:
            item_embedding = self.item_emb(seq)
            item_feat_list = [item_embedding]

        # batch-process all feature types
        all_feat_types = [
            (self.ITEM_SPARSE_FEAT, 'item_sparse', item_feat_list),
            (self.ITEM_ARRAY_FEAT, 'item_array', item_feat_list),
            (self.ITEM_CONTINUAL_FEAT, 'item_continual', item_feat_list),
        ]

        if include_user:
            all_feat_types.extend(
                [
                    (self.USER_SPARSE_FEAT, 'user_sparse', user_feat_list),
                    (self.USER_ARRAY_FEAT, 'user_array', user_feat_list),
                    (self.USER_CONTINUAL_FEAT, 'user_continual', user_feat_list),
                ]
            )

        # batch-process each feature type
        for feat_dict_keys, feat_type, feat_list in all_feat_types:
            if not feat_dict_keys:
                continue

            for k in feat_dict_keys:
                if k in feature_dict:
                    tensor_feature = feature_dict[k].to(self.dev)

                    if feat_type.endswith('sparse'):
                        feat_list.append(self.sparse_emb[k](tensor_feature))
                    elif feat_type.endswith('array'):
                        feat_list.append(self.sparse_emb[k](tensor_feature).sum(2))
                    elif feat_type.endswith('continual'):
                        feat_list.append(tensor_feature.unsqueeze(2))

        # Handle embedding features
        for k in self.ITEM_EMB_FEAT:
            if k in feature_dict:
                tensor_feature = feature_dict[k].to(self.dev)
                item_feat_list.append(self.emb_transform[k](tensor_feature))

        # merge features
        all_item_emb = torch.cat(item_feat_list, dim=2)
        # 改动7：直接使用Sequential中定义的多层结构，已包含RMSNorm+SiLU
        all_item_emb = self.itemdnn(all_item_emb)
        if include_user:
            all_user_emb = torch.cat(user_feat_list, dim=2)
            # 改动8：直接使用Sequential中定义的多层结构，已包含RMSNorm+SiLU
            all_user_emb = self.userdnn(all_user_emb)
            seqs_emb = all_item_emb + all_user_emb
        else:
            seqs_emb = all_item_emb
        return seqs_emb

    def log2feats(self, log_seqs, mask, seq_feature, time_diff=None, next_action_type=None, use_left_padding=True):
        """
        Args:
            log_seqs: 序列ID
            mask: token类型掩码，1表示item token，2表示user token
            seq_feature: 预处理后的序列特征tensor字典
            time_diff: 时间差特征 [batch_size, maxlen, 3]，包含day_bucket, hour_bucket, minute_bucket
            next_action_type: 下一个token动作类型，0表示曝光，1表示点击

        Returns:
            seqs_emb: 序列的Embedding，形状为 [batch_size, maxlen, hidden_units]
        """
        batch_size = log_seqs.shape[0]
        maxlen = log_seqs.shape[1]
        
        # 【新增】固定user token在seq[0]，items使用left-padding
        # 优化版本：使用向量化操作提高效率
        if use_left_padding:
            # 找到每个序列中第一个user token的位置
            user_mask = (mask == 2)
            item_mask = (mask == 1)
            
            # 重新排列序列：user token固定在位置0，items左填充
            reordered_seqs = torch.zeros_like(log_seqs)
            reordered_mask = torch.zeros_like(mask)
            
            # 优化：批量处理
            # 获取每个batch中的user token索引
            for b in range(batch_size):
                user_idx = torch.where(user_mask[b])[0]
                item_idx = torch.where(item_mask[b])[0]
                
                if len(user_idx) > 0:
                    # user token放在位置0
                    reordered_seqs[b, 0] = log_seqs[b, user_idx[0]]
                    reordered_mask[b, 0] = 2
                    
                    # items使用left-padding
                    if len(item_idx) > 0:
                        num_items = len(item_idx)
                        start_pos = maxlen - num_items
                        reordered_seqs[b, start_pos:] = log_seqs[b, item_idx]
                        reordered_mask[b, start_pos:] = 1
            
            # 处理time_diff（如果存在）
            if time_diff is not None:
                reordered_time_diff = torch.zeros_like(time_diff)
                for b in range(batch_size):
                    user_idx = torch.where(user_mask[b])[0]
                    item_idx = torch.where(item_mask[b])[0]
                    
                    if len(user_idx) > 0:
                        reordered_time_diff[b, 0] = time_diff[b, user_idx[0]]
                        
                        if len(item_idx) > 0:
                            num_items = len(item_idx)
                            start_pos = maxlen - num_items
                            reordered_time_diff[b, start_pos:] = time_diff[b, item_idx]
                
                time_diff = reordered_time_diff
            
            # 使用重新排列的序列
            log_seqs = reordered_seqs
            mask = reordered_mask
        
        seqs = self.feat2emb(log_seqs, seq_feature, mask=mask, include_user=True)
        seqs *= self.item_emb.embedding_dim**0.5
        
        # 【优化】位置编码：向量化计算
        if use_left_padding:
            # 为有效位置生成递增的位置编码
            poss = torch.zeros((batch_size, maxlen), dtype=torch.long, device=self.dev)
            valid_mask = mask != 0  # [batch_size, maxlen]
            
            # 批量计算位置编码
            for b in range(batch_size):
                valid_idx = torch.where(valid_mask[b])[0]
                if len(valid_idx) > 0:
                    poss[b, valid_idx] = torch.arange(1, len(valid_idx) + 1, device=self.dev)
        else:
            poss = torch.arange(1, maxlen + 1, device=self.dev).unsqueeze(0).expand(batch_size, -1).clone()
            poss *= log_seqs != 0
        
        seqs += self.pos_emb(poss)
        
        # 添加时间context embedding
        if time_diff is not None:
            time_diff = time_diff.to(self.dev).float()  # [batch_size, maxlen, 3]
            time_context_emb = self.time_dnn(time_diff)  # [batch_size, maxlen, hidden_units]
            seqs += time_context_emb
        
        # 【新增】添加点击行为embedding
        if next_action_type is not None:
            # 确保next_action_type在正确的设备上
            next_action_type = next_action_type.to(self.dev)
            # 转换action_type为embedding输入: exposure(0)->1, click(1)->2, padding->0
            action_input = torch.where(next_action_type == 1, 2, 1)
            action_input = torch.where(mask == 0, 0, action_input)  # padding位置设为0
            
            # 获取点击行为embedding并添加到序列特征中
            action_embs = self.action_emb(action_input)  # [batch_size, maxlen, action_emb_dim]
            action_embs = self.action_proj(action_embs)  # [batch_size, maxlen, hidden_units]
            seqs += action_embs * 0.1  # 使用较小的权重进行残差连接
        
        seqs = self.emb_dropout(seqs)

        maxlen = seqs.shape[1]
        ones_matrix = torch.ones((maxlen, maxlen), dtype=torch.bool, device=self.dev)
        attention_mask_tril = torch.tril(ones_matrix)
        attention_mask_pad = (mask != 0).to(self.dev)
        attention_mask = attention_mask_tril.unsqueeze(0) & attention_mask_pad.unsqueeze(1)

        for i in range(len(self.attention_layers)):
            if self.norm_first:
                x = self.attention_layernorms[i](seqs)
                # 【修改】传递time_diff到attention层
                mha_outputs, _ = self.attention_layers[i](x, x, x, attn_mask=attention_mask, time_diff=time_diff)
                seqs = seqs + mha_outputs
                seqs = seqs + self.forward_layers[i](self.forward_layernorms[i](seqs))
            else:
                # 【修改】传递time_diff到attention层
                mha_outputs, _ = self.attention_layers[i](seqs, seqs, seqs, attn_mask=attention_mask, time_diff=time_diff)
                seqs = self.attention_layernorms[i](seqs + mha_outputs)
                seqs = self.forward_layernorms[i](seqs + self.forward_layers[i](seqs))

        log_feats = self.last_layernorm(seqs)

        return log_feats

    def forward(
        self, user_item, pos_seqs, neg_seqs, mask, next_mask, next_action_type, seq_feature, pos_feature, neg_feature, time_diff=None
    ):
        """
        训练时调用，计算正负样本的embeddings用于InfoNCE loss
        
        Args:
            user_item: 用户序列ID
            pos_seqs: 正样本序列ID
            neg_seqs: 负样本序列ID
            mask: token类型掩码，1表示item token，2表示user token
            next_mask: 下一个token类型掩码，1表示item token，2表示user token
            next_action_type: 下一个token动作类型，0表示曝光，1表示点击
            seq_feature: 预处理后的序列特征tensor字典
            pos_feature: 预处理后的正样本特征tensor字典
            neg_feature: 预处理后的负样本特征tensor字典
            time_diff: 时间差特征 [batch_size, maxlen, 3]
        
        Returns:
            seq_embs: 序列embeddings，形状为 [batch_size, maxlen, hidden_units]
            pos_embs: 正样本embeddings，形状为 [batch_size, maxlen, hidden_units]  
            neg_embs: 负样本embeddings，形状为 [batch_size, maxlen, hidden_units]
            loss_mask: loss掩码，形状为 [batch_size, maxlen]
            click_logits: 点击预测logits (如果模型支持)
        """
        # 【修改】使用left-padding，user token固定在seq[0]，并传递点击信息
        log_feats = self.log2feats(user_item, mask, seq_feature, time_diff, next_action_type, use_left_padding=True)
        loss_mask = (next_mask == 1).to(self.dev)
        
        pos_embs = self.feat2emb(pos_seqs, pos_feature, include_user=False)
        neg_embs = self.feat2emb(neg_seqs, neg_feature, include_user=False)
        
        # Normalize embeddings for InfoNCE loss (cosine similarity)
        seq_embs = F.normalize(log_feats, p=2, dim=-1)
        pos_embs = F.normalize(pos_embs, p=2, dim=-1)
        neg_embs = F.normalize(neg_embs, p=2, dim=-1)
        
        # 返回基础结果（保持向后兼容）
        return seq_embs, pos_embs, neg_embs, loss_mask

    def predict(self, log_seqs, seq_feature, mask, time_diff=None):
        """
        计算用户序列的表征
        Args:
            log_seqs: 用户序列ID
            seq_feature: 预处理后的序列特征tensor字典
            mask: token类型掩码，1表示item token，2表示user token
            time_diff: 时间差特征 [batch_size, maxlen, 3]
        Returns:
            final_feat: 用户序列的表征，形状为 [batch_size, hidden_units]
        """
        # 【修改】使用left-padding，user token固定在seq[0]
        log_feats = self.log2feats(log_seqs, mask, seq_feature, time_diff, None, use_left_padding=True)
        
        final_feat = log_feats[:, -1, :]
        
        # Normalize for consistency with training (InfoNCE uses cosine similarity)
        final_feat = F.normalize(final_feat, p=2, dim=-1)
        
        return final_feat

    def _convert_feat_to_tensor_dict(self, feat_array):
        """
        Helper method to convert legacy feature format to tensor dictionary format
        Used for save_item_emb method compatibility
        
        Args:
            feat_array: Feature array where each element is a feature dictionary
            
        Returns:
            feat_tensors: Dictionary mapping feature_id to tensor values
        """
        if len(feat_array) == 0:
            return {}
            
        feat_tensors = {}
        
        # Get all feature IDs that are relevant for items
        item_feat_ids = (list(self.ITEM_SPARSE_FEAT.keys()) + 
                        list(self.ITEM_ARRAY_FEAT.keys()) + 
                        list(self.ITEM_CONTINUAL_FEAT) +
                        list(self.ITEM_EMB_FEAT.keys()))
            
        for feat_id in item_feat_ids:
            if feat_id in self.ITEM_ARRAY_FEAT:
                # Handle array features - need padding
                max_array_len = 0
                seq_len = len(feat_array)
                
                # Find max array length
                for i in range(seq_len):
                    if feat_array[i] is not None and feat_id in feat_array[i]:
                        item_data = feat_array[i][feat_id]
                        if isinstance(item_data, list):
                            max_array_len = max(max_array_len, len(item_data))
                
                if max_array_len == 0:
                    max_array_len = 1
                    
                # Create padded array
                feat_data = np.zeros((seq_len, max_array_len), dtype=np.int64)
                for i in range(seq_len):
                    if feat_array[i] is not None and feat_id in feat_array[i]:
                        item_data = feat_array[i][feat_id]
                        if isinstance(item_data, list) and len(item_data) > 0:
                            actual_len = min(len(item_data), max_array_len)
                            feat_data[i, :actual_len] = item_data[:actual_len]
                
                feat_tensors[feat_id] = torch.from_numpy(feat_data)
                
            elif feat_id in self.ITEM_EMB_FEAT:
                # Handle embedding features
                seq_len = len(feat_array)
                emb_shape = self.ITEM_EMB_FEAT[feat_id]
                feat_data = np.zeros((seq_len, emb_shape), dtype=np.float32)
                
                for i in range(seq_len):
                    if feat_array[i] is not None and feat_id in feat_array[i]:
                        emb_data = feat_array[i][feat_id]
                        if isinstance(emb_data, np.ndarray):
                            feat_data[i] = emb_data
                        elif isinstance(emb_data, list):
                            feat_data[i] = np.array(emb_data, dtype=np.float32)
                            
                feat_tensors[feat_id] = torch.from_numpy(feat_data)
                
            else:
                # Handle sparse and continual features
                seq_len = len(feat_array)
                if feat_id in self.ITEM_CONTINUAL_FEAT:
                    feat_data = np.zeros(seq_len, dtype=np.float32)
                else:
                    feat_data = np.zeros(seq_len, dtype=np.int64)
                    
                for i in range(seq_len):
                    if feat_array[i] is not None and feat_id in feat_array[i]:
                        feat_data[i] = feat_array[i][feat_id]
                        
                feat_tensors[feat_id] = torch.from_numpy(feat_data)
        
        return feat_tensors

    def save_item_emb(self, item_ids, retrieval_ids, feat_dict, save_path, batch_size=1024):
        """
        生成候选库item embedding，用于检索

        Args:
            item_ids: 候选item ID（re-id形式）
            retrieval_ids: 候选item ID（检索ID，从0开始编号，检索脚本使用）
            feat_dict: 训练集所有item特征字典，key为特征ID，value为特征值
            save_path: 保存路径
            batch_size: 批次大小
        """
        all_embs = []

        for start_idx in tqdm(range(0, len(item_ids), batch_size), desc="Saving item embeddings"):
            end_idx = min(start_idx + batch_size, len(item_ids))

            item_seq = torch.tensor(item_ids[start_idx:end_idx], device=self.dev).unsqueeze(0)
            batch_feat = []
            for i in range(start_idx, end_idx):
                batch_feat.append(feat_dict[i])

            # Convert to tensor dictionary format
            batch_feat_dict = self._convert_feat_to_tensor_dict(batch_feat)
            
            # Add batch dimension to the tensors
            batch_feat_dict = {k: v.unsqueeze(0) for k, v in batch_feat_dict.items()}

            batch_emb = self.feat2emb(item_seq, batch_feat_dict, include_user=False).squeeze(0)
            
            # Normalize for consistency with training
            batch_emb = F.normalize(batch_emb, p=2, dim=-1)
            
            all_embs.append(batch_emb.detach().cpu().numpy().astype(np.float32))

        # 合并所有批次的结果并保存
        final_ids = np.array(retrieval_ids, dtype=np.uint64).reshape(-1, 1)
        final_embs = np.concatenate(all_embs, axis=0)
        save_emb(final_embs, Path(save_path, 'embedding.fbin'))
        save_emb(final_ids, Path(save_path, 'id.u64bin'))
