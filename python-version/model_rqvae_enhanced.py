"""
Enhanced model with RQ-VAE integration for improved semantic representation
将RQ-VAE与Enhanced模型结合，提升语义表示能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import json
import pickle
from tqdm import tqdm

from model_enhanced import EnhancedModel, ContrastiveActionModel
from model_rqvae import RQVAE
from dataset import load_mm_emb


class RQVAESemanticProcessor:
    """
    RQ-VAE语义处理器，负责训练RQ-VAE并生成语义ID
    """
    
    def __init__(self, data_path, feature_ids, device='cuda'):
        self.data_path = Path(data_path)
        self.feature_ids = feature_ids
        self.device = device
        self.rqvae_models = {}
        self.semantic_mappings = {}
        
    def train_rqvae_for_feature(self, feature_id, config):
        """
        为特定特征ID训练RQ-VAE模型
        """
        print(f"Training RQ-VAE for feature {feature_id}...")
        
        # 加载多模态embedding数据
        mm_emb_dict = load_mm_emb(self.data_path / "creative_emb", [feature_id])
        emb_data = list(mm_emb_dict[feature_id].values())
        item_ids = list(mm_emb_dict[feature_id].keys())
        
        # 转换为tensor
        emb_tensor = torch.stack([torch.tensor(emb, dtype=torch.float32) for emb in emb_data])
        emb_tensor = emb_tensor.to(self.device)
        
        # 创建RQ-VAE模型
        input_dim = emb_tensor.shape[1]
        rqvae = RQVAE(
            input_dim=input_dim,
            hidden_channels=config.get('hidden_channels', [512, 256]),
            latent_dim=config.get('latent_dim', 128),
            num_codebooks=config.get('num_codebooks', 2),
            codebook_size=config.get('codebook_size', [256, 256]),
            shared_codebook=config.get('shared_codebook', False),
            kmeans_method=config.get('kmeans_method', 'kmeans'),
            kmeans_iters=config.get('kmeans_iters', 100),
            distances_method=config.get('distances_method', 'l2'),
            loss_beta=config.get('loss_beta', 0.25),
            device=self.device
        ).to(self.device)
        
        # 训练RQ-VAE
        optimizer = torch.optim.Adam(rqvae.parameters(), lr=config.get('lr', 0.001))
        
        for epoch in range(config.get('epochs', 50)):
            rqvae.train()
            
            # 简单的批次训练
            batch_size = config.get('batch_size', 256)
            total_loss = 0
            num_batches = 0
            
            for i in range(0, len(emb_tensor), batch_size):
                batch_emb = emb_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                x_hat, semantic_ids, recon_loss, rqvae_loss, total_loss_batch = rqvae(batch_emb)
                total_loss_batch.backward()
                optimizer.step()
                
                total_loss += total_loss_batch.item()
                num_batches += 1
            
            if epoch % 10 == 0:
                avg_loss = total_loss / num_batches
                print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")
        
        # 生成所有item的语义ID
        rqvae.eval()
        with torch.no_grad():
            semantic_ids = rqvae._get_codebook(emb_tensor)
        
        # 创建item_id到语义ID的映射
        semantic_mapping = {}
        for i, item_id in enumerate(item_ids):
            # 将多个codebook的ID组合成一个复合ID
            semantic_id = semantic_ids[i].cpu().numpy()
            # 将多维语义ID编码为单一ID
            composite_id = 0
            for j, sid in enumerate(semantic_id):
                composite_id += sid * (max(config['codebook_size']) ** j)
            semantic_mapping[item_id] = int(composite_id)
        
        self.rqvae_models[feature_id] = rqvae
        self.semantic_mappings[feature_id] = semantic_mapping
        
        print(f"RQ-VAE training completed for feature {feature_id}")
        print(f"Generated {len(semantic_mapping)} semantic IDs")
        
        return semantic_mapping
    
    def save_semantic_mappings(self, save_path):
        """保存语义ID映射"""
        with open(save_path, 'wb') as f:
            pickle.dump(self.semantic_mappings, f)
        print(f"Semantic mappings saved to {save_path}")
    
    def load_semantic_mappings(self, load_path):
        """加载语义ID映射"""
        with open(load_path, 'rb') as f:
            self.semantic_mappings = pickle.load(f)
        print(f"Semantic mappings loaded from {load_path}")


class RQVAEEnhancedModel(EnhancedModel):
    """
    集成RQ-VAE语义ID的增强模型
    """
    
    def __init__(self, usernum, itemnum, feat_statistics, feat_types, args, semantic_mappings=None):
        # 更新特征统计信息，添加语义ID特征
        if semantic_mappings:
            self._add_semantic_features(feat_statistics, feat_types, semantic_mappings, args)
        
        super(RQVAEEnhancedModel, self).__init__(usernum, itemnum, feat_statistics, feat_types, args)
        
        self.semantic_mappings = semantic_mappings or {}
        self.use_semantic_features = len(self.semantic_mappings) > 0
        
        if self.use_semantic_features:
            # 语义特征融合层
            self.semantic_fusion = nn.ModuleDict()
            for feat_id in self.semantic_mappings.keys():
                semantic_feat_id = f"semantic_{feat_id}"
                if semantic_feat_id in feat_statistics:
                    self.semantic_fusion[feat_id] = nn.Sequential(
                        nn.Linear(args.hidden_units * 2, args.hidden_units),
                        nn.ReLU(),
                        nn.Dropout(args.dropout_rate)
                    )
    
    def _add_semantic_features(self, feat_statistics, feat_types, semantic_mappings, args):
        """添加语义ID特征到特征统计中"""
        for feat_id, mapping in semantic_mappings.items():
            semantic_feat_id = f"semantic_{feat_id}"
            # 计算语义ID的最大值作为vocabulary size
            max_semantic_id = max(mapping.values()) if mapping else 0
            feat_statistics[semantic_feat_id] = max_semantic_id + 1
            
            # 添加到item sparse特征中
            if 'item_sparse' not in feat_types:
                feat_types['item_sparse'] = []
            feat_types['item_sparse'].append(semantic_feat_id)
            
            print(f"Added semantic feature {semantic_feat_id} with vocab size {max_semantic_id + 1}")
    
    def _enhance_features_with_semantics(self, item_ids, features):
        """
        使用语义ID增强特征
        """
        if not self.use_semantic_features:
            return features
        
        enhanced_features = []
        
        for batch_idx, batch_features in enumerate(features):
            enhanced_batch = []
            
            for seq_idx, feat_dict in enumerate(batch_features):
                enhanced_feat = feat_dict.copy()
                
                # 获取当前item的ID
                if batch_idx < len(item_ids) and seq_idx < len(item_ids[batch_idx]):
                    item_id = item_ids[batch_idx][seq_idx]
                    
                    # 为每个语义特征添加语义ID
                    for feat_id, mapping in self.semantic_mappings.items():
                        semantic_feat_id = f"semantic_{feat_id}"
                        
                        # 查找item_id对应的语义ID
                        if item_id in mapping:
                            enhanced_feat[semantic_feat_id] = mapping[item_id]
                        else:
                            enhanced_feat[semantic_feat_id] = 0  # 默认值
                
                enhanced_batch.append(enhanced_feat)
            enhanced_features.append(enhanced_batch)
        
        return enhanced_features
    
    def feat2emb(self, log_seqs, seq_feature, mask=None, include_user=True):
        """
        重写特征到embedding的转换，集成语义特征
        """
        # 先获取原始的embedding
        original_emb = super().feat2emb(log_seqs, seq_feature, mask, include_user)
        
        if not self.use_semantic_features:
            return original_emb
        
        # 增强特征
        enhanced_features = self._enhance_features_with_semantics(log_seqs.cpu().numpy(), seq_feature)
        
        # 获取增强后的embedding
        enhanced_emb = super().feat2emb(log_seqs, enhanced_features, mask, include_user)
        
        # 语义特征融合
        batch_size, seq_len, hidden_dim = original_emb.shape
        fused_emb = original_emb
        
        for feat_id in self.semantic_mappings.keys():
            if feat_id in self.semantic_fusion:
                # 提取语义特征的embedding部分
                semantic_feat_id = f"semantic_{feat_id}"
                if semantic_feat_id in self.sparse_emb:
                    # 获取语义embedding
                    semantic_emb = torch.zeros_like(original_emb)
                    
                    for batch_idx in range(batch_size):
                        for seq_idx in range(seq_len):
                            if batch_idx < len(enhanced_features) and seq_idx < len(enhanced_features[batch_idx]):
                                feat_dict = enhanced_features[batch_idx][seq_idx]
                                if semantic_feat_id in feat_dict:
                                    semantic_id = feat_dict[semantic_feat_id]
                                    semantic_emb[batch_idx, seq_idx] = self.sparse_emb[semantic_feat_id](
                                        torch.tensor(semantic_id, device=self.dev)
                                    )
                    
                    # 融合原始特征和语义特征
                    combined = torch.cat([fused_emb, semantic_emb], dim=-1)
                    fused_emb = self.semantic_fusion[feat_id](combined)
        
        return fused_emb


class RQVAEContrastiveModel(ContrastiveActionModel):
    """
    集成RQ-VAE的对比学习模型
    """
    
    def __init__(self, usernum, itemnum, feat_statistics, feat_types, args, semantic_mappings=None):
        # 添加语义特征
        if semantic_mappings:
            self._add_semantic_features(feat_statistics, feat_types, semantic_mappings, args)
        
        super(RQVAEContrastiveModel, self).__init__(usernum, itemnum, feat_statistics, feat_types, args)
        
        self.semantic_mappings = semantic_mappings or {}
        self.use_semantic_features = len(self.semantic_mappings) > 0
        
        if self.use_semantic_features:
            # 语义对比学习头
            self.semantic_contrastive_head = nn.Sequential(
                nn.Linear(args.hidden_units, args.hidden_units // 2),
                nn.ReLU(),
                nn.Linear(args.hidden_units // 2, args.hidden_units // 4)
            )
    
    def _add_semantic_features(self, feat_statistics, feat_types, semantic_mappings, args):
        """添加语义ID特征到特征统计中"""
        for feat_id, mapping in semantic_mappings.items():
            semantic_feat_id = f"semantic_{feat_id}"
            max_semantic_id = max(mapping.values()) if mapping else 0
            feat_statistics[semantic_feat_id] = max_semantic_id + 1
            
            if 'item_sparse' not in feat_types:
                feat_types['item_sparse'] = []
            feat_types['item_sparse'].append(semantic_feat_id)
    
    def semantic_contrastive_loss(self, representations, semantic_ids, temperature=0.1):
        """
        基于语义ID的对比学习损失
        """
        if not self.use_semantic_features:
            return torch.tensor(0.0, device=representations.device, requires_grad=True)
        
        # 投影到对比学习空间
        proj_repr = self.semantic_contrastive_head(representations)
        proj_repr = F.normalize(proj_repr, dim=-1)
        
        # 计算相似度矩阵
        sim_matrix = torch.matmul(proj_repr, proj_repr.T) / temperature
        
        # 创建正样本mask（相同语义ID的样本）
        semantic_ids = semantic_ids.view(-1)
        pos_mask = (semantic_ids.unsqueeze(0) == semantic_ids.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0)  # 排除自己
        
        # InfoNCE损失
        exp_sim = torch.exp(sim_matrix)
        pos_sim = (exp_sim * pos_mask).sum(dim=1)
        all_sim = exp_sim.sum(dim=1)
        
        loss = -torch.log(pos_sim / (all_sim + 1e-8) + 1e-8).mean()
        
        return loss


def create_rqvae_enhanced_model(usernum, itemnum, feat_statistics, feat_types, args, 
                               data_path=None, use_pretrained_semantic=True):
    """
    创建集成RQ-VAE的增强模型
    """
    semantic_mappings = None
    
    if data_path and use_pretrained_semantic:
        # 尝试加载预训练的语义映射
        semantic_path = Path(data_path) / "semantic_mappings.pkl"
        if semantic_path.exists():
            processor = RQVAESemanticProcessor(data_path, args.mm_emb_id)
            processor.load_semantic_mappings(semantic_path)
            semantic_mappings = processor.semantic_mappings
            print("Loaded pretrained semantic mappings")
        else:
            print("No pretrained semantic mappings found, training RQ-VAE...")
            # 训练RQ-VAE并生成语义映射
            processor = RQVAESemanticProcessor(data_path, args.mm_emb_id)
            
            # RQ-VAE配置
            rqvae_config = {
                'hidden_channels': [512, 256],
                'latent_dim': 128,
                'num_codebooks': 2,
                'codebook_size': [256, 256],
                'shared_codebook': False,
                'kmeans_method': 'kmeans',
                'kmeans_iters': 100,
                'distances_method': 'l2',
                'loss_beta': 0.25,
                'lr': 0.001,
                'epochs': 50,
                'batch_size': 256
            }
            
            # 为每个多模态特征训练RQ-VAE
            for feat_id in args.mm_emb_id:
                processor.train_rqvae_for_feature(feat_id, rqvae_config)
            
            # 保存语义映射
            processor.save_semantic_mappings(semantic_path)
            semantic_mappings = processor.semantic_mappings
    
    # 根据模型类型创建相应的模型
    if args.model_type == 'rqvae_enhanced':
        model = RQVAEEnhancedModel(usernum, itemnum, feat_statistics, feat_types, args, semantic_mappings)
    elif args.model_type == 'rqvae_contrastive':
        model = RQVAEContrastiveModel(usernum, itemnum, feat_statistics, feat_types, args, semantic_mappings)
    else:
        # 默认使用RQ-VAE增强模型
        model = RQVAEEnhancedModel(usernum, itemnum, feat_statistics, feat_types, args, semantic_mappings)
    
    return model