"""
Enhanced model with action-type awareness for better click prediction.
区分曝光和点击样本的增强模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from model import BaselineModel, FlashMultiHeadAttention, PointWiseFeedForward


class ActionAwareTransformerBlock(nn.Module):
    """
    Action-aware Transformer block that differentiates exposure and click behaviors
    """
    def __init__(self, hidden_units, num_heads, dropout_rate, norm_first=False):
        super(ActionAwareTransformerBlock, self).__init__()
        
        self.attention = FlashMultiHeadAttention(hidden_units, num_heads, dropout_rate)
        self.feed_forward = PointWiseFeedForward(hidden_units, dropout_rate)
        self.norm1 = nn.LayerNorm(hidden_units, eps=1e-8)
        self.norm2 = nn.LayerNorm(hidden_units, eps=1e-8)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.norm_first = norm_first
        
        # Action-aware components
        self.action_embedding = nn.Embedding(3, hidden_units)  # 0: padding, 1: exposure, 2: click
        self.action_gate = nn.Linear(hidden_units, hidden_units)
        
    def forward(self, inputs, attention_mask, action_types):
        """
        Args:
            inputs: [batch_size, seq_len, hidden_units]
            attention_mask: [batch_size, seq_len]
            action_types: [batch_size, seq_len] - 0: padding, 1: exposure, 2: click
        """
        # Action-aware enhancement
        action_embs = self.action_embedding(action_types)
        action_weights = torch.sigmoid(self.action_gate(action_embs))
        
        # Apply action-aware weighting
        enhanced_inputs = inputs + action_weights * action_embs
        
        if self.norm_first:
            # Pre-norm
            normed = self.norm1(enhanced_inputs)
            attn_output, _ = self.attention(normed, normed, normed, attention_mask)
            attn_output = self.dropout(attn_output)
            attn_output = enhanced_inputs + attn_output
            
            normed = self.norm2(attn_output)
            ff_output = self.feed_forward(normed)
            ff_output = self.dropout(ff_output)
            output = attn_output + ff_output
        else:
            # Post-norm
            attn_output, _ = self.attention(enhanced_inputs, enhanced_inputs, enhanced_inputs, attention_mask)
            attn_output = self.dropout(attn_output)
            attn_output = self.norm1(enhanced_inputs + attn_output)
            
            ff_output = self.feed_forward(attn_output)
            ff_output = self.dropout(ff_output)
            output = self.norm2(attn_output + ff_output)
            
        return output


class EnhancedModel(BaselineModel):
    """
    Enhanced model that distinguishes between exposure and click behaviors
    """
    
    def __init__(self, usernum, itemnum, feat_statistics, feat_types, args):
        super(EnhancedModel, self).__init__(usernum, itemnum, feat_statistics, feat_types, args)
        
        # Action-aware transformer blocks (replace the original ones)
        self.action_aware_blocks = nn.ModuleList([
            ActionAwareTransformerBlock(args.hidden_units, args.num_heads, args.dropout_rate, args.norm_first)
            for _ in range(args.num_blocks)
        ])
        
        # Click prediction head
        self.click_predictor = nn.Sequential(
            nn.Linear(args.hidden_units, args.hidden_units // 2),
            nn.ReLU(),
            nn.Dropout(args.dropout_rate),
            nn.Linear(args.hidden_units // 2, 1)
        )
        
        # Behavior-aware attention weights
        self.behavior_attention = nn.MultiheadAttention(
            embed_dim=args.hidden_units,
            num_heads=args.num_heads,
            dropout=args.dropout_rate,
            batch_first=True
        )
        
    def log2feats_enhanced(self, log_seqs, mask, seq_feature, action_types):
        """
        Enhanced sequence encoding with action-type awareness
        
        Args:
            log_seqs: [batch_size, maxlen+1]
            mask: [batch_size, maxlen+1] - 1: item, 2: user
            seq_feature: list of feature dicts
            action_types: [batch_size, maxlen+1] - 0: exposure, 1: click
        """
        seqs = self.feat2emb(log_seqs, seq_feature, mask=mask, include_user=True)
        seqs *= self.item_emb.embedding_dim ** 0.5
        batch_size, maxlen = log_seqs.shape
        poss = torch.arange(1, maxlen + 1, device=self.dev).unsqueeze(0).expand(batch_size, -1).clone()
        poss *= log_seqs != 0
        seqs += self.pos_emb(poss)
        seqs = self.emb_dropout(seqs)

        maxlen = seqs.shape[1]
        ones_matrix = torch.ones((maxlen, maxlen), dtype=torch.bool, device=self.dev)
        attention_mask_tril = torch.tril(ones_matrix)
        attention_mask_pad = (mask != 0).to(self.dev)
        attention_mask = attention_mask_tril.unsqueeze(0) & attention_mask_pad.unsqueeze(1)
        
        # Convert action_types: 0->1 (exposure), 1->2 (click), padding->0
        action_mask = (log_seqs != 0).long()  # 1 for valid positions, 0 for padding
        enhanced_action_types = action_types * action_mask + action_mask  # exposure=1, click=2, padding=0
        
        # Apply action-aware transformer blocks
        for block in self.action_aware_blocks:
            seqs = block(seqs, attention_mask, enhanced_action_types)

        log_feats = self.last_layernorm(seqs)
        return log_feats
    
    def forward(self, user_item, pos_seqs, neg_seqs, mask, next_mask, next_action_type, seq_feature, pos_feature, neg_feature):
        """
        Enhanced forward pass with action-type awareness
        """
        # Get action types for the sequence (shift by 1 to align with sequence)
        batch_size, seq_len = user_item.shape
        seq_action_types = torch.zeros_like(user_item)
        
        # Fill action types for the sequence based on next_action_type
        for i in range(seq_len - 1):
            seq_action_types[:, i] = next_action_type[:, i]
        
        # Enhanced sequence encoding
        log_feats = self.log2feats_enhanced(user_item, mask, seq_feature, seq_action_types)
        
        # Behavior-aware attention pooling
        click_mask = (seq_action_types == 1).float().unsqueeze(-1)  # Focus on click behaviors
        exposure_mask = (seq_action_types == 0).float().unsqueeze(-1)  # Exposure behaviors
        
        # Weighted combination: give more importance to click behaviors
        click_weight = 2.0
        exposure_weight = 1.0
        behavior_weights = click_weight * click_mask + exposure_weight * exposure_mask
        behavior_weights = behavior_weights / (behavior_weights.sum(dim=1, keepdim=True) + 1e-8)
        
        # Apply behavior-aware weighting
        weighted_feats = log_feats * behavior_weights
        
        loss_mask = (next_mask == 1).to(self.dev)

        pos_embs = self.feat2emb(pos_seqs, pos_feature, include_user=False)
        neg_embs = self.feat2emb(neg_seqs, neg_feature, include_user=False)

        # Use weighted features for prediction
        pos_logits = (weighted_feats * pos_embs).sum(dim=-1)
        neg_logits = (weighted_feats * neg_embs).sum(dim=-1)
        
        # Apply click prediction head for additional signal
        click_scores = self.click_predictor(weighted_feats).squeeze(-1)
        
        # Combine logits with click prediction
        pos_logits = pos_logits + 0.1 * click_scores  # Small weight to avoid overwhelming
        neg_logits = neg_logits + 0.1 * click_scores
        
        pos_logits = pos_logits * loss_mask
        neg_logits = neg_logits * loss_mask

        return pos_logits, neg_logits
    
    def predict(self, log_seqs, seq_feature, mask, action_types=None):
        """
        Enhanced prediction with action-type awareness
        """
        if action_types is None:
            # If no action types provided, assume all are clicks (more conservative)
            action_types = torch.ones_like(log_seqs)
        
        log_feats = self.log2feats_enhanced(log_seqs, mask, seq_feature, action_types)
        
        # Focus on the last position
        final_feat = log_feats[:, -1, :]
        
        return final_feat


class ContrastiveActionModel(EnhancedModel):
    """
    Model that uses contrastive learning specifically for action-aware representation
    """
    
    def __init__(self, usernum, itemnum, feat_statistics, feat_types, args):
        super(ContrastiveActionModel, self).__init__(usernum, itemnum, feat_statistics, feat_types, args)
        
        # Separate encoders for different behaviors
        self.click_encoder = nn.Linear(args.hidden_units, args.hidden_units)
        self.exposure_encoder = nn.Linear(args.hidden_units, args.hidden_units)
        
        # Contrastive projection heads
        self.click_projection = nn.Sequential(
            nn.Linear(args.hidden_units, args.hidden_units // 2),
            nn.ReLU(),
            nn.Linear(args.hidden_units // 2, args.hidden_units // 4)
        )
        
        self.exposure_projection = nn.Sequential(
            nn.Linear(args.hidden_units, args.hidden_units // 2),
            nn.ReLU(),
            nn.Linear(args.hidden_units // 2, args.hidden_units // 4)
        )
        
    def get_behavior_representations(self, log_feats, action_types):
        """
        Get separate representations for click and exposure behaviors
        """
        click_mask = (action_types == 1).float().unsqueeze(-1)
        exposure_mask = (action_types == 0).float().unsqueeze(-1)
        
        # Separate encoding
        click_feats = self.click_encoder(log_feats) * click_mask
        exposure_feats = self.exposure_encoder(log_feats) * exposure_mask
        
        # Project to contrastive space
        click_proj = self.click_projection(click_feats)
        exposure_proj = self.exposure_projection(exposure_feats)
        
        return click_proj, exposure_proj, click_mask, exposure_mask
    
    def contrastive_loss(self, click_proj, exposure_proj, click_mask, exposure_mask, temperature=0.1):
        """
        Contrastive loss between click and exposure behaviors
        """
        batch_size, seq_len, dim = click_proj.shape
        
        # Get valid click and exposure representations
        click_valid = click_mask.squeeze(-1).bool()
        exposure_valid = exposure_mask.squeeze(-1).bool()
        
        if not click_valid.any() or not exposure_valid.any():
            return torch.tensor(0.0, device=click_proj.device, requires_grad=True)
        
        # Flatten and get valid representations
        click_reps = click_proj[click_valid]  # [num_clicks, dim]
        exposure_reps = exposure_proj[exposure_valid]  # [num_exposures, dim]
        
        # Normalize
        click_reps = F.normalize(click_reps, dim=-1)
        exposure_reps = F.normalize(exposure_reps, dim=-1)
        
        # Compute similarities
        click_sim = torch.matmul(click_reps, click_reps.T) / temperature
        exposure_sim = torch.matmul(exposure_reps, exposure_reps.T) / temperature
        cross_sim = torch.matmul(click_reps, exposure_reps.T) / temperature
        
        # InfoNCE loss: clicks should be similar to clicks, different from exposures
        click_labels = torch.arange(click_reps.size(0), device=click_proj.device)
        
        # Positive: click-click similarity, Negative: click-exposure similarity
        if cross_sim.size(1) > 0:
            logits = torch.cat([click_sim, cross_sim], dim=1)
            loss = F.cross_entropy(logits, click_labels)
        else:
            loss = torch.tensor(0.0, device=click_proj.device, requires_grad=True)
        
        return loss