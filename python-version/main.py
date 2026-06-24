"""
Training script with InfoNCE Loss and Action-Aware Models for click prediction.

Model Types:
- enhanced: Action-aware model that differentiates exposure and click behaviors (DEFAULT)
- contrastive: Enhanced model with additional contrastive learning between behaviors
- rqvae_enhanced: Enhanced model with RQ-VAE semantic features (RECOMMENDED for higher accuracy)
- rqvae_contrastive: Contrastive model with RQ-VAE semantic features and semantic contrastive learning
- baseline: Original model without action-type awareness

Usage examples:
1. Train with enhanced action-aware model (default):
   python main.py

2. Train with RQ-VAE enhanced model (recommended for best accuracy):
   python main.py --model_type rqvae_enhanced

3. Train with RQ-VAE contrastive model (advanced):
   python main.py --model_type rqvae_contrastive --semantic_contrastive_weight 0.1

4. Train with contrastive action model:
   python main.py --model_type contrastive

5. Train with original baseline model:
   python main.py --model_type baseline

4. Use BCE loss instead of InfoNCE:
   python main.py --use_bce_only

5. Mixed loss with custom weights:
   python main.py --use_mixed_loss --infonce_weight 0.5

6. Use custom data path:
   python main.py --data_path ./your_custom_data_path

7. Adjust action contrastive weight for contrastive model:
   python main.py --model_type contrastive --action_contrastive_weight 0.05

8. Enable gradient clipping and monitoring:
   python main.py --clip_grad_norm 0.5 --log_grad_norm

9. Disable gradient clipping:
   python main.py --clip_grad_norm 0

Environment variables (optional):
- TRAIN_DATA_PATH: Path to training data
- TRAIN_LOG_PATH: Path to save logs
- TRAIN_TF_EVENTS_PATH: Path to save tensorboard events  
- TRAIN_CKPT_PATH: Path to save checkpoints
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import MyDataset
from model import BaselineModel
from model_enhanced import EnhancedModel, ContrastiveActionModel
from model_rqvae_enhanced import create_rqvae_enhanced_model, RQVAEEnhancedModel, RQVAEContrastiveModel


def infonce_loss(query, positive, negatives, temperature=0.1):
    """
    InfoNCE Loss implementation for contrastive learning
    
    Args:
        query: Query embeddings [batch_size, hidden_dim]
        positive: Positive sample embeddings [batch_size, hidden_dim]
        negatives: Negative sample embeddings [batch_size, hidden_dim]
        temperature: Temperature parameter for scaling
    
    Returns:
        InfoNCE loss value
    """
    # Normalize embeddings
    query = F.normalize(query, dim=-1)
    positive = F.normalize(positive, dim=-1)
    negatives = F.normalize(negatives, dim=-1)
    
    # Calculate positive similarity
    pos_sim = torch.sum(query * positive, dim=-1) / temperature
    
    # Calculate negative similarity
    neg_sim = torch.sum(query * negatives, dim=-1) / temperature
    
    # Combine positive and negative similarities
    logits = torch.stack([pos_sim, neg_sim], dim=1)
    
    # Positive samples have label 0
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=query.device)
    
    return F.cross_entropy(logits, labels)


def get_args():
    parser = argparse.ArgumentParser()

    # Train params
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--maxlen', default=101, type=int)

    # Baseline Model construction
    parser.add_argument('--hidden_units', default=64, type=int)
    parser.add_argument('--num_blocks', default=2, type=int)
    parser.add_argument('--num_epochs', default=5, type=int)
    parser.add_argument('--num_heads', default=4, type=int)
    parser.add_argument('--dropout_rate', default=0.2, type=float)
    parser.add_argument('--l2_emb', default=0.0, type=float)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--inference_only', action='store_true')
    parser.add_argument('--state_dict_path', default=None, type=str)
    parser.add_argument('--norm_first', action='store_true')

    # Model selection
    parser.add_argument('--model_type', default='enhanced', type=str, 
                       choices=['baseline', 'enhanced', 'contrastive', 'rqvae_enhanced', 'rqvae_contrastive'],
                       help='Model type: baseline, enhanced (action-aware), contrastive, rqvae_enhanced, or rqvae_contrastive')
    
    # Loss function params (InfoNCE is default)
    parser.add_argument('--use_bce_only', action='store_true', help='Use only BCE loss instead of InfoNCE (default)')
    parser.add_argument('--use_mixed_loss', action='store_true', help='Use both BCE and InfoNCE loss')
    parser.add_argument('--infonce_temperature', default=0.1, type=float, help='Temperature for InfoNCE loss')
    parser.add_argument('--infonce_weight', default=1.0, type=float, help='Weight for InfoNCE loss when combining with BCE')
    
    # Action-aware model params
    parser.add_argument('--action_contrastive_weight', default=0.1, type=float, 
                       help='Weight for action contrastive loss')
    
    # Training stability params
    parser.add_argument('--clip_grad_norm', default=1.0, type=float, 
                       help='Maximum gradient norm for clipping (0 to disable)')
    parser.add_argument('--log_grad_norm', action='store_true', 
                       help='Log gradient norm for monitoring')
    
    # RQ-VAE params
    parser.add_argument('--use_pretrained_semantic', action='store_true', default=True,
                       help='Use pretrained semantic mappings if available')
    parser.add_argument('--semantic_contrastive_weight', default=0.1, type=float,
                       help='Weight for semantic contrastive loss')

    # Path configuration
    parser.add_argument('--data_path', default='./TencentGR_1k', type=str, help='Path to training data')
    parser.add_argument('--log_path', default='./logs', type=str, help='Path to save training logs')
    parser.add_argument('--tf_events_path', default='./tf_events', type=str, help='Path to save tensorboard events')
    parser.add_argument('--ckpt_path', default='./checkpoints', type=str, help='Path to save model checkpoints')

    # MMemb Feature ID
    parser.add_argument('--mm_emb_id', nargs='+', default=['81'], type=str, choices=[str(s) for s in range(81, 87)])

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = get_args()
    
    # Use command line arguments or environment variables, with fallback defaults
    train_log_path = os.environ.get('TRAIN_LOG_PATH', args.log_path)
    train_tf_events_path = os.environ.get('TRAIN_TF_EVENTS_PATH', args.tf_events_path)
    train_data_path = os.environ.get('TRAIN_DATA_PATH', args.data_path)
    train_ckpt_path = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_path)
    
    Path(train_log_path).mkdir(parents=True, exist_ok=True)
    Path(train_tf_events_path).mkdir(parents=True, exist_ok=True)
    Path(train_ckpt_path).mkdir(parents=True, exist_ok=True)
    
    log_file = open(Path(train_log_path, 'train.log'), 'w')
    writer = SummaryWriter(train_tf_events_path)
    data_path = train_data_path
    
    # Check if data path exists
    if not os.path.exists(data_path):
        print(f"Warning: Data path '{data_path}' does not exist. Please check your data path.")
        print("You can specify the data path using --data_path argument or TRAIN_DATA_PATH environment variable.")
    
    print(f"Using paths:")
    print(f"  Data: {data_path}")
    print(f"  Logs: {train_log_path}")
    print(f"  TensorBoard: {train_tf_events_path}")
    print(f"  Checkpoints: {train_ckpt_path}")
    print(f"  Model type: {args.model_type}")
    print(f"  Loss function: {'InfoNCE (default)' if not args.use_bce_only else 'BCE only'}")
    if args.use_mixed_loss:
        print(f"  Using mixed loss with InfoNCE weight: {args.infonce_weight}")
    if args.model_type == 'contrastive':
        print(f"  Action contrastive weight: {args.action_contrastive_weight}")

    dataset = MyDataset(data_path, args)
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [0.9, 0.1])
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=dataset.collate_fn
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn
    )
    usernum, itemnum = dataset.usernum, dataset.itemnum
    feat_statistics, feat_types = dataset.feat_statistics, dataset.feature_types

    # Select model based on type
    if args.model_type == 'baseline':
        model = BaselineModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)
    elif args.model_type == 'enhanced':
        model = EnhancedModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)
    elif args.model_type == 'contrastive':
        model = ContrastiveActionModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)
    elif args.model_type in ['rqvae_enhanced', 'rqvae_contrastive']:
        model = create_rqvae_enhanced_model(
            usernum, itemnum, feat_statistics, feat_types, args, 
            data_path=data_path, use_pretrained_semantic=args.use_pretrained_semantic
        ).to(args.device)
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    
    print(f"Using model: {args.model_type}")

    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except Exception:
            pass

    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0
    model.user_emb.weight.data[0, :] = 0

    for k in model.sparse_emb:
        model.sparse_emb[k].weight.data[0, :] = 0

    epoch_start_idx = 1

    if args.state_dict_path is not None:
        try:
            model.load_state_dict(torch.load(args.state_dict_path, map_location=torch.device(args.device)))
            tail = args.state_dict_path[args.state_dict_path.find('epoch=') + 6 :]
            epoch_start_idx = int(tail[: tail.find('.')]) + 1
        except:
            print('failed loading state_dicts, pls check file path: ', end="")
            print(args.state_dict_path)
            raise RuntimeError('failed loading state_dicts, pls check file path!')

    bce_criterion = torch.nn.BCEWithLogitsLoss(reduction='mean')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))

    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    global_step = 0
    print("Start training")
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        model.train()
        if args.inference_only:
            break
        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)
            pos_logits, neg_logits = model(
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat
            )
            
            optimizer.zero_grad()
            indices = np.where(next_token_type == 1)
            
            if args.use_bce_only:
                # Original BCE loss only
                pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                    neg_logits.shape, device=args.device
                )
                loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                loss += bce_criterion(neg_logits[indices], neg_labels[indices])
            else:
                # Default: Use InfoNCE loss (with optional mixing)
                if args.model_type == 'baseline':
                    log_feats = model.log2feats(seq, token_type, seq_feat)
                else:
                    # Enhanced models use action-aware encoding
                    batch_size, seq_len = seq.shape
                    seq_action_types = torch.zeros_like(seq)
                    for i in range(seq_len - 1):
                        seq_action_types[:, i] = next_action_type[:, i]
                    log_feats = model.log2feats_enhanced(seq, token_type, seq_feat, seq_action_types)
                
                pos_embs = model.feat2emb(pos, pos_feat, include_user=False)
                neg_embs = model.feat2emb(neg, neg_feat, include_user=False)
                
                # Apply mask to get valid positions
                loss_mask = (next_token_type == 1).to(args.device)
                valid_indices = loss_mask.bool()
                
                if valid_indices.any():
                    query_embs = log_feats[valid_indices]
                    pos_embs_valid = pos_embs[valid_indices]
                    neg_embs_valid = neg_embs[valid_indices]
                    
                    infonce_loss_val = infonce_loss(query_embs, pos_embs_valid, neg_embs_valid, args.infonce_temperature)
                else:
                    infonce_loss_val = torch.tensor(0.0, device=args.device, requires_grad=True)
                
                # Add action contrastive loss for contrastive model
                action_contrastive_loss_val = torch.tensor(0.0, device=args.device, requires_grad=True)
                if args.model_type == 'contrastive' and hasattr(model, 'get_behavior_representations'):
                    batch_size, seq_len = seq.shape
                    seq_action_types = torch.zeros_like(seq)
                    for i in range(seq_len - 1):
                        seq_action_types[:, i] = next_action_type[:, i]
                    
                    click_proj, exposure_proj, click_mask, exposure_mask = model.get_behavior_representations(
                        log_feats, seq_action_types
                    )
                    action_contrastive_loss_val = model.contrastive_loss(
                        click_proj, exposure_proj, click_mask, exposure_mask, args.infonce_temperature
                    )
                
                # Add semantic contrastive loss for RQ-VAE models
                semantic_contrastive_loss_val = torch.tensor(0.0, device=args.device, requires_grad=True)
                if args.model_type == 'rqvae_contrastive' and hasattr(model, 'semantic_contrastive_loss'):
                    # 使用item序列作为语义ID（简化版本）
                    semantic_ids = seq[next_token_type == 1]
                    if len(semantic_ids) > 0:
                        valid_log_feats = log_feats[next_token_type == 1]
                        semantic_contrastive_loss_val = model.semantic_contrastive_loss(
                            valid_log_feats, semantic_ids, args.infonce_temperature
                        )
                
                if args.use_mixed_loss:
                    # Combine InfoNCE with BCE loss
                    pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                        neg_logits.shape, device=args.device
                    )
                    bce_loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                    bce_loss += bce_criterion(neg_logits[indices], neg_labels[indices])
                    loss = (bce_loss + args.infonce_weight * infonce_loss_val + 
                           args.action_contrastive_weight * action_contrastive_loss_val +
                           args.semantic_contrastive_weight * semantic_contrastive_loss_val)
                else:
                    # Use only InfoNCE loss (default)
                    loss = (infonce_loss_val + args.action_contrastive_weight * action_contrastive_loss_val +
                           args.semantic_contrastive_weight * semantic_contrastive_loss_val)

            log_json = json.dumps(
                {'global_step': global_step, 'loss': loss.item(), 'epoch': epoch, 'time': time.time()}
            )
            log_file.write(log_json + '\n')
            log_file.flush()
            print(log_json)

            writer.add_scalar('Loss/train', loss.item(), global_step)

            global_step += 1

            for param in model.item_emb.parameters():
                loss += args.l2_emb * torch.norm(param)
            loss.backward()
            
            # Gradient clipping for training stability
            if args.clip_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
                if args.log_grad_norm:
                    writer.add_scalar('GradNorm/train', grad_norm.item(), global_step)
                    if grad_norm > args.clip_grad_norm:
                        print(f"Gradient clipped: {grad_norm:.4f} -> {args.clip_grad_norm}")
            elif args.log_grad_norm:
                # Log gradient norm without clipping
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** (1. / 2)
                writer.add_scalar('GradNorm/train', total_norm, global_step)
            
            optimizer.step()

        model.eval()
        valid_loss_sum = 0
        for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat = batch
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)
            pos_logits, neg_logits = model(
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat
            )
            
            indices = np.where(next_token_type == 1)
            
            if args.use_bce_only:
                # Original BCE loss for validation
                pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                    neg_logits.shape, device=args.device
                )
                loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                loss += bce_criterion(neg_logits[indices], neg_labels[indices])
            else:
                # Default: Use InfoNCE loss for validation (with optional mixing)
                if args.model_type == 'baseline':
                    log_feats = model.log2feats(seq, token_type, seq_feat)
                else:
                    # Enhanced models use action-aware encoding
                    batch_size, seq_len = seq.shape
                    seq_action_types = torch.zeros_like(seq)
                    for i in range(seq_len - 1):
                        seq_action_types[:, i] = next_action_type[:, i]
                    log_feats = model.log2feats_enhanced(seq, token_type, seq_feat, seq_action_types)
                
                pos_embs = model.feat2emb(pos, pos_feat, include_user=False)
                neg_embs = model.feat2emb(neg, neg_feat, include_user=False)
                
                loss_mask = (next_token_type == 1).to(args.device)
                valid_indices = loss_mask.bool()
                
                if valid_indices.any():
                    query_embs = log_feats[valid_indices]
                    pos_embs_valid = pos_embs[valid_indices]
                    neg_embs_valid = neg_embs[valid_indices]
                    
                    infonce_loss_val = infonce_loss(query_embs, pos_embs_valid, neg_embs_valid, args.infonce_temperature)
                else:
                    infonce_loss_val = torch.tensor(0.0, device=args.device)
                
                # Add action contrastive loss for validation
                action_contrastive_loss_val = torch.tensor(0.0, device=args.device)
                if args.model_type == 'contrastive' and hasattr(model, 'get_behavior_representations'):
                    batch_size, seq_len = seq.shape
                    seq_action_types = torch.zeros_like(seq)
                    for i in range(seq_len - 1):
                        seq_action_types[:, i] = next_action_type[:, i]
                    
                    click_proj, exposure_proj, click_mask, exposure_mask = model.get_behavior_representations(
                        log_feats, seq_action_types
                    )
                    action_contrastive_loss_val = model.contrastive_loss(
                        click_proj, exposure_proj, click_mask, exposure_mask, args.infonce_temperature
                    )
                
                if args.use_mixed_loss:
                    # Combine InfoNCE with BCE loss for validation
                    pos_labels, neg_labels = torch.ones(pos_logits.shape, device=args.device), torch.zeros(
                        neg_logits.shape, device=args.device
                    )
                    bce_loss = bce_criterion(pos_logits[indices], pos_labels[indices])
                    bce_loss += bce_criterion(neg_logits[indices], neg_labels[indices])
                    loss = bce_loss + args.infonce_weight * infonce_loss_val + args.action_contrastive_weight * action_contrastive_loss_val
                else:
                    # Use only InfoNCE loss (default)
                    loss = infonce_loss_val + args.action_contrastive_weight * action_contrastive_loss_val
            
            valid_loss_sum += loss.item()
        valid_loss_sum /= len(valid_loader)
        writer.add_scalar('Loss/valid', valid_loss_sum, global_step)

        save_dir = Path(train_ckpt_path, f"global_step{global_step}.valid_loss={valid_loss_sum:.4f}")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "model.pt")

    print("Done")
    writer.close()
    log_file.close()
