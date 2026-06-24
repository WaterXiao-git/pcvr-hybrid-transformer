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


def get_args():
    parser = argparse.ArgumentParser()

    # Train params
    parser.add_argument('--batch_size', default=64, type=int)  # 进一步减少batch_size以避免GPU OOM
    parser.add_argument('--gradient_accumulation_steps', default=8, type=int)  # 增加梯度累积补偿更小batch_size
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--maxlen', default=101, type=int)

    # Baseline Model construction
    parser.add_argument('--hidden_units', default=64, type=int)  # 减少模型大小以节省GPU内存
    parser.add_argument('--num_blocks', default=2, type=int)  # 减少transformer层数
    parser.add_argument('--num_epochs', default=5, type=int)
    parser.add_argument('--num_heads', default=4, type=int)
    parser.add_argument('--dropout_rate', default=0.2, type=float)
    parser.add_argument('--l2_emb', default=0.0, type=float)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--inference_only', action='store_true')
    parser.add_argument('--state_dict_path', default=None, type=str)
    parser.add_argument('--norm_first', action='store_true')

    # MMemb Feature ID
    parser.add_argument('--mm_emb_id', nargs='+', default=['81'], type=str, choices=[str(s) for s in range(81, 87)])
    
    # 点击侧信息控制
    parser.add_argument('--use_click_info', default=True, action='store_true', help='是否使用点击行为信息（默认启用）')
    parser.add_argument('--no_click_info', dest='use_click_info', action='store_false', help='禁用点击行为信息')

    args = parser.parse_args()

    return args


if __name__ == '__main__':
    # 设置CUDA内存优化
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # 设置默认路径
    log_path = os.environ.get('TRAIN_LOG_PATH', 'logs')
    tf_events_path = os.environ.get('TRAIN_TF_EVENTS_PATH', 'logs/tensorboard')
    data_path = os.environ.get('TRAIN_DATA_PATH', 'TencentGR_1k')
    
    Path(log_path).mkdir(parents=True, exist_ok=True)
    Path(tf_events_path).mkdir(parents=True, exist_ok=True)
    log_file = open(Path(log_path, 'train.log'), 'w')
    writer = SummaryWriter(tf_events_path)
    # global dataset

    args = get_args()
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

    model = BaselineModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)

    for name, param in model.named_parameters():
        try:
            torch.nn.init.xavier_normal_(param.data)
        except Exception:
            pass

    model.pos_emb.weight.data[0, :] = 0
    model.item_emb.weight.data[0, :] = 0
    model.user_emb.weight.data[0, :] = 0
    model.action_emb.weight.data[0, :] = 0  # 初始化点击行为embedding的padding位置
    # 初始化action投影层
    torch.nn.init.xavier_normal_(model.action_proj.weight.data)
    model.action_proj.bias.data.zero_()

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

    temperature = 0.07
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))

    best_val_ndcg, best_val_hr = 0.0, 0.0
    best_test_ndcg, best_test_hr = 0.0, 0.0
    T = 0.0
    t0 = time.time()
    global_step = 0
    print("Start training")
    print(f"点击行为信息: {'启用' if args.use_click_info else '禁用'} (默认启用，可用 --no_click_info 禁用)")
    print(f"Batch size: {args.batch_size} (已优化以节省内存)")
    
    # 设置CUDA内存优化
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:64'
    
    # 显示GPU内存信息
    if torch.cuda.is_available():
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"当前已用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        # 清理GPU缓存
        torch.cuda.empty_cache()
        print(f"清理后已用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    
    # 初始化梯度
    optimizer.zero_grad()
    
    for epoch in range(epoch_start_idx, args.num_epochs + 1):
        model.train()
        if args.inference_only:
            break
        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat, time_diff = batch
            seq = seq.to(args.device)
            pos = pos.to(args.device)
            neg = neg.to(args.device)
            token_type = token_type.to(args.device)
            next_token_type = next_token_type.to(args.device)
            next_action_type = next_action_type.to(args.device)
            time_diff = time_diff.to(args.device)
            
            # Get normalized embeddings from model
            # 根据参数决定是否使用点击信息
            if args.use_click_info:
                seq_embs, pos_embs, neg_embs, loss_mask = model(
                    seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat, time_diff
                )
            else:
                # 不使用点击信息时，传递None
                seq_embs, pos_embs, neg_embs, loss_mask = model(
                    seq, pos, neg, token_type, next_token_type, None, seq_feat, pos_feat, neg_feat, time_diff
                )
            
            # InfoNCE Loss - 严格按照图片实现
            batch_size, seq_len, hidden_dim = seq_embs.shape
            
            # Flatten all valid embeddings
            seq_flat = seq_embs[loss_mask]  # [num_valid_items, hidden_dim]
            pos_flat = pos_embs[loss_mask]  # [num_valid_items, hidden_dim] 
            neg_flat = neg_embs[loss_mask]  # [num_valid_items, hidden_dim]
            
            if seq_flat.shape[0] > 0:
                # 使用batch内所有的neg作为负样本（不包括其他sample的pos，避免false negative）
                all_neg = neg_embs.reshape(-1, hidden_dim)  # [batch_size * seq_len, hidden_dim]
                all_mask = loss_mask.reshape(-1)  # [batch_size * seq_len]
                all_neg_valid = all_neg[all_mask]  # [num_valid_total, hidden_dim]
                
                # 正样本相似度: seq与自己的pos
                pos_logits = (seq_flat * pos_flat).sum(dim=-1, keepdim=True) / temperature  # [num_valid, 1]
                
                # 负样本相似度: seq与batch内所有neg
                neg_logits = torch.matmul(seq_flat, all_neg_valid.t()) / temperature  # [num_valid, num_valid_total]
                
                # Concatenate positive and negative logits
                logits = torch.cat([pos_logits, neg_logits], dim=1)  # [num_valid, 1 + num_valid_total]
                
                # Labels: 0 is the positive sample (first column)
                labels = torch.zeros(seq_flat.shape[0], dtype=torch.long, device=args.device)
                
                # InfoNCE loss
                loss = F.cross_entropy(logits, labels)
            else:
                loss = torch.tensor(0.0, device=args.device)
            
            # Add L2 regularization
            for param in model.item_emb.parameters():
                loss += args.l2_emb * torch.norm(param)
            
            # Monitoring metrics (every 50 steps)
            if global_step % 50 == 0 and seq_flat.shape[0] > 0:
                with torch.no_grad():
                    # Compute positive and negative similarities (for monitoring)
                    pos_sim = (seq_flat * pos_flat).sum(dim=-1) / temperature
                    neg_sim = (seq_flat * neg_flat).sum(dim=-1) / temperature
                    pos_sim_mean = pos_sim.mean().item()
                    neg_sim_mean = neg_sim.mean().item()
                    
                    # Accuracy@k
                    k_values = [1, 5, 10]
                    acc_at_k = {}
                    
                    # Get top-k predictions from logits
                    _, topk_indices = logits.topk(min(10, logits.shape[1]), dim=1)
                    
                    for k in k_values:
                        if k <= logits.shape[1]:
                            # Check if index 0 (positive sample) is in top-k
                            correct = (topk_indices[:, :k] == 0).any(dim=1).float()
                            acc_at_k[k] = correct.mean().item()
                    
                    # Log monitoring metrics
                    monitor_json = json.dumps({
                        'global_step': global_step,
                        'pos_sim': pos_sim_mean,
                        'neg_sim': neg_sim_mean,
                        'acc@1': acc_at_k.get(1, 0),
                        'acc@5': acc_at_k.get(5, 0),
                        'acc@10': acc_at_k.get(10, 0)
                    })
                    print(f"Monitor: {monitor_json}")
                    
                    writer.add_scalar('Similarity/positive', pos_sim_mean, global_step)
                    writer.add_scalar('Similarity/negative', neg_sim_mean, global_step)
                    for k, acc in acc_at_k.items():
                        writer.add_scalar(f'Accuracy/acc@{k}', acc, global_step)
            
            log_json = json.dumps(
                {'global_step': global_step, 'loss': loss.item(), 'epoch': epoch, 'time': time.time()}
            )
            log_file.write(log_json + '\n')
            log_file.flush()
            print(log_json)

            writer.add_scalar('Loss/train', loss.item(), global_step)

            # 梯度累积
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            
            if (global_step + 1) % args.gradient_accumulation_steps == 0:
                # Gradient clipping with norm=1.0
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
            
            global_step += 1
            
            # 更激进的内存清理
            if global_step % 10 == 0:  # 每10步清理一次GPU缓存
                torch.cuda.empty_cache()
            
            # 删除不需要的变量引用
            del seq_embs, pos_embs, neg_embs, loss_mask

        model.eval()
        valid_loss_sum = 0
        valid_acc_at_1 = 0
        valid_acc_at_5 = 0
        valid_samples = 0
        
        with torch.no_grad():
            for step, batch in tqdm(enumerate(valid_loader), total=len(valid_loader)):
                seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat, time_diff = batch
                seq = seq.to(args.device)
                pos = pos.to(args.device)
                neg = neg.to(args.device)
                token_type = token_type.to(args.device)
                next_token_type = next_token_type.to(args.device)
                next_action_type = next_action_type.to(args.device)
                time_diff = time_diff.to(args.device)
                
                # Get normalized embeddings
                # 根据参数决定是否使用点击信息
                if args.use_click_info:
                    seq_embs, pos_embs, neg_embs, loss_mask = model(
                        seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat, time_diff
                    )
                else:
                    # 不使用点击信息时，传递None
                    seq_embs, pos_embs, neg_embs, loss_mask = model(
                        seq, pos, neg, token_type, next_token_type, None, seq_feat, pos_feat, neg_feat, time_diff
                    )
                
                # InfoNCE Loss - validation
                seq_flat = seq_embs[loss_mask]
                pos_flat = pos_embs[loss_mask]
                neg_flat = neg_embs[loss_mask]
                
                if seq_flat.shape[0] > 0:
                    # Use same logic as training: batch内所有neg作为负样本
                    all_neg = neg_embs.reshape(-1, seq_embs.shape[-1])
                    all_mask = loss_mask.reshape(-1)
                    all_neg_valid = all_neg[all_mask]
                    
                    pos_logits = (seq_flat * pos_flat).sum(dim=-1, keepdim=True) / temperature
                    neg_logits = torch.matmul(seq_flat, all_neg_valid.t()) / temperature
                    logits = torch.cat([pos_logits, neg_logits], dim=1)
                    
                    labels = torch.zeros(seq_flat.shape[0], dtype=torch.long, device=args.device)
                    loss = F.cross_entropy(logits, labels)
                    
                    # Calculate accuracy metrics
                    _, topk_indices = logits.topk(min(5, logits.shape[1]), dim=1)
                    correct_1 = (topk_indices[:, :1] == 0).any(dim=1).float().sum().item()
                    correct_5 = (topk_indices[:, :min(5, topk_indices.shape[1])] == 0).any(dim=1).float().sum().item()
                    
                    valid_acc_at_1 += correct_1
                    valid_acc_at_5 += correct_5
                    valid_samples += seq_flat.shape[0]
                    valid_loss_sum += loss.item()
                    
        valid_loss_sum /= len(valid_loader)
        if valid_samples > 0:
            valid_acc_at_1 /= valid_samples
            valid_acc_at_5 /= valid_samples
        writer.add_scalar('Loss/valid', valid_loss_sum, global_step)
        writer.add_scalar('Accuracy/valid_acc@1', valid_acc_at_1, global_step)
        writer.add_scalar('Accuracy/valid_acc@5', valid_acc_at_5, global_step)
        
        print(f"Validation - Loss: {valid_loss_sum:.4f}, Acc@1: {valid_acc_at_1:.4f}, Acc@5: {valid_acc_at_5:.4f}")

        ckpt_path = os.environ.get('TRAIN_CKPT_PATH', 'checkpoints')
        save_dir = Path(ckpt_path, f"global_step{global_step}.valid_loss={valid_loss_sum:.4f}")
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / "model.pt")

    print("Done")
    writer.close()
    log_file.close()
