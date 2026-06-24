import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MyTestDataset, save_emb
from model import BaselineModel
from simple_ann_search import torch_ann_search

# 设置内存优化环境变量
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:64'


def get_ckpt_path():
    ckpt_path = os.environ.get("MODEL_OUTPUT_PATH")
    if ckpt_path is None:
        raise ValueError("MODEL_OUTPUT_PATH is not set")
    for item in os.listdir(ckpt_path):
        if item.endswith(".pt"):
            return os.path.join(ckpt_path, item)


def get_args():
    parser = argparse.ArgumentParser()

    # Train params - 推理时使用更大的batch_size提升速度
    parser.add_argument('--batch_size', default=256, type=int)  # 推理时可以使用更大的batch_size
    parser.add_argument('--gradient_accumulation_steps', default=8, type=int)  # 保持一致性
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--maxlen', default=101, type=int)

    # Baseline Model construction - 匹配main.py的模型配置
    parser.add_argument('--hidden_units', default=64, type=int)  # 匹配训练时的hidden_units
    parser.add_argument('--num_blocks', default=2, type=int)  # 匹配训练时的num_blocks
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
    
    # 点击侧信息控制 - 匹配main.py的配置
    parser.add_argument('--use_click_info', default=True, action='store_true', help='是否使用点击行为信息（默认启用）')
    parser.add_argument('--no_click_info', dest='use_click_info', action='store_false', help='禁用点击行为信息')

    args = parser.parse_args()

    return args


def read_result_ids(file_path):
    with open(file_path, 'rb') as f:
        # Read the header (num_points_query and FLAGS_query_ann_top_k)
        num_points_query = struct.unpack('I', f.read(4))[0]  # uint32_t -> 4 bytes
        query_ann_top_k = struct.unpack('I', f.read(4))[0]  # uint32_t -> 4 bytes

        print(f"num_points_query: {num_points_query}, query_ann_top_k: {query_ann_top_k}")

        # Calculate how many result_ids there are (num_points_query * query_ann_top_k)
        num_result_ids = num_points_query * query_ann_top_k

        # Read result_ids (uint64_t, 8 bytes per value)
        result_ids = np.fromfile(f, dtype=np.uint64, count=num_result_ids)

        return result_ids.reshape((num_points_query, query_ann_top_k))


def process_cold_start_feat(feat):
    """
    处理冷启动特征。训练集未出现过的特征value为字符串，默认转换为0.可设计替换为更好的方法。
    """
    processed_feat = {}
    for feat_id, feat_value in feat.items():
        if type(feat_value) == list:
            value_list = []
            for v in feat_value:
                if type(v) == str:
                    value_list.append(0)
                else:
                    value_list.append(v)
            processed_feat[feat_id] = value_list
        elif type(feat_value) == str:
            processed_feat[feat_id] = 0
        else:
            processed_feat[feat_id] = feat_value
    return processed_feat


def get_candidate_emb(indexer, feat_types, feat_default_value, mm_emb_dict, model):
    """
    生产候选库item的id和embedding

    Args:
        indexer: 索引字典
        feat_types: 特征类型，分为user和item的sparse, array, emb, continual类型
        feature_default_value: 特征缺省值
        mm_emb_dict: 多模态特征字典
        model: 模型
    Returns:
        retrieve_id2creative_id: 索引id->creative_id的dict
    """
    EMB_SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
    candidate_path = Path(os.environ.get('EVAL_DATA_PATH'), 'predict_set.jsonl')
    item_ids, creative_ids, retrieval_ids, features = [], [], [], []
    retrieve_id2creative_id = {}

    with open(candidate_path, 'r') as f:
        for line in f:
            line = json.loads(line)
            # 读取item特征，并补充缺失值
            feature = line['features']
            creative_id = line['creative_id']
            retrieval_id = line['retrieval_id']
            item_id = indexer[creative_id] if creative_id in indexer else 0
            missing_fields = set(
                feat_types['item_sparse'] + feat_types['item_array'] + feat_types['item_continual']
            ) - set(feature.keys())
            feature = process_cold_start_feat(feature)
            for feat_id in missing_fields:
                feature[feat_id] = feat_default_value[feat_id]
            for feat_id in feat_types['item_emb']:
                if creative_id in mm_emb_dict[feat_id]:
                    feature[feat_id] = mm_emb_dict[feat_id][creative_id]
                else:
                    feature[feat_id] = np.zeros(EMB_SHAPE_DICT[feat_id], dtype=np.float32)

            item_ids.append(item_id)
            creative_ids.append(creative_id)
            retrieval_ids.append(retrieval_id)
            features.append(feature)
            retrieve_id2creative_id[retrieval_id] = creative_id

    # 保存候选库的embedding和sid
    model.save_item_emb(item_ids, retrieval_ids, features, os.environ.get('EVAL_RESULT_PATH'))
    with open(Path(os.environ.get('EVAL_RESULT_PATH'), "retrive_id2creative_id.json"), "w") as f:
        json.dump(retrieve_id2creative_id, f)
    return retrieve_id2creative_id


def infer():
    args = get_args()
    
    # 显示配置信息
    print("=== 高速推理配置 ===")
    print(f"点击行为信息: {'启用' if args.use_click_info else '禁用'}")
    print(f"Batch size: {args.batch_size} (优化为大batch提升速度)")
    print(f"Hidden units: {args.hidden_units}")
    print(f"Num blocks: {args.num_blocks}")
    print(f"Device: {args.device}")
    
    # 设置PyTorch优化
    torch.backends.cudnn.benchmark = True  # 优化CUDNN性能
    torch.set_num_threads(4)  # 限制CPU线程数
    
    # GPU内存信息
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_properties(0).name}")
        print(f"GPU总内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        torch.cuda.empty_cache()
        print(f"初始GPU内存: {torch.cuda.memory_allocated() / 1024**3:.3f} GB")
    
    data_path = os.environ.get('EVAL_DATA_PATH')
    test_dataset = MyTestDataset(data_path, args)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=test_dataset.collate_fn  # 禁用多进程以节省内存
    )
    usernum, itemnum = test_dataset.usernum, test_dataset.itemnum
    feat_statistics, feat_types = test_dataset.feat_statistics, test_dataset.feature_types
    model = BaselineModel(usernum, itemnum, feat_statistics, feat_types, args).to(args.device)
    model.eval()

    ckpt_path = get_ckpt_path()
    print(f"加载模型权重: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=torch.device(args.device)))
    
    # 显示模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    
    if torch.cuda.is_available():
        print(f"模型加载后GPU内存: {torch.cuda.memory_allocated() / 1024**3:.3f} GB")
    
    all_embs = []
    user_list = []
    
    # 设置内存优化
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"推理开始前GPU内存: {torch.cuda.memory_allocated() / 1024**3:.3f} GB")
    
    # 开始计时
    start_time = time.time()
    print(f"开始用户序列推理，总batch数: {len(test_loader)}")
    
    for step, batch in tqdm(enumerate(test_loader), total=len(test_loader), desc="用户推理"):
        # 解包batch数据，适配MyTestDataset的collate_fn返回格式
        seq, token_type, seq_feat, user_id, time_diff = batch
        seq = seq.to(args.device)
        token_type = token_type.to(args.device)
        time_diff = time_diff.to(args.device)
        
        # 将seq_feat移动到设备
        for feat_id in seq_feat:
            seq_feat[feat_id] = seq_feat[feat_id].to(args.device)
        
        # 调用predict方法，传入time_diff参数
        with torch.no_grad():  # 确保推理时不计算梯度
            logits = model.predict(seq, seq_feat, token_type, time_diff)
        
        # 批量处理embedding，避免逐个处理
        batch_embs = logits.detach().cpu().numpy().astype(np.float32)
        all_embs.append(batch_embs)
        user_list.extend(user_id)  # 使用extend而不是+=
        
        # 减少内存清理频率
        if step % 50 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 用户推理完成
    user_inference_time = time.time() - start_time
    print(f"用户序列推理完成，耗时: {user_inference_time:.1f}秒")
    
    # 开始候选库处理
    candidate_start_time = time.time()
    print("开始生成候选库embedding...")
    
    # 生成候选库的embedding 以及 id文件
    retrieve_id2creative_id = get_candidate_emb(
        test_dataset.indexer['i'],
        test_dataset.feature_types,
        test_dataset.feature_default_value,
        test_dataset.mm_emb_dict,
        model,
    )
    # 高效合并所有embedding
    all_embs = np.vstack(all_embs)
    candidate_time = time.time() - candidate_start_time
    print(f"候选库处理完成，耗时: {candidate_time:.1f}秒")
    print(f"生成用户embedding: {all_embs.shape}")
    
    # 保存query文件
    save_emb(all_embs, Path(os.environ.get('EVAL_RESULT_PATH'), 'query.fbin'))
    print("保存用户embedding完成")
    
    # 内存清理
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"推理完成后GPU内存: {torch.cuda.memory_allocated() / 1024**3:.3f} GB")
    
    # 高效ANN检索
    ann_start_time = time.time()
    print("开始ANN搜索...")
    torch_ann_search(
        dataset_vector_file=str(Path(os.environ.get("EVAL_RESULT_PATH"), "embedding.fbin")),
        dataset_id_file=str(Path(os.environ.get("EVAL_RESULT_PATH"), "id.u64bin")),
        query_vector_file=str(Path(os.environ.get("EVAL_RESULT_PATH"), "query.fbin")),
        result_id_file=str(Path(os.environ.get("EVAL_RESULT_PATH"), "id100.u64bin")),
        top_k=10,
        metric_type=0,  # 内积搜索
        batch_size=2048,  # 增大batch_size提升搜索速度
        device=args.device
    )
    ann_time = time.time() - ann_start_time
    print(f"ANN搜索完成，耗时: {ann_time:.1f}秒")

    # 取出top-k
    result_start_time = time.time()
    top10s_retrieved = read_result_ids(Path(os.environ.get("EVAL_RESULT_PATH"), "id100.u64bin"))
    top10s_untrimmed = []
    for top10 in tqdm(top10s_retrieved, desc="处理搜索结果"):
        for item in top10:
            top10s_untrimmed.append(retrieve_id2creative_id.get(int(item), 0))

    top10s = [top10s_untrimmed[i : i + 10] for i in range(0, len(top10s_untrimmed), 10)]
    
    result_time = time.time() - result_start_time
    total_time = time.time() - start_time
    
    print(f"结果处理完成，耗时: {result_time:.1f}秒")
    print(f"=== 推理性能总结 ===")
    print(f"用户推理: {user_inference_time:.1f}秒")
    print(f"候选库处理: {candidate_time:.1f}秒") 
    print(f"ANN搜索: {ann_time:.1f}秒")
    print(f"结果处理: {result_time:.1f}秒")
    print(f"总耗时: {total_time:.1f}秒")

    return top10s, user_list
