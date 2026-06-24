import json
import pickle
import struct
import threading
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


class MyDataset(torch.utils.data.Dataset):
    """
    用户序列数据集

    Args:
        data_dir: 数据文件目录
        args: 全局参数

    Attributes:
        data_dir: 数据文件目录
        maxlen: 最大长度
        item_feat_dict: 物品特征字典
        mm_emb_ids: 激活的mm_emb特征ID
        mm_emb_dict: 多模态特征字典
        itemnum: 物品数量
        usernum: 用户数量
        indexer_i_rev: 物品索引字典 (reid -> item_id)
        indexer_u_rev: 用户索引字典 (reid -> user_id)
        indexer: 索引字典
        feature_default_value: 特征缺省值
        feature_types: 特征类型，分为user和item的sparse, array, emb, continual类型
        feat_statistics: 特征统计信息，包括user和item的特征数量
    """
    
    @staticmethod
    def log_bucket_time_diff(time_diff):
        """
        对时间差进行log分桶
        
        Args:
            time_diff: 时间差（秒）
            
        Returns:
            day_bucket: 天数的log分桶值
            hour_bucket: 小时数的log分桶值 
            minute_bucket: 分钟数的log分桶值
        """
        if time_diff <= 0:
            return 0, 0, 0
            
        # 转换为天、小时、分钟
        days = time_diff / 86400  # 86400秒 = 1天
        hours = time_diff / 3600  # 3600秒 = 1小时
        minutes = time_diff / 60  # 60秒 = 1分钟
        
        # 对每个时间单位进行log分桶，+1避免log(0)
        # 使用int()向下取整实现分桶
        day_bucket = int(np.log(days + 1))
        hour_bucket = int(np.log(hours + 1))
        minute_bucket = int(np.log(minutes + 1))
        
        return day_bucket, hour_bucket, minute_bucket

    def __init__(self, data_dir, args):
        """
        初始化数据集
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self._load_data_and_offsets()
        self.maxlen = args.maxlen
        self.mm_emb_ids = args.mm_emb_id

        self.item_feat_dict = json.load(open(Path(data_dir, "item_feat_dict.json"), 'r'))
        self.mm_emb_dict = load_mm_emb(Path(data_dir, "creative_emb"), self.mm_emb_ids)
        with open(self.data_dir / 'indexer.pkl', 'rb') as ff:
            indexer = pickle.load(ff)
            self.itemnum = len(indexer['i'])
            self.usernum = len(indexer['u'])
        self.indexer_i_rev = {v: k for k, v in indexer['i'].items()}
        self.indexer_u_rev = {v: k for k, v in indexer['u'].items()}
        self.indexer = indexer

        self.feature_default_value, self.feature_types, self.feat_statistics = self._init_feat_info()

    def _load_data_and_offsets(self):
        """
        加载用户序列数据和每一行的文件偏移量(预处理好的), 用于快速随机访问数据并I/O
        """
        self.data_file_path = self.data_dir / "seq.jsonl"
        with open(Path(self.data_dir, 'seq_offsets.pkl'), 'rb') as f:
            self.seq_offsets = pickle.load(f)

    def _load_user_data(self, uid):
        """
        从数据文件中加载单个用户的数据

        Args:
            uid: 用户ID(reid)

        Returns:
            data: 用户序列数据，格式为[(user_id, item_id, user_feat, item_feat, action_type, timestamp)]
        """
        # 为了避免多进程竞争，每次都重新打开文件
        # 这样虽然稍慢，但能保证多进程安全
        with open(self.data_file_path, 'rb') as f:
            f.seek(self.seq_offsets[uid])
            line = f.readline()
            data = json.loads(line)
        return data

    def _random_neq(self, l, r, s):
        """
        生成一个不在序列s中的随机整数, 用于训练时的负采样

        Args:
            l: 随机整数的最小值
            r: 随机整数的最大值
            s: 序列

        Returns:
            t: 不在序列s中的随机整数
        """
        t = np.random.randint(l, r)
        while t in s or str(t) not in self.item_feat_dict:
            t = np.random.randint(l, r)
        return t

    def __getitem__(self, uid):
        """
        获取单个用户的数据，并进行padding处理，生成模型需要的数据格式

        Args:
            uid: 用户ID(reid)

        Returns:
            seq: 用户序列ID
            pos: 正样本ID（即下一个真实访问的item）
            neg: 负样本ID
            token_type: 用户序列类型，1表示item，2表示user
            next_token_type: 下一个token类型，1表示item，2表示user
            seq_feat: 用户序列特征，每个元素为字典，key为特征ID，value为特征值
            pos_feat: 正样本特征，每个元素为字典，key为特征ID，value为特征值
            neg_feat: 负样本特征，每个元素为字典，key为特征ID，value为特征值
            time_diff: 时间差特征，包含day_bucket, hour_bucket, minute_bucket
        """
        user_sequence = self._load_user_data(uid)  # 动态加载用户数据

        ext_user_sequence = []
        timestamps = []  # 存储时间戳
        for record_tuple in user_sequence:
            u, i, user_feat, item_feat, action_type, timestamp = record_tuple
            if u and user_feat:
                ext_user_sequence.insert(0, (u, user_feat, 2, action_type))
                timestamps.insert(0, timestamp)  # user的timestamp不使用
            if i and item_feat:
                ext_user_sequence.append((i, item_feat, 1, action_type))
                timestamps.append(timestamp)

        seq = np.zeros([self.maxlen + 1], dtype=np.int32)
        pos = np.zeros([self.maxlen + 1], dtype=np.int32)
        neg = np.zeros([self.maxlen + 1], dtype=np.int32)
        token_type = np.zeros([self.maxlen + 1], dtype=np.int32)
        next_token_type = np.zeros([self.maxlen + 1], dtype=np.int32)
        next_action_type = np.zeros([self.maxlen + 1], dtype=np.int32)
        
        # 时间差特征：day_bucket, hour_bucket, minute_bucket
        time_diff = np.zeros([self.maxlen + 1, 3], dtype=np.int32)

        seq_feat = np.empty([self.maxlen + 1], dtype=object)
        pos_feat = np.empty([self.maxlen + 1], dtype=object)
        neg_feat = np.empty([self.maxlen + 1], dtype=object)

        nxt = ext_user_sequence[-1]
        idx = self.maxlen

        ts = set()
        for record_tuple in ext_user_sequence:
            if record_tuple[2] == 1 and record_tuple[0]:
                ts.add(record_tuple[0])

        # left-padding, 从后往前遍历，将用户序列填充到maxlen+1的长度
        prev_item_timestamp = None  # 记录上一个item的时间戳
        for j, record_tuple in enumerate(reversed(ext_user_sequence[:-1])):
            i, feat, type_, act_type = record_tuple
            next_i, next_feat, next_type, next_act_type = nxt
            feat = self.fill_missing_feat(feat, i)
            next_feat = self.fill_missing_feat(next_feat, next_i)
            seq[idx] = i
            token_type[idx] = type_
            next_token_type[idx] = next_type
            
            # 计算时间差特征
            curr_idx = len(ext_user_sequence) - 2 - j  # 当前在原序列中的索引
            curr_timestamp = timestamps[curr_idx] if curr_idx < len(timestamps) else None
            
            if type_ == 1:  # 当前是item
                if prev_item_timestamp is not None and curr_timestamp is not None:
                    # 计算与上一个item的时间差
                    time_delta = prev_item_timestamp - curr_timestamp  # 注意这里是倒序遍历
                    if time_delta > 0:
                        day_bucket, hour_bucket, minute_bucket = self.log_bucket_time_diff(time_delta)
                        time_diff[idx] = [day_bucket, hour_bucket, minute_bucket]
                # 更新上一个item的时间戳
                prev_item_timestamp = curr_timestamp
            else:  # 当前是user，时间差置为0（padding）
                time_diff[idx] = [0, 0, 0]
            
            if next_act_type is not None:
                next_action_type[idx] = next_act_type
            seq_feat[idx] = feat
            if next_type == 1 and next_i != 0:
                pos[idx] = next_i
                pos_feat[idx] = next_feat
                neg_id = self._random_neq(1, self.itemnum + 1, ts)
                neg[idx] = neg_id
                neg_feat[idx] = self.fill_missing_feat(self.item_feat_dict[str(neg_id)], neg_id)
            nxt = record_tuple
            idx -= 1
            if idx == -1:
                break

        seq_feat = np.where(seq_feat == None, self.feature_default_value, seq_feat)
        pos_feat = np.where(pos_feat == None, self.feature_default_value, pos_feat)
        neg_feat = np.where(neg_feat == None, self.feature_default_value, neg_feat)

        # Convert features to tensors here for multi-processing acceleration
        seq_feat_tensors = self._feat2tensor_dict(seq_feat)
        pos_feat_tensors = self._feat2tensor_dict(pos_feat) 
        neg_feat_tensors = self._feat2tensor_dict(neg_feat)

        return seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat_tensors, pos_feat_tensors, neg_feat_tensors, time_diff

    def __len__(self):
        """
        返回数据集长度，即用户数量

        Returns:
            usernum: 用户数量
        """
        return len(self.seq_offsets)

    def _init_feat_info(self):
        """
        初始化特征信息, 包括特征缺省值和特征类型

        Returns:
            feat_default_value: 特征缺省值，每个元素为字典，key为特征ID，value为特征缺省值
            feat_types: 特征类型，key为特征类型名称，value为包含的特征ID列表
        """
        feat_default_value = {}
        feat_statistics = {}
        feat_types = {}
        feat_types['user_sparse'] = ['103', '104', '105', '109']
        feat_types['item_sparse'] = [
            '100',
            '117',
            '111',
            '118',
            '101',
            '102',
            '119',
            '120',
            '114',
            '112',
            '121',
            '115',
            '122',
            '116',
        ]
        feat_types['item_array'] = []
        feat_types['user_array'] = ['106', '107', '108', '110']
        feat_types['item_emb'] = self.mm_emb_ids
        feat_types['user_continual'] = []
        feat_types['item_continual'] = []

        for feat_id in feat_types['user_sparse']:
            feat_default_value[feat_id] = 0
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['item_sparse']:
            feat_default_value[feat_id] = 0
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['item_array']:
            feat_default_value[feat_id] = [0]
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['user_array']:
            feat_default_value[feat_id] = [0]
            feat_statistics[feat_id] = len(self.indexer['f'][feat_id])
        for feat_id in feat_types['user_continual']:
            feat_default_value[feat_id] = 0
        for feat_id in feat_types['item_continual']:
            feat_default_value[feat_id] = 0
        for feat_id in feat_types['item_emb']:
            # 检查字典是否为空，防止索引越界
            if self.mm_emb_dict[feat_id] and len(self.mm_emb_dict[feat_id]) > 0:
                # 如果有值，使用第一个embedding的shape
                feat_default_value[feat_id] = np.zeros(
                    list(self.mm_emb_dict[feat_id].values())[0].shape[0], dtype=np.float32
                )
            else:
                # 如果没有值，使用SHAPE_DICT中定义的形状
                shape = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}[feat_id]
                print(f"Warning: No embeddings found for feat_id {feat_id}, using default shape {shape}")
                feat_default_value[feat_id] = np.zeros(shape, dtype=np.float32)

        return feat_default_value, feat_types, feat_statistics

    def fill_missing_feat(self, feat, item_id):
        """
        对于原始数据中缺失的特征进行填充缺省值

        Args:
            feat: 特征字典
            item_id: 物品ID

        Returns:
            filled_feat: 填充后的特征字典
        """
        if feat == None:
            feat = {}
        filled_feat = {}
        for k in feat.keys():
            filled_feat[k] = feat[k]

        all_feat_ids = []
        for feat_type in self.feature_types.values():
            all_feat_ids.extend(feat_type)
        missing_fields = set(all_feat_ids) - set(feat.keys())
        for feat_id in missing_fields:
            filled_feat[feat_id] = self.feature_default_value[feat_id]
        for feat_id in self.feature_types['item_emb']:
            if item_id != 0 and self.indexer_i_rev[item_id] in self.mm_emb_dict[feat_id]:
                if type(self.mm_emb_dict[feat_id][self.indexer_i_rev[item_id]]) == np.ndarray:
                    filled_feat[feat_id] = self.mm_emb_dict[feat_id][self.indexer_i_rev[item_id]]

        return filled_feat

    def _feat2tensor_dict(self, feat_array):
        """
        Convert feature array to tensor dictionary for multi-processing acceleration
        
        Args:
            feat_array: Feature array where each element is a feature dictionary
            
        Returns:
            feat_tensors: Dictionary mapping feature_id to tensor values
        """
        if len(feat_array) == 0:
            return {}
            
        feat_tensors = {}
        
        # Get all feature IDs from feature types
        all_feat_ids = []
        for feat_type in self.feature_types.values():
            all_feat_ids.extend(feat_type)
            
        for feat_id in all_feat_ids:
            if feat_id in self.feature_types['user_array'] or feat_id in self.feature_types['item_array']:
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
                
            elif feat_id in self.feature_types['item_emb']:
                # Handle embedding features
                seq_len = len(feat_array)
                emb_shape = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}[feat_id]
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
                if feat_id in self.feature_types['user_continual'] or feat_id in self.feature_types['item_continual']:
                    feat_data = np.zeros(seq_len, dtype=np.float32)
                else:
                    feat_data = np.zeros(seq_len, dtype=np.int64)
                    
                for i in range(seq_len):
                    if feat_array[i] is not None and feat_id in feat_array[i]:
                        feat_data[i] = feat_array[i][feat_id]
                        
                feat_tensors[feat_id] = torch.from_numpy(feat_data)
        
        return feat_tensors

    @staticmethod
    def collate_fn(batch):
        """
        Args:
            batch: 多个__getitem__返回的数据

        Returns:
            seq: 用户序列ID, torch.Tensor形式
            pos: 正样本ID, torch.Tensor形式
            neg: 负样本ID, torch.Tensor形式
            token_type: 用户序列类型, torch.Tensor形式
            next_token_type: 下一个token类型, torch.Tensor形式
            seq_feat: 用户序列特征, 合并的tensor字典形式
            pos_feat: 正样本特征, 合并的tensor字典形式
            neg_feat: 负样本特征, 合并的tensor字典形式
            time_diff: 时间差特征, torch.Tensor形式
        """
        seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat, time_diff = zip(*batch)
        seq = torch.from_numpy(np.array(seq))
        pos = torch.from_numpy(np.array(pos))
        neg = torch.from_numpy(np.array(neg))
        token_type = torch.from_numpy(np.array(token_type))
        next_token_type = torch.from_numpy(np.array(next_token_type))
        next_action_type = torch.from_numpy(np.array(next_action_type))
        time_diff = torch.from_numpy(np.array(time_diff))
        
        # Merge tensor dictionaries from batch
        def merge_feat_dicts(feat_list):
            if not feat_list or not feat_list[0]:
                return {}
            merged = {}
            for feat_id in feat_list[0].keys():
                feat_tensors = [feat[feat_id] for feat in feat_list]
                
                # Check if all tensors have the same shape
                if len(set(tensor.shape for tensor in feat_tensors)) == 1:
                    # All tensors have same shape, can stack directly
                    merged[feat_id] = torch.stack(feat_tensors)
                else:
                    # Need to pad tensors to same shape (for array features)
                    max_shape = []
                    for dim in range(len(feat_tensors[0].shape)):
                        max_dim_size = max(tensor.shape[dim] for tensor in feat_tensors)
                        max_shape.append(max_dim_size)
                    
                    # Pad all tensors to max shape
                    padded_tensors = []
                    for tensor in feat_tensors:
                        # Create padding specification for torch.nn.functional.pad
                        pad_spec = []
                        for dim in reversed(range(len(tensor.shape))):
                            pad_size = max_shape[dim] - tensor.shape[dim]
                            pad_spec.extend([0, pad_size])  # (pad_left, pad_right) for each dim
                        
                        if any(p > 0 for p in pad_spec):
                            padded_tensor = torch.nn.functional.pad(tensor, pad_spec, value=0)
                        else:
                            padded_tensor = tensor
                        padded_tensors.append(padded_tensor)
                    
                    merged[feat_id] = torch.stack(padded_tensors)
            return merged
            
        seq_feat = merge_feat_dicts(seq_feat)
        pos_feat = merge_feat_dicts(pos_feat)
        neg_feat = merge_feat_dicts(neg_feat)
        
        return seq, pos, neg, token_type, next_token_type, next_action_type, seq_feat, pos_feat, neg_feat, time_diff


class MyTestDataset(MyDataset):
    """
    测试数据集
    """

    def __init__(self, data_dir, args):
        super().__init__(data_dir, args)

    def _load_data_and_offsets(self):
        self.data_file_path = self.data_dir / "predict_seq.jsonl"
        with open(Path(self.data_dir, 'predict_seq_offsets.pkl'), 'rb') as f:
            self.seq_offsets = pickle.load(f)

    def _process_cold_start_feat(self, feat):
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

    def __getitem__(self, uid):
        """
        获取单个用户的数据，并进行padding处理，生成模型需要的数据格式

        Args:
            uid: 用户在self.data_file中储存的行号
        Returns:
            seq: 用户序列ID
            token_type: 用户序列类型，1表示item，2表示user
            seq_feat: 用户序列特征，每个元素为字典，key为特征ID，value为特征值
            user_id: user_id eg. user_xxxxxx ,便于后面对照答案
            time_diff: 时间差特征
        """
        user_sequence = self._load_user_data(uid)  # 动态加载用户数据

        ext_user_sequence = []
        timestamps = []  # 存储时间戳
        for record_tuple in user_sequence:
            u, i, user_feat, item_feat, _, timestamp = record_tuple
            if u:
                if type(u) == str:  # 如果是字符串，说明是user_id
                    user_id = u
                else:  # 如果是int，说明是re_id
                    user_id = self.indexer_u_rev[u]
            if u and user_feat:
                if type(u) == str:
                    u = 0
                if user_feat:
                    user_feat = self._process_cold_start_feat(user_feat)
                ext_user_sequence.insert(0, (u, user_feat, 2))
                timestamps.insert(0, timestamp)  # user的timestamp不使用

            if i and item_feat:
                # 序列对于训练时没见过的item，不会直接赋0，而是保留creative_id，creative_id远大于训练时的itemnum
                if i > self.itemnum:
                    i = 0
                if item_feat:
                    item_feat = self._process_cold_start_feat(item_feat)
                ext_user_sequence.append((i, item_feat, 1))
                timestamps.append(timestamp)

        seq = np.zeros([self.maxlen + 1], dtype=np.int32)
        token_type = np.zeros([self.maxlen + 1], dtype=np.int32)
        seq_feat = np.empty([self.maxlen + 1], dtype=object)
        
        # 时间差特征：day_bucket, hour_bucket, minute_bucket
        time_diff = np.zeros([self.maxlen + 1, 3], dtype=np.int32)

        idx = self.maxlen

        ts = set()
        for record_tuple in ext_user_sequence:
            if record_tuple[2] == 1 and record_tuple[0]:
                ts.add(record_tuple[0])

        # 跟踪上一个item的时间戳
        prev_item_timestamp = None
        for j, record_tuple in enumerate(reversed(ext_user_sequence)):
            i, feat, type_ = record_tuple
            feat = self.fill_missing_feat(feat, i)
            seq[idx] = i
            token_type[idx] = type_
            seq_feat[idx] = feat
            
            # 计算时间差特征
            curr_idx = len(ext_user_sequence) - 1 - j  # 当前在原序列中的索引
            curr_timestamp = timestamps[curr_idx] if curr_idx < len(timestamps) else None
            
            if type_ == 1:  # 当前是item
                if prev_item_timestamp is not None and curr_timestamp is not None:
                    # 计算与上一个item的时间差
                    time_delta = prev_item_timestamp - curr_timestamp  # 注意这里是倒序遍历
                    if time_delta > 0:
                        day_bucket, hour_bucket, minute_bucket = self.log_bucket_time_diff(time_delta)
                        time_diff[idx] = [day_bucket, hour_bucket, minute_bucket]
                # 更新上一个item的时间戳
                prev_item_timestamp = curr_timestamp
            else:  # 当前是user，时间差置为0（padding）
                time_diff[idx] = [0, 0, 0]
            
            idx -= 1
            if idx == -1:
                break

        seq_feat = np.where(seq_feat == None, self.feature_default_value, seq_feat)

        # Convert features to tensors here for multi-processing acceleration
        seq_feat_tensors = self._feat2tensor_dict(seq_feat)

        return seq, token_type, seq_feat_tensors, user_id, time_diff

    def __len__(self):
        """
        Returns:
            len(self.seq_offsets): 用户数量
        """
        with open(Path(self.data_dir, 'predict_seq_offsets.pkl'), 'rb') as f:
            temp = pickle.load(f)
        return len(temp)

    @staticmethod
    def collate_fn(batch):
        """
        将多个__getitem__返回的数据拼接成一个batch

        Args:
            batch: 多个__getitem__返回的数据

        Returns:
            seq: 用户序列ID, torch.Tensor形式
            token_type: 用户序列类型, torch.Tensor形式
            seq_feat: 用户序列特征, 合并的tensor字典形式
            user_id: user_id, str
            time_diff: 时间差特征, torch.Tensor形式
        """
        seq, token_type, seq_feat, user_id, time_diff = zip(*batch)
        seq = torch.from_numpy(np.array(seq))
        token_type = torch.from_numpy(np.array(token_type))
        time_diff = torch.from_numpy(np.array(time_diff))
        
        # Merge tensor dictionaries from batch
        def merge_feat_dicts(feat_list):
            if not feat_list or not feat_list[0]:
                return {}
            merged = {}
            for feat_id in feat_list[0].keys():
                feat_tensors = [feat[feat_id] for feat in feat_list]
                
                # Check if all tensors have the same shape
                if len(set(tensor.shape for tensor in feat_tensors)) == 1:
                    # All tensors have same shape, can stack directly
                    merged[feat_id] = torch.stack(feat_tensors)
                else:
                    # Need to pad tensors to same shape (for array features)
                    max_shape = []
                    for dim in range(len(feat_tensors[0].shape)):
                        max_dim_size = max(tensor.shape[dim] for tensor in feat_tensors)
                        max_shape.append(max_dim_size)
                    
                    # Pad all tensors to max shape
                    padded_tensors = []
                    for tensor in feat_tensors:
                        # Create padding specification for torch.nn.functional.pad
                        pad_spec = []
                        for dim in reversed(range(len(tensor.shape))):
                            pad_size = max_shape[dim] - tensor.shape[dim]
                            pad_spec.extend([0, pad_size])  # (pad_left, pad_right) for each dim
                        
                        if any(p > 0 for p in pad_spec):
                            padded_tensor = torch.nn.functional.pad(tensor, pad_spec, value=0)
                        else:
                            padded_tensor = tensor
                        padded_tensors.append(padded_tensor)
                    
                    merged[feat_id] = torch.stack(padded_tensors)
            return merged
            
        seq_feat = merge_feat_dicts(seq_feat)

        return seq, token_type, seq_feat, user_id, time_diff


def save_emb(emb, save_path):
    """
    将Embedding保存为二进制文件

    Args:
        emb: 要保存的Embedding，形状为 [num_points, num_dimensions]
        save_path: 保存路径
    """
    num_points = emb.shape[0]  # 数据点数量
    num_dimensions = emb.shape[1]  # 向量的维度
    print(f'saving {save_path}')
    with open(Path(save_path), 'wb') as f:
        f.write(struct.pack('II', num_points, num_dimensions))
        emb.tofile(f)


def load_mm_emb(mm_path, feat_ids):
    """
    加载多模态特征Embedding

    Args:
        mm_path: 多模态特征Embedding路径
        feat_ids: 要加载的多模态特征ID列表

    Returns:
        mm_emb_dict: 多模态特征Embedding字典，key为特征ID，value为特征Embedding字典（key为item ID，value为Embedding）
    """
    SHAPE_DICT = {"81": 32, "82": 1024, "83": 3584, "84": 4096, "85": 3584, "86": 3584}
    mm_emb_dict = {}
    for feat_id in tqdm(feat_ids, desc='Loading mm_emb'):
        shape = SHAPE_DICT[feat_id]
        emb_dict = {}
        if feat_id != '81':
            try:
                base_path = Path(mm_path, f'emb_{feat_id}_{shape}')
                for json_file in base_path.glob('*.json'):
                    with open(json_file, 'r', encoding='utf-8') as file:
                        for line in file:
                            data_dict_origin = json.loads(line.strip())
                            insert_emb = data_dict_origin['emb']
                            if isinstance(insert_emb, list):
                                insert_emb = np.array(insert_emb, dtype=np.float32)
                            data_dict = {data_dict_origin['anonymous_cid']: insert_emb}
                            emb_dict.update(data_dict)
            except Exception as e:
                print(f"transfer error: {e}")
        if feat_id == '81':
            with open(Path(mm_path, f'emb_{feat_id}_{shape}.pkl'), 'rb') as f:
                emb_dict = pickle.load(f)
        mm_emb_dict[feat_id] = emb_dict
        print(f'Loaded #{feat_id} mm_emb')
    return mm_emb_dict
