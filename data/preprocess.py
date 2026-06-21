"""
数据预处理模块 - 使用指定的数据集文件
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from config import (
    AIS_DATA_PATH_BALANCED, AIS_DATA_PATH_IMBALANCED,
    SEQ_LEN, SLIDE_STEP, SHIP_TYPE_NAMES, NUM_CLASSES,
    DATA_CACHE_DIR, BATCH_SIZE, TRAIN_RATIO, VAL_RATIO, TEST_RATIO
)


def get_ship_type_label(vessel_type):
    """将 AIS vessel_type 编码映射为 0-3 的分类标签"""
    if pd.isna(vessel_type):
        return -1
    vt = int(vessel_type)
    if 70 <= vt <= 79:
        return 0  # cargo
    elif vt == 30:
        return 1  # fishing
    elif 80 <= vt <= 89:
        return 2  # tanker
    elif 36 <= vt <= 37:
        return 3  # pleasure
    return -1


def preprocess_ais_data(data_path, cache_path=None):
    """
    从指定的 AIS CSV 文件预处理数据
    """
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached data from {cache_path}", flush=True)
        data = np.load(cache_path, allow_pickle=True)
        return data['features'], data['labels']

    print(f"Loading AIS data from {os.path.basename(data_path)}...", flush=True)

    # 仅加载需要的列
    df = pd.read_csv(
        data_path,
        usecols=['mmsi', 'base_date_time', 'sog', 'cog', 'vessel_type'],
        dtype={'mmsi': str, 'vessel_type': float}
    )
    print(f"  Total rows: {len(df):,}", flush=True)

    # 过滤目标船型
    df['label'] = df['vessel_type'].apply(get_ship_type_label)
    df = df[df['label'] >= 0].copy()
    print(f"  Target type rows: {len(df):,}", flush=True)

    # 填充缺失值
    df['sog'] = df['sog'].fillna(0.0).clip(lower=0)
    df['cog'] = df['cog'].fillna(0.0).clip(0, 360)

    # 按 MMSI 分组处理
    print("Processing trajectories...", flush=True)
    all_features = []
    all_labels = []
    valid_count = 0
    total_count = 0

    for mmsi, group in df.groupby('mmsi'):
        total_count += 1
        label = int(group['label'].iloc[0])

        if len(group) < SEQ_LEN:
            continue

        # 按时间排序
        group = group.sort_values('base_date_time')
        sog_arr = group['sog'].values.astype(np.float32)
        cog_arr = group['cog'].values.astype(np.float32)

        # 滑动窗口切片
        n = len(sog_arr)
        num_slices = (n - SEQ_LEN) // SLIDE_STEP + 1
        if num_slices <= 0:
            continue

        # 使用 stride_tricks 高效切片
        sog_slices = np.lib.stride_tricks.sliding_window_view(sog_arr, SEQ_LEN)[::SLIDE_STEP][:num_slices]
        cog_slices = np.lib.stride_tricks.sliding_window_view(cog_arr, SEQ_LEN)[::SLIDE_STEP][:num_slices]
        
        feature = np.stack([sog_slices, cog_slices], axis=-1)
        all_features.append(feature)
        all_labels.append(np.full(num_slices, label, dtype=np.int64))

        valid_count += 1
        if valid_count % 500 == 0:
            print(f"  Processed {valid_count}/{total_count} vessels, {sum(len(f) for f in all_features):,} slices", flush=True)

    features = np.concatenate(all_features, axis=0, dtype=np.float32)
    labels = np.concatenate(all_labels, axis=0, dtype=np.int64)

    print(f"\nSliced vessels: {valid_count}/{total_count}", flush=True)
    print(f"Total slices: {len(features):,}", flush=True)
    unique, counts = np.unique(labels, return_counts=True)
    dist_str = ', '.join([f'{SHIP_TYPE_NAMES[u]}:{c}' for u, c in zip(unique, counts)])
    print(f"Class distribution: {dist_str}", flush=True)

    del df

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, features=features, labels=labels)
        print(f"Data cached to {cache_path}", flush=True)

    return features, labels


def normalize_features(features):
    """归一化到 [0, 1]"""
    sog_min, sog_max = features[:, :, 0].min(), features[:, :, 0].max()
    cog_min, cog_max = features[:, :, 1].min(), features[:, :, 1].max()
    features[:, :, 0] = (features[:, :, 0] - sog_min) / (sog_max - sog_min + 1e-8)
    features[:, :, 1] = (features[:, :, 1] - cog_min) / (cog_max - cog_min + 1e-8)
    return features


def create_dataloaders(features, labels, batch_size=BATCH_SIZE):
    """创建 train/val/test DataLoader"""
    n = len(features)
    indices = np.random.permutation(n)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_ds = ShipDataset(features[train_idx], labels[train_idx])
    val_ds = ShipDataset(features[val_idx], labels[val_idx])
    test_ds = ShipDataset(features[test_idx], labels[test_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Train: {len(train_ds):,}, Val: {len(val_ds):,}, Test: {len(test_ds):,}", flush=True)
    return train_loader, val_loader, test_loader


class ShipDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
