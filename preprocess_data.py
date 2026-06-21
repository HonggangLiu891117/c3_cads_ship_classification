"""
独立数据预处理脚本 - 运行此脚本生成缓存数据
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import AIS_DATA_PATH, DATA_CACHE_DIR, SEQ_LEN, SLIDE_STEP

def get_ship_type_label(vessel_type):
    if pd.isna(vessel_type):
        return -1
    vt = int(vessel_type)
    if 70 <= vt <= 79:
        return 0
    elif vt == 30:
        return 1
    elif 80 <= vt <= 89:
        return 2
    elif 36 <= vt <= 37:
        return 3
    return -1


def main():
    cache_path = os.path.join(DATA_CACHE_DIR, 'ais_preprocessed_v2.npz')

    print("=" * 60)
    print("Step 1: Loading AIS data (chunked)...")
    print("=" * 60)

    vessel_data = {}
    chunk_count = 0
    total_rows = 0
    valid_rows = 0

    for chunk in pd.read_csv(
        AIS_DATA_PATH,
        usecols=['mmsi', 'base_date_time', 'sog', 'cog', 'vessel_type'],
        chunksize=500000,
        dtype={'mmsi': str, 'vessel_type': float}
    ):
        chunk_count += 1
        total_rows += len(chunk)

        chunk['label'] = chunk['vessel_type'].apply(get_ship_type_label)
        chunk = chunk[chunk['label'] >= 0].copy()

        # Fill NaN
        chunk['sog'] = chunk['sog'].ffill().bfill().fillna(0.0)
        chunk['cog'] = chunk['cog'].ffill().bfill().fillna(0.0)

        valid_rows += len(chunk)

        if len(chunk) == 0:
            continue

        for mmsi, group in chunk.groupby('mmsi'):
            if mmsi not in vessel_data:
                vessel_data[mmsi] = {'timestamps': [], 'sogs': [], 'cogs': [], 'label': int(group['label'].iloc[0])}
            vessel_data[mmsi]['timestamps'].extend(group['base_date_time'].values)
            vessel_data[mmsi]['sogs'].extend(group['sog'].astype(np.float32).values)
            vessel_data[mmsi]['cogs'].extend(group['cog'].astype(np.float32).values)

        if chunk_count % 5 == 0:
            print(f"  Chunk {chunk_count}: {total_rows:,} rows, {valid_rows:,} valid, {len(vessel_data):,} vessels")

    print(f"\nDone loading. Total: {total_rows:,} rows, {valid_rows:,} valid, {len(vessel_data):,} vessels")

    print("\n" + "=" * 60)
    print("Step 2: Sorting and slicing...")
    print("=" * 60)

    all_features = []
    all_labels = []
    sliced_vessels = 0
    total_vessels = len(vessel_data)

    for idx, (mmsi, data) in enumerate(vessel_data.items()):
        timestamps = np.array(data['timestamps'])
        sog_arr = np.array(data['sogs'], dtype=np.float32)
        cog_arr = np.array(data['cogs'], dtype=np.float32)
        label = int(data['label'])

        if len(sog_arr) < SEQ_LEN:
            continue

        sort_idx = np.argsort(timestamps)
        sog_arr = sog_arr[sort_idx]
        cog_arr = cog_arr[sort_idx]

        n = len(sog_arr)
        num_slices = (n - SEQ_LEN) // SLIDE_STEP + 1
        if num_slices <= 0:
            continue

        sog_strided = np.lib.stride_tricks.sliding_window_view(sog_arr, SEQ_LEN)[::SLIDE_STEP][:num_slices]
        cog_strided = np.lib.stride_tricks.sliding_window_view(cog_arr, SEQ_LEN)[::SLIDE_STEP][:num_slices]
        feature = np.stack([sog_strided, cog_strided], axis=-1)
        all_features.append(feature)
        all_labels.append(np.full(num_slices, label, dtype=np.int64))

        sliced_vessels += 1

        if sliced_vessels % 1000 == 0:
            print(f"  Sliced {sliced_vessels}/{total_vessels} vessels, {sum(len(f) for f in all_features):,} slices so far")

    features = np.concatenate(all_features, axis=0, dtype=np.float32)
    labels = np.concatenate(all_labels, axis=0, dtype=np.int64)

    print(f"\nSliced vessels: {sliced_vessels}")
    print(f"Total slices: {len(features):,}")
    print(f"Class distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")

    # Save
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache_path, features=features, labels=labels)
    print(f"\nSaved to {cache_path}")
    print(f"File size: {os.path.getsize(cache_path) / 1e6:.1f} MB")


if __name__ == '__main__':
    main()
