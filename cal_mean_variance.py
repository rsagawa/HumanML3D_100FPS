#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Auto-converted from cal_mean_variance.ipynb

- Original notebook path: /mnt/data/cal_mean_variance.ipynb
- Conversion: code cells concatenated in order.
"""

import os
import sys

# If you see errors due to missing packages, install them in your environment.


# %% [cell 1]
import numpy as np
import sys
import os
from os.path import join as pjoin


# root_rot_velocity (B, seq_len, 1)
# root_linear_velocity (B, seq_len, 2)
# root_y (B, seq_len, 1)
# ric_data (B, seq_len, (joint_num - 1)*3)
# rot_data (B, seq_len, (joint_num - 1)*6)
# local_velocity (B, seq_len, joint_num*3)
# foot contact (B, seq_len, 4)
def mean_variance(data_dir, save_dir, joints_num):
    file_list = os.listdir(data_dir)
    data_list = []

    for file in file_list:
        data = np.load(pjoin(data_dir, file))
        if np.isnan(data).any():
            print(file)
            continue
        data_list.append(data)

    data = np.concatenate(data_list, axis=0)
    print(data.shape)
    Mean = data.mean(axis=0)
    Std = data.std(axis=0)
    Std[0:1] = Std[0:1].mean() / 1.0
    Std[1:3] = Std[1:3].mean() / 1.0
    Std[3:4] = Std[3:4].mean() / 1.0
    Std[4: 4+(joints_num - 1) * 3] = Std[4: 4+(joints_num - 1) * 3].mean() / 1.0
    Std[4+(joints_num - 1) * 3: 4+(joints_num - 1) * 9] = Std[4+(joints_num - 1) * 3: 4+(joints_num - 1) * 9].mean() / 1.0
    Std[4+(joints_num - 1) * 9: 4+(joints_num - 1) * 9 + joints_num*3] = Std[4+(joints_num - 1) * 9: 4+(joints_num - 1) * 9 + joints_num*3].mean() / 1.0
    Std[4 + (joints_num - 1) * 9 + joints_num * 3: ] = Std[4 + (joints_num - 1) * 9 + joints_num * 3: ].mean() / 1.0

    assert 8 + (joints_num - 1) * 9 + joints_num * 3 == Std.shape[-1]

    np.save(pjoin(save_dir, 'Mean.npy'), Mean)
    np.save(pjoin(save_dir, 'Std.npy'), Std)

    return Mean, Std

def mean_variance_streaming(data_dir, save_dir, joints_num, chunk_rows=20000):
    files = [f for f in os.listdir(data_dir) if f.endswith(".npy")]

    sum_ = None
    sumsq = None
    count = 0

    for f in files:
        path = pjoin(data_dir, f)
        x = np.load(path, mmap_mode="r")  # メモリマップで読み込み

        if x.size == 0:
            continue

        # 2次元 (N, F) を想定（HumanML3Dのjoint_vecsはこの形が一般的）
        if x.ndim != 2:
            raise ValueError(f"{f}: expected 2D array (N, F), got shape {x.shape}")

        N, F = x.shape
        if sum_ is None:
            sum_ = np.zeros(F, dtype=np.float64)
            sumsq = np.zeros(F, dtype=np.float64)

        # NaNチェックもチャンクで（全体スキャンでの一時配列を避ける）
        for i in range(0, N, chunk_rows):
            chunk = np.asarray(x[i:i+chunk_rows], dtype=np.float64)  # チャンクだけRAMへ
            if np.isnan(chunk).any():
                print(f"skip (NaN): {f}")
                break
            sum_ += chunk.sum(axis=0, dtype=np.float64)
            sumsq += np.square(chunk).sum(axis=0, dtype=np.float64)
            count += chunk.shape[0]

    if count == 0:
        raise RuntimeError("No valid data found (all skipped or empty).")

    Mean = (sum_ / count).astype(np.float32)
    Var = (sumsq / count) - np.square(sum_ / count)
    Var = np.maximum(Var, 0.0)  # 数値誤差対策
    Std = np.sqrt(Var).astype(np.float32)

    # 元コードと同じStdの整形
    Std[0:1] = Std[0:1].mean() / 1.0
    Std[1:3] = Std[1:3].mean() / 1.0
    Std[3:4] = Std[3:4].mean() / 1.0
    Std[4: 4+(joints_num - 1) * 3] = Std[4: 4+(joints_num - 1) * 3].mean() / 1.0
    Std[4+(joints_num - 1) * 3: 4+(joints_num - 1) * 9] = Std[4+(joints_num - 1) * 3: 4+(joints_num - 1) * 9].mean() / 1.0
    Std[4+(joints_num - 1) * 9: 4+(joints_num - 1) * 9 + joints_num*3] = Std[4+(joints_num - 1) * 9: 4+(joints_num - 1) * 9 + joints_num*3].mean() / 1.0
    Std[4 + (joints_num - 1) * 9 + joints_num * 3: ] = Std[4 + (joints_num - 1) * 9 + joints_num * 3: ].mean() / 1.0

    assert 8 + (joints_num - 1) * 9 + joints_num * 3 == Std.shape[-1]

    os.makedirs(save_dir, exist_ok=True)
    np.save(pjoin(save_dir, "Mean.npy"), Mean)
    np.save(pjoin(save_dir, "Std.npy"), Std)

    return Mean, Std

# %% [cell 2]
# The given data is used to double check if you are on the right track.
# reference1 = np.load('./HumanML3D/Mean.npy')
# reference2 = np.load('./HumanML3D/Std.npy')

# %% [cell 3]
if __name__ == '__main__':
    data_dir = './HumanML3D/new_joint_vecs/'
    save_dir = './HumanML3D/'
    # mean, std = mean_variance(data_dir, save_dir, 22)

    mean, std = mean_variance_streaming(data_dir, save_dir, 22, chunk_rows=20000)

#     print(mean)
#     print(Std)

# # %% [cell 4]
# abs(mean-reference1).sum()

# # %% [cell 5]
# abs(std-reference2).sum()

# # %% [cell 6]

