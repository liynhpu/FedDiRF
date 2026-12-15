# -*- coding: utf-8 -*-
"""官方 CWRU Data_train（单域 256 点 / 10 类）适配到 FMDG 三元组接口。

接口与 data/cwru_dataset_mix.py 完全一致：
  get_raw_1d_mix_source(rootdir, batch_size) -> list[3]，元素为 DataLoader 或 0
  get_raw_1d_mix_target(rootdir, batch_size) -> DataLoader
两者均 yield (img, label, domain_id)，img 形状 (1, 256)。

数据本体完全取自官方 data_features_train.npy / data_labels_train.npy，
不做升维、不加噪、不重采样。「域」= 客户端内按样本索引 idx % 3 的确定性
三划分，仅为保持 7 个新增算法既有的混合域接口；单域协议下依赖多域差异的
机制（跨域 MMD / 域分解 / 解耦等）会退化，结果须如实标注，不得声称是
这些方法在原设定下的公平复现。
"""
import os
import numpy as np
from torch.utils import data


class _Source1D(data.Dataset):
    def __init__(self, X, y, domain_id):
        self.data = X[:, np.newaxis, :].astype(np.float32)
        self.targets = y.astype(np.uint8)
        self.domain = int(domain_id)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], int(self.targets[idx]), self.domain


class _Target1D(data.Dataset):
    def __init__(self, X, y):
        self.data = X[:, np.newaxis, :].astype(np.float32)
        self.targets = y.astype(np.uint8)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], int(self.targets[idx]), 0


def _load(rootdir):
    X = np.load(os.path.join(rootdir, 'data_features_train.npy'))
    y = np.load(os.path.join(rootdir, 'data_labels_train.npy'))
    return X, y


def get_raw_1d_mix_source(rootdir, batch_size):
    X, y = _load(rootdir)
    idx_all = np.arange(len(X))
    loaders = []
    for d in range(3):
        sel = idx_all[idx_all % 3 == d]
        ds = _Source1D(X[sel], y[sel], d)
        if len(ds) >= batch_size:
            loaders.append(data.DataLoader(ds, batch_size=batch_size,
                                           shuffle=True, drop_last=True))
        else:
            loaders.append(0)
    return loaders


def get_raw_1d_mix_target(rootdir, batch_size):
    X, y = _load(rootdir)
    ds = _Target1D(X, y)
    return data.DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
