# [CWRU80 ADAPT] 官方 CWRU Data_train 单域 256 点 / 10 类；
# 仅替换数据加载器、256 点模型工厂、dataroot/task/root_dir 默认值；
# 算法主循环与 argparse 默认超参保持原样（未使用 lr=5e-4 调参结果）。
# Wavelet Packet + PDG (IoT Journal 2025) 框架内机制复现 —— 非官方实现。
# 核心机制：在图像上做 2 层 2D Haar 小波包分解，随机缩放高频子带并在 batch 内交换
#           高频细节（伪域生成：跨样本纹理/风格混合），再小波包重构得到伪域增强样本，
#           加入正常训练；聚合用标准 FedAvg。
# 与官方实现的关系：原论文针对单源域做小波包增强 + 伪域生成；本文用纯 PyTorch 实现
#           2D Haar 小波包（不依赖 pywt/scipy），在 FedDiRF 的 FMDG 混合域数据与
#           ResNet18 backbone 上复现"小波包增强 + 伪域样本"机制，统一 40 轮。
# 因此本脚本是"机制复现 + 小波基简化（Haar）"，数值仅用于公平对比。
# KAT/1D adaptation: only the data loader and model factory are swapped; the algorithmic mechanism is line-for-line identical to the PACS version. Re-implementation, not official code.
import sys
import os
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import argparse
import datetime
import random
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.tensorboard.writer import SummaryWriter

from data.cwru_dataset_cwru80 import get_raw_1d_mix_source as get_raw_mix_source, get_raw_1d_mix_target as get_raw_target
from utils.log_utils import Get_Logger, Save_Hyperparameter
from utils.fed_merge import Cal_Weight_Dict, FedAvg, FedUpdate
from utils.trainval_func import GetFedModel as GetFedModelPACS


def get_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=False, default='T1-A1', help='dataroot task')
    parser.add_argument('--dataroot', required=False,
                        default='/path/to/FedDiRF/dataset/CWRU/Data_train', help='dataroot')
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--num_domains', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--local_epochs1', type=int, default=5, help='kept for parity')
    parser.add_argument('--local_epochs2', type=int, default=10, help='kept for parity')
    parser.add_argument('--local_epochs', type=int, default=5)
    parser.add_argument('--comm', type=int, default=40)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--step_size', type=float, default=0.2)
    parser.add_argument('--lr_policy', type=str, default='step', choices=['step'])
    parser.add_argument('--fair', type=str, default='acc', choices=['acc', 'loss'])
    parser.add_argument('--note', type=str, default='WaveletPDG')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help='threshold (interface parity)')
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/cwru80_20261211/WaveletPDG')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--alpha', type=float, default=0.85, help='interface parity')
    parser.add_argument('--wp_levels', type=int, default=2, help='wavelet packet depth')
    parser.add_argument('--wp_rho', type=float, default=0.3,
                        help='high-frequency coefficient scaling range')
    parser.add_argument('--wp_prob', type=float, default=0.5,
                        help='probability of applying wavelet pseudo-domain augmentation')
    return parser.parse_args()


def haar_decompose(x):
    """单层 2D Haar 分解，返回 LL/LH/HL/HH。"""
    b, c, h, w = x.shape
    if h % 2 != 0 or w % 2 != 0:
        x = x[:, :, :h - h % 2, :w - w % 2]
        h, w = x.shape[2], x.shape[3]
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = (x00 + x01 + x10 + x11) / 2.0
    lh = (x00 + x01 - x10 - x11) / 2.0
    hl = (x00 - x01 + x10 - x11) / 2.0
    hh = (x00 - x01 - x10 + x11) / 2.0
    return ll, lh, hl, hh


def haar_reconstruct(ll, lh, hl, hh):
    """单层 2D Haar 重构（与 haar_decompose 互逆）。

    交错还原：x[..., 2i, 2j]=x00[...,i,j], x[..., 2i, 2j+1]=x01,
    x[..., 2i+1, 2j]=x10, x[..., 2i+1, 2j+1]=x11。
    用 stack(dim=3) + stack(dim=2) 得到 [b,c,h,w,2,2]，再用 permute+reshape
    到位，避免对 6 维张量误用 4 维索引。"""
    x00 = (ll + lh + hl + hh) / 2.0
    x01 = (ll + lh - hl - hh) / 2.0
    x10 = (ll - lh + hl - hh) / 2.0
    x11 = (ll - lh - hl + hh) / 2.0
    b, c, h, w = ll.shape
    # [b,c,h,w,2,2] -> [b,c,h,2,w,2] -> [b,c,2h,2w]
    x = torch.stack([x00, x01, x10, x11], dim=4)          # [b,c,h,w,4]
    x = x.view(b, c, h, w, 2, 2)                            # 最后两维: (row, col)
    x = x.permute(0, 1, 2, 4, 3, 5).contiguous()            # [b,c,h,2,w,2]
    return x.view(b, c, h * 2, w * 2)


def wavelet_packet_augment(imgs, levels=2, rho=0.3):
    """小波包增强 + 伪域生成：随机缩放高频子带，并在 batch 内交换高频细节。"""
    # --- 时序/1D 适配（2026-12-10）------------------------------------------
    # 原实现针对 4D 图像 (B,C,H,W)；1D 振动谱是 (B,1,L)。把 L 折叠成 (H,W)
    # 二维图块后，原封不动复用 2D Haar 分解 / 高频缩放 / 跨样本交换 / 重构
    # 机制，最后折回 (B,1,L)。不改 main()、site_train_*、loss、聚合、evaluate。
    import math
    b, c, l = imgs.shape
    h = int(math.isqrt(l))
    while h > 1 and l % h != 0:
        h -= 1
    w = l // h
    x4 = imgs.reshape(b, c, h, w)
    out = x4
    coeffs = []
    for _ in range(levels):
        ll, lh, hl, hh = haar_decompose(out)
        coeffs.append((lh, hl, hh))
        out = ll
    aug_coeffs = []
    b = imgs.shape[0]
    perm = torch.randperm(b, device=imgs.device)
    for lh, hl, hh in coeffs:
        # 尺度扰动（纹理强度变化）
        s_lh = 1.0 + (torch.rand(1, device=imgs.device).item() * 2 - 1) * rho
        s_hl = 1.0 + (torch.rand(1, device=imgs.device).item() * 2 - 1) * rho
        s_hh = 1.0 + (torch.rand(1, device=imgs.device).item() * 2 - 1) * rho
        lh_a = lh * s_lh
        hl_a = hl * s_hl
        hh_a = hh * s_hh
        # 伪域生成：跨样本交换高频细节，模拟跨域纹理/风格混合
        lh_a = lh_a[perm]
        hl_a = hl_a[perm]
        hh_a = hh_a[perm]
        aug_coeffs.append((lh_a, hl_a, hh_a))
    for (lh, hl, hh) in reversed(aug_coeffs):
        out = haar_reconstruct(out, lh, hl, hh)
    if out.shape[2:] != x4.shape[2:]:
        out = nn.functional.interpolate(out, size=x4.shape[2:],
                                        mode='bilinear', align_corners=False)
    # 归一化图像大致落在 [-3, 3]，做温和截断防止数值爆炸
    return out.reshape(b, c, l).clamp(-4.0, 4.0)


def iter_fmdg(dataloader):
    for loader in dataloader:
        if loader is None or isinstance(loader, int):
            continue
        for imgs, labels, domains in loader:
            yield imgs, labels, domains


def site_train_wavelet(comm_round, site_name, model_fe, model_cls,
                       optimizer_fe, optimizer_cls, dataloader, log_ten, args):
    model_fe.train()
    model_cls.train()
    criterion = nn.CrossEntropyLoss()
    tbar = tqdm(range(args.local_epochs))
    for ep in tbar:
        tbar.set_description(f'{site_name}_wavelet_pdg')
        for imgs, labels, _ in iter_fmdg(dataloader):
            imgs = imgs.cuda()
            labels = labels.cuda().long()
            if random.random() < args.wp_prob:
                imgs = wavelet_packet_augment(imgs, args.wp_levels, args.wp_rho)
            feats = model_fe(imgs)
            loss = criterion(model_cls(feats), labels)
            optimizer_fe.zero_grad()
            optimizer_cls.zero_grad()
            loss.backward()
            optimizer_fe.step()
            optimizer_cls.step()
            log_ten.add_scalar(f'{site_name}_train_loss', float(loss.detach()),
                               comm_round * args.local_epochs + ep)


def evaluate(model_fe, model_cls, target_dataloader):
    model_fe.eval()
    model_cls.eval()
    preds, ys = [], []
    with torch.no_grad():
        for imgs, labels, _ in target_dataloader:
            out = model_cls(model_fe(imgs.cuda()))
            preds.append(out.argmax(dim=1).cpu().numpy())
            ys.append(np.asarray(labels))
    return float((np.concatenate(preds) == np.concatenate(ys)).mean())


def main():
    args = get_argparse()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    now = datetime.datetime.now().strftime('%b%d_%H-%M-%S')
    log_dir = f'{args.root_dir}/{args.task}_w0={args.w0}/{now}'
    log_ten = SummaryWriter(log_dir)
    log_file = Get_Logger(file_name=log_dir + 'train.log', display=args.display)
    acc_text = open(log_dir + '/acc.txt', 'w')
    Save_Hyperparameter(log_dir, args)

    source_paths = [os.path.join(args.dataroot, args.task, str(k)) for k in range(3)]
    target_path = os.path.join(args.dataroot, args.task, '3')
    dataloader_dict = {
        f's{k}': get_raw_mix_source(source_paths[k], batch_size=args.batch_size)
        for k in range(3)
    }
    target_dataloader = get_raw_target(target_path, batch_size=args.batch_size)
    client_list = list(dataloader_dict.keys())

    global_fe, global_cls, model_fe, model_cls, opt_fe, opt_cls, sch_fe, sch_cls = \
        GetFedModelPACS(args, args.num_classes, client_list)
    weight_dict = Cal_Weight_Dict(dataloader_dict, client_list)
    FedUpdate(model_fe, model_cls, global_fe, global_cls)

    best_acc, best_comm, comms = 0.0, 0, 1
    for i in range(args.comm + 1):
        for site in client_list:
            site_train_wavelet(i, site, model_fe[site], model_cls[site],
                               opt_fe[site], opt_cls[site], dataloader_dict[site],
                               log_ten, args)
        FedAvg(model_fe, model_cls, weight_dict, global_fe, global_cls)
        FedUpdate(model_fe, model_cls, global_fe, global_cls)
        torch.cuda.empty_cache()

        acc = evaluate(global_fe, global_cls, target_dataloader)
        log_ten.add_scalar('target_acc', acc, i)
        log_file.info(f'Round {i:3d} | target acc {acc * 100:.2f}%')
        if acc > best_acc:
            best_acc, best_comm = acc, comms
        acc_text.write(f'acc_test:{comms} {acc}\n')
        acc_text.flush()
        comms += 1
    with open(f'{args.root_dir}/allacc.txt', 'a') as f:
        f.write(f'{args.task} {best_acc} {best_comm} {acc}\n')


if __name__ == '__main__':
    main()
