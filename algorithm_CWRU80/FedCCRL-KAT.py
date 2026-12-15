# [CWRU80 ADAPT] 官方 CWRU Data_train 单域 256 点 / 10 类；
# 仅替换数据加载器、256 点模型工厂、dataroot/task/root_dir 默认值；
# 算法主循环与 argparse 默认超参保持原样（未使用 lr=5e-4 调参结果）。
# FedCCRL (arXiv 2024, ref [23]) 框架内机制复现 —— 非官方实现。
# 核心机制：Cross-Client Representation Learning —— 客户端本地 loss 增加
#           "跨客户端原型一致性"项：把本客户端各类别特征原型与上轮全局原型（=其他客户端
#           原型的平均）对齐，从而学得跨客户端一致的表征；聚合仍用标准 FedAvg。
# 与官方实现的关系：原论文为独立客户端集 + 自有 backbone；本文在 FedDiRF 框架内只复现
#           "原型对齐"这一核心 loss 机制，统一 ResNet18 / FMDG 混合域数据 / 40 轮。
# 因此本脚本是"机制复现"而非论文逐行复刻；数值仅用于公平对比。
# KAT/1D adaptation: only the data loader and model factory are swapped; the algorithmic mechanism is line-for-line identical to the PACS version. Re-implementation, not official code.
import sys
import os
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import argparse
import datetime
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
    parser.add_argument('--note', type=str, default='FedCCRL')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help='threshold (interface parity)')
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/cwru80_20261211/FedCCRL')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--alpha', type=float, default=0.85, help='interface parity')
    parser.add_argument('--ccrl_coeff', type=float, default=0.1,
                        help='weight of cross-client prototype consistency')
    return parser.parse_args()


def iter_fmdg(dataloader):
    for loader in dataloader:
        if loader is None or isinstance(loader, int):
            continue
        for imgs, labels, domains in loader:
            yield imgs, labels, domains


def batch_prototypes(features, labels, num_classes):
    """计算 batch 内每个类别的特征原型（均值）及对应样本数。"""
    feat_dim = features.shape[1]
    proto_sum = features.new_zeros(num_classes, feat_dim)
    counts = features.new_zeros(num_classes)
    for c in range(num_classes):
        mask = (labels == c)
        if mask.any():
            proto_sum[c] = features[mask].mean(dim=0)
            counts[c] = float(mask.sum())
    return proto_sum, counts


def site_train_ccrl(comm_round, site_name, model_fe, model_cls,
                    optimizer_fe, optimizer_cls, dataloader, log_ten,
                    args, global_prototypes):
    """本地训练：CE + 跨客户端原型一致性；返回本客户端原型累计量与样本数。"""
    model_fe.train()
    model_cls.train()
    criterion = nn.CrossEntropyLoss()
    proto_sum_total, proto_count_total = None, None

    tbar = tqdm(range(args.local_epochs))
    for ep in tbar:
        tbar.set_description(f'{site_name}_CCRL')
        for imgs, labels, _ in iter_fmdg(dataloader):
            imgs = imgs.cuda()
            labels = labels.cuda().long()
            feats = model_fe(imgs)
            probs = model_cls(feats)
            loss = criterion(probs, labels)

            proto_sum, counts = batch_prototypes(feats.detach(), labels, args.num_classes)
            if proto_sum_total is None:
                proto_sum_total = proto_sum.clone()
                proto_count_total = counts.clone()
            else:
                proto_sum_total += proto_sum
                proto_count_total += counts

            if global_prototypes is not None:
                mask = counts > 0
                if mask.any():
                    diff = (proto_sum - global_prototypes.detach())[mask]
                    loss_proto = diff.pow(2).mean()
                    loss = loss + args.ccrl_coeff * loss_proto

            optimizer_fe.zero_grad()
            optimizer_cls.zero_grad()
            loss.backward()
            optimizer_fe.step()
            optimizer_cls.step()
            log_ten.add_scalar(f'{site_name}_train_loss', float(loss.detach()),
                               comm_round * args.local_epochs + ep)
    return proto_sum_total, proto_count_total


def aggregate_prototypes(client_prototypes):
    """把各客户端原型按类别样本数加权平均，得到下一轮的全局原型。"""
    total_sum = None
    total_count = None
    for proto_sum, counts in client_prototypes.values():
        total_sum = proto_sum if total_sum is None else total_sum + proto_sum
        total_count = counts if total_count is None else total_count + counts
    # total_sum: [C, D]，total_count: [C]；需在第 1 维扩维才能按类广播
    safe_count = total_count.clamp(min=1.0).unsqueeze(1)
    return total_sum / safe_count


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

    global_prototypes = None
    best_acc, best_comm, comms = 0.0, 0, 1
    for i in range(args.comm + 1):
        client_prototypes = {}
        for site in client_list:
            client_prototypes[site] = site_train_ccrl(
                i, site, model_fe[site], model_cls[site],
                opt_fe[site], opt_cls[site], dataloader_dict[site],
                log_ten, args, global_prototypes)
        global_prototypes = aggregate_prototypes(client_prototypes)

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
