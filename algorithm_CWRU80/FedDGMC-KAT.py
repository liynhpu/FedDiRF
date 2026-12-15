# [CWRU80 ADAPT] 官方 CWRU Data_train 单域 256 点 / 10 类；
# 仅替换数据加载器、256 点模型工厂、dataroot/task/root_dir 默认值；
# 算法主循环与 argparse 默认超参保持原样（未使用 lr=5e-4 调参结果）。
# FedDGMC (TII 2024, ref [15]) 框架内机制复现 —— 非官方实现。
# 核心机制：两阶段客户端训练（阶段1 普通 CE；阶段2 CE + 跨域 MMD 得到域无关表示）
#           + 鲁棒聚合（按客户端域间差异 MMD 反比调整 FedAvg 权重，域差异越大权重越低）。
# 与官方实现的关系：原论文为每客户端单域 + 自有 backbone；本文在 FedDiRF 框架内复现
#           "域无关模型 + 差异感知聚合"两个核心机制，统一 ResNet18 / FMDG 混合域数据 / 40 轮。
# 因此本脚本是"机制复现"而非论文的逐行复刻；数值仅用于公平对比，不作为原论文复现结果。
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
from utils.mmd import MMD_loss


def get_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=False, default='T1-A1', help='dataroot task')
    parser.add_argument('--dataroot', required=False,
                        default='/path/to/FedDiRF/dataset/CWRU/Data_train', help='dataroot')
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--num_domains', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--local_epochs1', type=int, default=5, help='stage-1 (CE) epochs')
    parser.add_argument('--local_epochs2', type=int, default=10, help='stage-2 (MMD) epochs')
    parser.add_argument('--local_epochs', type=int, default=5, help='kept for interface parity')
    parser.add_argument('--comm', type=int, default=40)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--step_size', type=float, default=0.2)
    parser.add_argument('--lr_policy', type=str, default='step', choices=['step'])
    parser.add_argument('--fair', type=str, default='acc', choices=['acc', 'loss'])
    parser.add_argument('--note', type=str, default='FedDGMC')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help='threshold (interface parity)')
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/cwru80_20261211/FedDGMC')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--alpha', type=float, default=0.85,
                        help='weight of stage-2 CE vs MMD (interface parity)')
    parser.add_argument('--mmd_coeff', type=float, default=0.1,
                        help='strength of cross-domain MMD regularization')
    parser.add_argument('--balance', type=float, default=0.5,
                        help='0=only discrepancy weight, 1=only sample-size weight')
    return parser.parse_args()


def iter_fmdg(dataloader):
    """遍历一个客户端的 FMDG 混合域 dataloader 列表（空域用 0 占位）。"""
    for domain_id, loader in enumerate(dataloader):
        if loader is None or isinstance(loader, int):
            continue
        for imgs, labels, domains in loader:
            yield domain_id, imgs, labels, domains


def site_train_dgmc(comm_round, site_name, model_fe, model_cls,
                    optimizer_fe, optimizer_cls, dataloader, log_ten,
                    args, num_classes):
    """两阶段客户端训练，返回本轮平均域间 MMD（供聚合权重使用）。"""
    model_fe.train()
    model_cls.train()
    criterion = nn.CrossEntropyLoss()
    mmd_criterion = MMD_loss(kernel_type='linear')

    # 阶段 1：域内监督 CE
    tbar1 = tqdm(range(args.local_epochs1))
    for ep in tbar1:
        tbar1.set_description(f'{site_name}_stage1_CE')
        for _, imgs, labels, _ in iter_fmdg(dataloader):
            imgs = imgs.cuda()
            labels = labels.cuda().long()
            feats = model_fe(imgs)
            loss = criterion(model_cls(feats), labels)
            optimizer_fe.zero_grad()
            optimizer_cls.zero_grad()
            loss.backward()
            optimizer_fe.step()
            optimizer_cls.step()

    # 阶段 2：域无关表示 —— CE + 当前域特征与其他域参考特征的 MMD
    tbar2 = tqdm(range(args.local_epochs2))
    mmd_sum, mmd_cnt = 0.0, 0
    for ep in tbar2:
        tbar2.set_description(f'{site_name}_stage2_MMD')
        # 每个 epoch 重新采样一次参考特征（detach，避免跨域图连接）
        ref_feats = {}
        with torch.no_grad():
            for domain_id, imgs, _, _ in iter_fmdg(dataloader):
                if domain_id not in ref_feats:
                    ref_feats[domain_id] = model_fe(imgs.cuda()).detach()
        if len(ref_feats) < 2:
            continue
        for domain_id, imgs, labels, _ in iter_fmdg(dataloader):
            imgs = imgs.cuda()
            labels = labels.cuda().long()
            feats = model_fe(imgs)
            loss_ce = criterion(model_cls(feats), labels)
            mmd_list = [mmd_criterion(feats, ref)
                        for d, ref in ref_feats.items() if d != domain_id]
            if not mmd_list:
                continue
            mmd_val = torch.stack(mmd_list).mean()
            loss = loss_ce + args.mmd_coeff * mmd_val
            optimizer_fe.zero_grad()
            optimizer_cls.zero_grad()
            loss.backward()
            optimizer_fe.step()
            optimizer_cls.step()
            mmd_sum += float(mmd_val.detach())
            mmd_cnt += 1
    return mmd_sum / max(mmd_cnt, 1)


def dgmc_weights(sample_weight, mmd_value, balance=0.5):
    """FedDGMC 鲁棒聚合权重：域间差异越大，权重越低；与样本量权重线性折中。"""
    inv = {s: 1.0 / (float(mmd_value.get(s, 0.0)) + 1e-6) for s in sample_weight}
    z = sum(inv.values())
    mixed = {s: balance * sample_weight[s] + (1.0 - balance) * inv[s] / z
             for s in sample_weight}
    total = sum(mixed.values())
    return {s: mixed[s] / total for s in sample_weight}


def evaluate(model_fe, model_cls, target_dataloader):
    model_fe.eval()
    model_cls.eval()
    preds, ys = [], []
    with torch.no_grad():
        for imgs, labels, _ in target_dataloader:
            out = model_cls(model_fe(imgs.cuda()))
            preds.append(out.argmax(dim=1).cpu().numpy())
            ys.append(np.asarray(labels))
    preds = np.concatenate(preds)
    ys = np.concatenate(ys)
    return float((preds == ys).mean())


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
    sample_weight = Cal_Weight_Dict(dataloader_dict, client_list)
    FedUpdate(model_fe, model_cls, global_fe, global_cls)

    best_acc, best_comm, comms = 0.0, 0, 1
    for i in range(args.comm + 1):
        mmd_losses = {}
        for site in client_list:
            mmd_losses[site] = site_train_dgmc(
                i, site, model_fe[site], model_cls[site],
                opt_fe[site], opt_cls[site], dataloader_dict[site],
                log_ten, args, args.num_classes)
        robust_weight = dgmc_weights(sample_weight, mmd_losses, args.balance)
        FedAvg(model_fe, model_cls, robust_weight, global_fe, global_cls)
        FedUpdate(model_fe, model_cls, global_fe, global_cls)
        torch.cuda.empty_cache()

        acc = evaluate(global_fe, global_cls, target_dataloader)
        log_ten.add_scalar('target_acc', acc, i)
        log_file.info(f'Round {i:3d} | target acc {acc * 100:.2f}% | '
                      f'weights {robust_weight}')
        if acc > best_acc:
            best_acc, best_comm = acc, comms
        acc_text.write(f'acc_test:{comms} {acc}\n')
        acc_text.flush()
        comms += 1
    with open(f'{args.root_dir}/allacc.txt', 'a') as f:
        f.write(f'{args.task} {best_acc} {best_comm} {acc}\n')


if __name__ == '__main__':
    main()
