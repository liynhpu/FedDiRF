# [CWRU80 ADAPT] 官方 CWRU Data_train 单域 256 点 / 10 类；
# 仅替换数据加载器、256 点模型工厂、dataroot/task/root_dir 默认值；
# 算法主循环与 argparse 默认超参保持原样（未使用 lr=5e-4 调参结果）。
# Pseudo-Siamese (IJMLC 2024, ref [16]) 框架内机制复现 —— 非官方实现。
# 核心机制：伪孪生结构 —— 每个客户端维护"本地 encoder"与"上一轮全局 encoder"的共享架构双分支，
#           同一批样本分别过两个 encoder，用交叉分类损失（本地头分类全局特征 + 本地特征分类）
#           与特征一致性约束度量 client-global 差异；聚合时按参数/表征差异做鲁棒加权。
# 与官方实现的关系：原论文用专门的孪生网络 + cross-classification loss；本文用 FedDiRF 的
#           ResNet18 encoder 充当双分支（全局分支为冻结快照），只复现"差异度量 + 鲁棒聚合"
#           机制，统一 FMDG 混合域数据 / 40 轮，保证公平对比。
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
    parser.add_argument('--note', type=str, default='PseudoSiamese')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help='threshold (interface parity)')
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/cwru80_20261211/PseudoSiamese')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--alpha', type=float, default=0.85, help='interface parity')
    parser.add_argument('--cross_coeff', type=float, default=0.5,
                        help='weight of cross-classification + feature consistency loss')
    parser.add_argument('--balance', type=float, default=0.5,
                        help='0=only discrepancy weight, 1=only sample-size weight')
    return parser.parse_args()


def iter_fmdg(dataloader):
    for loader in dataloader:
        if loader is None or isinstance(loader, int):
            continue
        for imgs, labels, domains in loader:
            yield imgs, labels, domains


def site_train_siamese(comm_round, site_name, model_fe, model_cls,
                       global_fe, optimizer_fe, optimizer_cls,
                       dataloader, log_ten, args):
    """伪孪生本地训练：本地特征 + 全局特征双分支的交叉分类与一致性约束。"""
    model_fe.train()
    model_cls.train()
    global_fe.eval()
    criterion = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    tbar = tqdm(range(args.local_epochs))
    for ep in tbar:
        tbar.set_description(f'{site_name}_pseudo_siamese')
        for imgs, labels, _ in iter_fmdg(dataloader):
            imgs = imgs.cuda()
            labels = labels.cuda().long()
            f_local = model_fe(imgs)
            with torch.no_grad():
                f_global = global_fe(imgs)
            p_local = model_cls(f_local)
            p_cross = model_cls(f_global)  # 本地头分类全局特征：交叉分类
            loss_ce = criterion(p_local, labels)
            loss_cross = criterion(p_cross, labels)
            loss_cons = mse(f_local, f_global)
            loss = loss_ce + args.cross_coeff * (loss_cross + loss_cons)
            optimizer_fe.zero_grad()
            optimizer_cls.zero_grad()
            loss.backward()
            optimizer_fe.step()
            optimizer_cls.step()
            log_ten.add_scalar(f'{site_name}_train_loss', float(loss.detach()),
                               comm_round * args.local_epochs + ep)


def client_global_discrepancy(model_fe, global_fe):
    """client-global 参数差异（相对 Frobenius 范数平方），用于鲁棒聚合。"""
    num, den = 0.0, 0.0
    with torch.no_grad():
        for (_, p_local), (_, p_global) in zip(
                model_fe.named_parameters(), global_fe.named_parameters()):
            num += float(((p_local - p_global) ** 2).sum())
            den += float((p_global ** 2).sum())
    return num / (den + 1e-8)


def siamese_weights(sample_weight, discrepancy, balance=0.5):
    """差异越大权重越低（鲁棒聚合），与样本量权重折中。"""
    inv = {s: 1.0 / (float(discrepancy.get(s, 0.0)) + 1e-6) for s in sample_weight}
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
            site_train_siamese(i, site, model_fe[site], model_cls[site],
                               global_fe, opt_fe[site], opt_cls[site],
                               dataloader_dict[site], log_ten, args)
        discrepancy = {s: client_global_discrepancy(model_fe[s], global_fe)
                       for s in client_list}
        robust_weight = siamese_weights(weight_dict, discrepancy, args.balance)
        FedAvg(model_fe, model_cls, robust_weight, global_fe, global_cls)
        FedUpdate(model_fe, model_cls, global_fe, global_cls)
        torch.cuda.empty_cache()

        acc = evaluate(global_fe, global_cls, target_dataloader)
        log_ten.add_scalar('target_acc', acc, i)
        log_file.info(f'Round {i:3d} | target acc {acc * 100:.2f}% | '
                      f'discrepancy {discrepancy}')
        if acc > best_acc:
            best_acc, best_comm = acc, comms
        acc_text.write(f'acc_test:{comms} {acc}\n')
        acc_text.flush()
        comms += 1
    with open(f'{args.root_dir}/allacc.txt', 'a') as f:
        f.write(f'{args.task} {best_acc} {best_comm} {acc}\n')


if __name__ == '__main__':
    main()
