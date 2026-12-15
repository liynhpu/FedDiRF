# [CWRU80 ADAPT] 官方 CWRU Data_train 单域 256 点 / 10 类；
# 仅替换数据加载器、256 点模型工厂、dataroot/task/root_dir 默认值；
# 算法主循环与 argparse 默认超参保持原样（未使用 lr=5e-4 调参结果）。
# Weakly Decoupled (KBS 2025) 框架内机制复现 —— 非官方实现。
# 核心机制：复用 FedDiRF 的多头分类器（每域一个头），在客户端 loss 上叠加两项：
#           (1) 域内方差惩罚：同一域内同类样本的特征方差最小化，提升类内紧凑性；
#           (2) 分类器输出方差最小化：三个域头对同一样本的输出方差最小化，促使多头一致。
#           其余（两阶段对抗生成训练、标准 FedAvg 聚合、域权重融合测试）与 FedDiRF 相同。
# 与官方实现的关系：原论文提出弱解耦多分类器结构；本文在 FedDiRF 框架内复现"多分类器 +
#           两个方差正则"的核心机制，统一 ResNet18 / FMDG 混合域数据 / 40 轮。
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
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.tensorboard.writer import SummaryWriter

from data.cwru_dataset_cwru80 import get_raw_1d_mix_source as get_raw_mix_source, get_raw_1d_mix_target as get_raw_target
from utils.log_utils import Get_Logger, Save_Hyperparameter
from utils.fed_merge_FADMix import Cal_Weight_Dict, FedAvgFADMix, FedUpdateFADMix
from utils.trainval_func_FADMix import (
    epoch_site_secondtrainFADMix2A, GetFedModelFADMix as GetFedModelFADMixPACS)
from utils.classification_metric import Classification
from sklearn.metrics import f1_score


def get_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=False, default='T1-A1', help='dataroot task')
    parser.add_argument('--dataroot', required=False,
                        default='/path/to/FedDiRF/dataset/CWRU/Data_train', help='dataroot')
    parser.add_argument('--num_classes', type=int, default=10)
    parser.add_argument('--num_domains', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--local_epochs1', type=int, default=5)
    parser.add_argument('--local_epochs2', type=int, default=10)
    parser.add_argument('--comm', type=int, default=40)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--step_size', type=float, default=0.2)
    parser.add_argument('--lr_policy', type=str, default='step', choices=['step'])
    parser.add_argument('--fair', type=str, default='acc', choices=['acc', 'loss'])
    parser.add_argument('--note', type=str, default='WeaklyDecoupled')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help='threshold (interface parity)')
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/cwru80_20261211/WeaklyDecoupled')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--gen_input_size', type=float, default=256)  # KAT: Discriminator(256)+10 onehot=266; PACS 的 512 会 shape 崩
    parser.add_argument('--alpha', type=float, default=0.85)
    parser.add_argument('--intra_var_coeff', type=float, default=0.01,
                        help='weight of intra-domain feature variance penalty')
    parser.add_argument('--out_var_coeff', type=float, default=0.1,
                        help='weight of cross-head output variance minimization')
    return parser.parse_args()


def intra_domain_variance(features, labels, num_classes):
    """域内同类特征方差（越小越紧凑）。"""
    var_list = []
    for c in range(num_classes):
        mask = (labels == c)
        if mask.sum() > 1:
            f = features[mask]
            var_list.append((f - f.mean(dim=0, keepdim=True)).pow(2).sum(dim=1).mean())
    if not var_list:
        return features.new_zeros(())
    return torch.stack(var_list).mean()


def head_output_variance(features, heads):
    """三个域分类头对同一样本输出概率的方差（越小越一致）。"""
    outs = torch.stack([head(features) for head in heads], dim=0)
    return outs.var(dim=0).mean()


def epoch_site_train_weakly(epochs, site_name, model, optimizer,
                            scheduler, dataloader, log_ten, args):
    fe, heads = model[0], model[1]
    domain_fe, domain_cls = model[4], model[5]
    for m in [fe, domain_fe, domain_cls] + list(heads):
        m.train()
    criterion = nn.CrossEntropyLoss()
    for domain in range(3):
        if dataloader[domain] is None or isinstance(dataloader[domain], int):
            continue
        for i, (imgs, labels, domains) in enumerate(dataloader[domain]):
            imgs = imgs.cuda()
            labels = labels.cuda().long()
            domains = domains.cuda().long()

            fcs = fe(imgs)
            dfcs = domain_fe(imgs)
            loss_label = criterion(heads[domain](fcs), labels)
            loss_domain = criterion(domain_cls(dfcs), domains)
            loss_intra = intra_domain_variance(fcs, labels, args.num_classes)
            loss_outvar = head_output_variance(fcs, heads)
            loss = (loss_label + loss_domain
                    + args.intra_var_coeff * loss_intra
                    + args.out_var_coeff * loss_outvar)

            opt_list = [optimizer[0], optimizer[1][domain],
                        optimizer[4], optimizer[5]]
            for opt in opt_list:
                opt.zero_grad()
            loss.backward()
            for opt in opt_list:
                opt.step()
            log_ten.add_scalar(f'{site_name}_weakly_loss', float(loss.detach()),
                               epochs * 100 + domain * 10 + i)
    scheduler[0].step()
    scheduler[1][domain].step()
    scheduler[4].step()
    scheduler[5].step()


def site_train_weakly(comm_round, site_name, args, model, optimizer,
                      scheduler, dataloader, log_ten, metric):
    tbar1 = tqdm(range(args.local_epochs1))
    for ep in tbar1:
        tbar1.set_description(f'{site_name}_weakly_stage1')
        epoch_site_train_weakly(comm_round * args.local_epochs1 + ep,
                                site_name, model, optimizer, scheduler,
                                dataloader, log_ten, args)
    tbar2 = tqdm(range(args.local_epochs2))
    for ep in tbar2:
        tbar2.set_description(f'{site_name}_weakly_stage2')
        epoch_site_secondtrainFADMix2A(comm_round * args.local_epochs2 + ep,
                                       site_name, model, optimizer, scheduler,
                                       dataloader, log_ten, metric,
                                       args.num_classes, args.gen_input_size,
                                       args.alpha)


def print_metric(predictions, y_true, loss, total_count):
    predictions = np.concatenate(predictions, axis=0)
    y_true = np.concatenate(y_true, axis=0)
    acc = float(np.mean(predictions == y_true))
    f1 = f1_score(y_true, predictions, average='weighted', zero_division=0)
    return loss / total_count, acc, f1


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

    metric = Classification()
    global_model, model_dict, optimizer_dict, scheduler_dict = \
        GetFedModelFADMixPACS(args, client_list)
    weight_dict, weight_dict_cls_domain = Cal_Weight_Dict(dataloader_dict, client_list)
    weight_dict_cls_std = {
        s: [weight_dict[s], weight_dict[s], weight_dict[s]] for s in client_list
    }
    FedUpdateFADMix(model_dict, global_model)

    best_acc, best_comm, comms = 0.0, 0, 1
    for i in range(args.comm + 1):
        for site in client_list:
            site_train_weakly(i, site, args, model_dict[site],
                              optimizer_dict[site], scheduler_dict[site],
                              dataloader_dict[site], log_ten, metric)
        FedAvgFADMix(model_dict, weight_dict, weight_dict_cls_std, global_model)
        FedUpdateFADMix(model_dict, global_model)
        torch.cuda.empty_cache()

        fe, heads = global_model[0], global_model[1]
        domain_fe, domain_cls = global_model[4], global_model[5]
        eval_loss, total_count = 0.0, 0
        predictions, y_true = [], []
        with torch.no_grad():
            for imgs, labels, _ in tqdm(target_dataloader, desc='testing '):
                imgs = imgs.cuda()
                labels = labels.cuda().long()
                f = fe(imgs)
                w = F.softmax(domain_cls(domain_fe(imgs)), dim=1)
                pred = w[:, 0:1].expand(-1, args.num_classes) * heads[0](f)
                pred += w[:, 1:2].expand(-1, args.num_classes) * heads[1](f)
                pred += w[:, 2:3].expand(-1, args.num_classes) * heads[2](f)
                eval_loss += float(nn.CrossEntropyLoss()(pred, labels))
                total_count += imgs.shape[0]
                predictions.append(pred.argmax(dim=1).cpu().numpy())
                y_true.append(labels.cpu().numpy())
        _, acc, f1 = print_metric(predictions, y_true, eval_loss, total_count)
        log_ten.add_scalar('target_acc', acc, i)
        log_file.info(f'Round {i:3d} | target acc {acc * 100:.2f}% | f1 {f1:.4f}')
        if acc > best_acc:
            best_acc, best_comm = acc, comms
        acc_text.write(f'acc_test:{comms} {acc}\n')
        acc_text.flush()
        comms += 1
    with open(f'{args.root_dir}/allacc.txt', 'a') as f:
        f.write(f'{args.task} {best_acc} {best_comm} {acc}\n')


if __name__ == '__main__':
    main()
