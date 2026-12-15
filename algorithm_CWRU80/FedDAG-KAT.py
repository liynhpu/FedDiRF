# [CWRU80 ADAPT] 官方 CWRU Data_train 单域 256 点 / 10 类；
# 仅替换数据加载器、256 点模型工厂、dataroot/task/root_dir 默认值；
# 算法主循环与 argparse 默认超参保持原样（未使用 lr=5e-4 调参结果）。
# FedDAG (arXiv 2025, ref [33]) 框架内机制复现 —— 非官方实现（论文无公开代码）。
# 核心机制：联邦对抗生成 —— 复用 FedDiRF 本地生成器/判别器，先做标准两阶段域混合训练，
#           再让生成器在随机类别条件下合成"伪域特征样本"，用对抗损失 + 分类损失训练生成器，
#           并用合成样本回训域分类头，模拟论文"生成伪域图像扩充源域"的效果。
# 与官方实现的关系：原论文面向医学图像、完整 GAN 生成像素级伪域样本；本文在 FedDiRF 框架内
#           只复现"对抗生成 + 伪域样本参与训练"的机制（在特征空间生成，非像素级），
#           统一 ResNet18 / FMDG 混合域数据 / 40 轮，保证公平对比。
# 因此本脚本是"机制复现 + 合理简化"，不追求像素级 GAN 复现。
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
    epoch_site_trainFADMix, epoch_site_secondtrainFADMix2A,
    GetFedModelFADMix as GetFedModelFADMixPACS)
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
    parser.add_argument('--note', type=str, default='FedDAG')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help='threshold (interface parity)')
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/cwru80_20261211/FedDAG')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--gen_input_size', type=float, default=256)  # KAT: Discriminator(256)+10 onehot=266; PACS 的 512 会 shape 崩
    parser.add_argument('--alpha', type=float, default=0.85)
    parser.add_argument('--adv_coeff', type=float, default=0.1,
                        help='weight of adversarial loss on generated pseudo-domain features')
    return parser.parse_args()


def pseudo_domain_augment(comm_round, site_name, model, optimizer,
                          dataloader, log_ten, args):
    """对抗生成伪域特征样本，并用它训练生成器与域分类头。"""
    generator, discriminator = model[2], model[3]
    heads = model[1]
    gen_opt = optimizer[2]
    for domain_id, loader in enumerate(dataloader):
        if loader is None or isinstance(loader, int):
            continue
        for imgs, labels, _ in loader:
            labels = labels.cuda().long()
            b = labels.shape[0]
            labels_hot = torch.zeros(b, args.num_classes).cuda()
            labels_hot.scatter_(1, labels.view(-1, 1), 0.6)
            noise = torch.rand(b, int(args.gen_input_size)).cuda()

            # --- 生成器：合成伪域特征，欺骗判别器且能被分类头正确分类 ---
            generator.train()
            discriminator.eval()
            # 本步只更新生成器：临时冻结分类头与判别器，避免污染其梯度
            for p in heads[domain_id].parameters():
                p.requires_grad_(False)
            for p in discriminator.parameters():
                p.requires_grad_(False)
            gen_feature = generator(noise, labels_hot)
            pred = heads[domain_id](gen_feature)
            loss_cls = F.cross_entropy(pred, labels)
            loss_adv = torch.mean(torch.pow(1 - discriminator(labels_hot, gen_feature), 2))
            loss_gen = loss_cls + args.adv_coeff * loss_adv
            gen_opt.zero_grad()
            loss_gen.backward()
            gen_opt.step()
            for p in heads[domain_id].parameters():
                p.requires_grad_(True)
            for p in discriminator.parameters():
                p.requires_grad_(True)

            # --- 用合成伪域样本回训该域分类头（伪域样本参与监督）---
            generator.eval()
            with torch.no_grad():
                gen_feature = generator(noise, labels_hot)
            pred = heads[domain_id](gen_feature)
            loss_head = F.cross_entropy(pred, labels)
            head_opt = optimizer[1][domain_id]
            head_opt.zero_grad()
            loss_head.backward()
            head_opt.step()

            log_ten.add_scalar(f'{site_name}_dag_loss', float(loss_gen.detach()),
                               comm_round * args.local_epochs2 + domain_id)


def site_train_dag(comm_round, site_name, args, model, optimizer, scheduler,
                   dataloader, log_ten, metric):
    """阶段1 + 阶段2（与 FedDiRF 相同）+ 对抗伪域增强（FedDAG 的新增机制）。"""
    tbar1 = tqdm(range(args.local_epochs1))
    for ep in tbar1:
        tbar1.set_description(f'{site_name}_stage1')
        epoch_site_trainFADMix(comm_round * args.local_epochs1 + ep, site_name,
                               model, optimizer, scheduler, dataloader,
                               log_ten, metric)
    tbar2 = tqdm(range(args.local_epochs2))
    for ep in tbar2:
        tbar2.set_description(f'{site_name}_stage2')
        epoch_site_secondtrainFADMix2A(comm_round * args.local_epochs2 + ep,
                                       site_name, model, optimizer, scheduler,
                                       dataloader, log_ten, metric,
                                       args.num_classes, args.gen_input_size,
                                       args.alpha)
    pseudo_domain_augment(comm_round, site_name, model, optimizer,
                          dataloader, log_ten, args)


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
    # 标准 FedAvg：三个分类头都按客户端样本量聚合，隔离"对抗伪域生成"的净贡献
    weight_dict_cls_std = {
        s: [weight_dict[s], weight_dict[s], weight_dict[s]] for s in client_list
    }
    FedUpdateFADMix(model_dict, global_model)

    best_acc, best_comm, comms = 0.0, 0, 1
    for i in range(args.comm + 1):
        for site in client_list:
            site_train_dag(i, site, args, model_dict[site], optimizer_dict[site],
                           scheduler_dict[site], dataloader_dict[site],
                           log_ten, metric)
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
