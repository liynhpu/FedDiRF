# [CWRU80 ADAPT] 官方 CWRU Data_train 单域 256 点 / 10 类；
# 仅替换数据加载器、256 点模型工厂、dataroot/task/root_dir 默认值；
# 算法主循环与 argparse 默认超参保持原样（未使用 lr=5e-4 调参结果）。
# FedSDAF (arXiv 2025, ref [22]) 框架内机制复现 —— 非官方实现。
# 核心机制：Source Domain Awareness —— 用域分类器对每个客户端混合域样本的识别置信度
#           估计"源域贡献"，据此调整联邦聚合权重（置信度高的客户端贡献更大）。
# 与官方实现的关系：原论文面向单源域 DG + 自有网络；本文在 FedDiRF 多头框架内复现
#           "源域感知加权"这一个聚合机制，其余（ResNet18、FMDG 数据、两阶段训练、测试协议）
#           与 FedDiRF 完全一致，保证 R6-3 的公平对比。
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
from utils.fed_merge_FADMix import Cal_Weight_Dict, FedAvgFADMix2A, FedUpdateFADMix
from utils.trainval_func_FADMix import site_trainFADMix2A, GetFedModelFADMix as GetFedModelFADMixPACS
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
    parser.add_argument('--note', type=str, default='FedSDAF')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help='threshold (interface parity)')
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/cwru80_20261211/FedSDAF')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--gen_input_size', type=float, default=256)  # KAT: Discriminator(256)+10 onehot=266; PACS 的 512 会 shape 崩
    parser.add_argument('--alpha', type=float, default=0.85)
    return parser.parse_args()


def source_domain_confidence(client_model, dataloader, max_batches=2):
    """源域感知置信度：域分类器在客户端混合域样本上的平均 max-softmax 置信度。"""
    fe_domain, cls_domain = client_model[4], client_model[5]
    fe_domain.eval()
    cls_domain.eval()
    conf_sum, n_batch = 0.0, 0
    with torch.no_grad():
        for domain_id, loader in enumerate(dataloader):
            if loader is None or isinstance(loader, int):
                continue
            for k, (imgs, _, domains) in enumerate(loader):
                imgs = imgs.cuda()
                probs = F.softmax(cls_domain(fe_domain(imgs)), dim=1)
                conf_sum += float(probs.max(dim=1)[0].mean())
                n_batch += 1
                if k + 1 >= max_batches:
                    break
    return conf_sum / max(n_batch, 1)


def sdaf_weights(sample_weight, confidence, temperature=1.0):
    """源域感知权重：样本量权重 × 源域置信度，再归一化。"""
    raw = {s: sample_weight[s] * (float(confidence.get(s, 0.5)) ** temperature)
           for s in sample_weight}
    total = sum(raw.values())
    return {s: raw[s] / total for s in sample_weight}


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
    FedUpdateFADMix(model_dict, global_model)

    best_acc, best_comm, comms = 0.0, 0, 1
    for i in range(args.comm + 1):
        for site in client_list:
            site_trainFADMix2A(
                i, site, args, model_dict[site], optimizer_dict[site],
                scheduler_dict[site], dataloader_dict[site], log_ten, metric,
                args.num_classes, args.gen_input_size, args.alpha)

        # === 唯一机制区别：用源域置信度调整聚合权重 ===
        confidence = {s: source_domain_confidence(model_dict[s], dataloader_dict[s])
                      for s in client_list}
        sdaf_weight = sdaf_weights(weight_dict, confidence)
        FedAvgFADMix2A(model_dict, weight_dict, weight_dict_cls_domain,
                       sdaf_weight, global_model)
        FedUpdateFADMix(model_dict, global_model)
        torch.cuda.empty_cache()

        # 测试协议与 FedDiRF 完全相同（域分类器 softmax 加权融合三个头）
        fe = global_model[0]
        heads = global_model[1]
        domain_fe, domain_cls = global_model[4], global_model[5]
        eval_loss, total_count = 0.0, 0
        predictions, y_true = [], []
        with torch.no_grad():
            for imgs, labels, _ in tqdm(target_dataloader, desc='testing '):
                imgs = imgs.cuda()
                labels = labels.cuda().long()
                f = fe(imgs)
                df = domain_fe(imgs)
                w = F.softmax(domain_cls(df), dim=1)
                pred = w[:, 0:1].expand(-1, args.num_classes) * heads[0](f)
                pred += w[:, 1:2].expand(-1, args.num_classes) * heads[1](f)
                pred += w[:, 2:3].expand(-1, args.num_classes) * heads[2](f)
                eval_loss += float(nn.CrossEntropyLoss()(pred, labels))
                total_count += imgs.shape[0]
                predictions.append(pred.argmax(dim=1).cpu().numpy())
                y_true.append(labels.cpu().numpy())
        _, acc, f1 = print_metric(predictions, y_true, eval_loss, total_count)
        log_ten.add_scalar('target_acc', acc, i)
        log_file.info(f'Round {i:3d} | target acc {acc * 100:.2f}% | f1 {f1:.4f} | '
                      f'source confidence {confidence}')
        if acc > best_acc:
            best_acc, best_comm = acc, comms
        acc_text.write(f'acc_test:{comms} {acc}\n')
        acc_text.flush()
        comms += 1
    with open(f'{args.root_dir}/allacc.txt', 'a') as f:
        f.write(f'{args.task} {best_acc} {best_comm} {acc}\n')


if __name__ == '__main__':
    main()
