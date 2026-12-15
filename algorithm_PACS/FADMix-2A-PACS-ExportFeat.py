# -*- coding: utf-8 -*-
"""
FedDiRF 特征导出脚本（解耦定量证据 F1 / 混合质量 F2 用）。

与 FADMix-2A-PACS.py 训练流程完全一致，唯一区别：
  在最后一轮测试时，把 DIFL 通路的 FA (global_model_fe) 与 DSFL 通路的
  FS (global_model_domain_fe) 的中间特征、标签、域标签、域融合权重、
  三个域头的预测概率全部 dump 成 npy，供离线计算 HSIC/CKA/正交性/
  kBET/ASW_batch/类内紧凑度 等指标。

注意：本脚本只新增文件，不改动任何现有代码。原代码不保存 checkpoint，
      故必须重训一次才能拿到训练好的模型特征。

输出：<root_dir>/features_<task>.npz，字段：
  target_fa, target_fs, target_label, target_domain, target_weight, target_prob, target_pred
  source_fa, source_fs, source_label, source_domain   (三个源客户端的越低越好混合域样本)
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import argparse
from utils.log_utils import *
from tensorboardX import SummaryWriter
from data.pacs_dataset import *
from utils.classification_metric import Classification
from utils.fed_merge_FADMix import Cal_Weight_Dict, FedUpdateFADMix, FedAvgFADMix2A
from utils.trainval_func_FADMix_pacs import site_trainFADMix2A, GetFedModelFADMixPACS
import datetime
from easydl import *
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn
import numpy as np


def get_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=False, default='T1-S1-0')
    parser.add_argument('--dataroot', required=False,
                        default='/root/FedDiRF/dataset/PACS')
    parser.add_argument('--num_classes', type=int, default=7)
    parser.add_argument('--num_domains', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--local_epochs1', type=int, default=5)
    parser.add_argument('--local_epochs2', type=int, default=10)
    parser.add_argument('--comm', type=int, default=40)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--step_size', type=float, default=0.2)
    parser.add_argument('--lr_policy', type=str, default='step', choices=['step'])
    parser.add_argument('--fair', type=str, default='acc', choices=['acc', 'loss'])
    parser.add_argument('--note', type=str, default='generalization_adjustment')
    parser.add_argument('--display', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5)
    parser.add_argument('--root_dir', type=str, default='/path/to/FedDiRF/logs/FeatExport')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--gen_input_size', type=float, default=512)
    parser.add_argument('--alpha', type=float, default=0.85)
    return parser.parse_args()


@torch.no_grad()
def dump_features(args, model, target_dataloader, source_dataloaders):
    """训练完成后，用固定 transform 前向一遍，导出 FA / FS 两条通路特征。"""
    fe = model[0]
    heads = model[1]
    generator, discriminator, domain_fe, domain_cls = model[2], model[3], model[4], model[5]
    fe.eval(); domain_fe.eval()
    for h in heads: h.eval()
    domain_cls.eval()

    def forward_batch(im):
        fa = fe.forward(im)
        fs = domain_fe.forward(im)
        p0 = heads[0].forward(fa)
        p1 = heads[1].forward(fa)
        p2 = heads[2].forward(fa)
        weight = F.softmax(domain_cls(fs), dim=1)
        n = im.shape[0]
        prob = (weight[:, 0:1].expand(n, args.num_classes) * p0 +
                weight[:, 1:2].expand(n, args.num_classes) * p1 +
                weight[:, 2:3].expand(n, args.num_classes) * p2)
        return fa, fs, weight, prob

    # ---- 目标域测试集 ----
    t_fa, t_fs, t_lab, t_dom, t_w, t_prob, t_pred = [], [], [], [], [], [], []
    for im, label, domain in target_dataloader:
        im = im.cuda()
        fa, fs, w, prob = forward_batch(im)
        t_fa.append(fa.cpu().numpy())
        t_fs.append(fs.cpu().numpy())
        t_w.append(w.cpu().numpy())
        t_prob.append(prob.cpu().numpy())
        t_pred.append(prob.argmax(dim=1).cpu().numpy())
        t_lab.append(np.asarray(label).reshape(-1))
        t_dom.append(np.asarray(domain).reshape(-1))

    # ---- 源域混合样本（三个客户端 × 三个域）----
    s_fa, s_fs, s_lab, s_dom = [], [], [], []
    for client_loaders in source_dataloaders:
        for dll in client_loaders:
            if dll == 0:
                continue
            for im, label, domain in dll:
                im = im.cuda()
                fa, fs, w, prob = forward_batch(im)
                s_fa.append(fa.cpu().numpy())
                s_fs.append(fs.cpu().numpy())
                s_lab.append(np.asarray(label).reshape(-1))
                s_dom.append(np.asarray(domain).reshape(-1))

    cat = lambda xs: np.concatenate(xs, axis=0) if xs else np.zeros((0,))
    out = dict(
        target_fa=cat(t_fa), target_fs=cat(t_fs),
        target_label=cat(t_lab), target_domain=cat(t_dom),
        target_weight=cat(t_w), target_prob=cat(t_prob), target_pred=cat(t_pred),
        source_fa=cat(s_fa), source_fs=cat(s_fs),
        source_label=cat(s_lab), source_domain=cat(s_dom),
    )
    save_path = os.path.join(args.root_dir, 'features_%s.npz' % args.task)
    np.savez_compressed(save_path, **out)
    print('[ExportFeat] saved %s' % save_path, flush=True)
    for k, v in out.items():
        print('  %s: %s' % (k, v.shape), flush=True)


def main():
    args = get_argparse()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    now = datetime.datetime.now().strftime('%b%d_%H-%M-%S')
    log_dir = f'{args.root_dir}/{args.task}_w0={args.w0}/{now}'
    os.makedirs(log_dir, exist_ok=True)
    log_ten = SummaryWriter(log_dir)
    log_file = Get_Logger(file_name=log_dir + 'train.log', display=args.display)
    acc_text = open(log_dir + '/acc.txt', 'w')
    Save_Hyperparameter(log_dir, args)

    src0_dataset_path = os.path.join(args.dataroot, args.task, "0")
    src1_dataset_path = os.path.join(args.dataroot, args.task, "1")
    src2_dataset_path = os.path.join(args.dataroot, args.task, "2")
    tgt_dataset_path = os.path.join(args.dataroot, args.task, "3")
    source0_dataloader = get_raw_mix_source(src0_dataset_path, batch_size=args.batch_size)
    source1_dataloader = get_raw_mix_source(src1_dataset_path, batch_size=args.batch_size)
    source2_dataloader = get_raw_mix_source(src2_dataset_path, batch_size=args.batch_size)
    target_dataloader = get_raw_target(tgt_dataset_path, batch_size=args.batch_size)

    source_clinet_name_dict = {'s0': 'client 0', 's1': 'client 1', 's2': 'client 2'}
    dataloader_dict = {'s0': source0_dataloader, 's1': source1_dataloader, 's2': source2_dataloader}
    client_list = list(source_clinet_name_dict.keys())

    metric = Classification()
    global_model, model_dict, optimizer_dict, scheduler_dict = GetFedModelFADMixPACS(args, client_list)
    weight_dict, weight_dict_cls_domain = Cal_Weight_Dict(dataloader_dict, client_list)
    weight_dict_ga = {s: 1. / 3. for s in client_list}
    FedUpdateFADMix(model_dict, global_model)
    best_acc, best_acc_comms, comms = 0, 0, 1

    for i in range(args.comm + 1):
        for domain_name in client_list:
            site_trainFADMix2A(i, domain_name, args, model_dict[domain_name],
                               optimizer_dict[domain_name], scheduler_dict[domain_name],
                               dataloader_dict[domain_name], log_ten, metric,
                               args.num_classes, args.gen_input_size, args.alpha)
        FedAvgFADMix2A(model_dict, weight_dict, weight_dict_cls_domain, weight_dict_ga, global_model)
        FedUpdateFADMix(model_dict, global_model)
        torch.cuda.empty_cache()

        # ---- test (fixed transform on server) ----
        global_model_fe = global_model[0]
        global_model_cls_domain0 = global_model[1][0]
        global_model_cls_domain1 = global_model[1][1]
        global_model_cls_domain2 = global_model[1][2]
        global_model_domain_fe = global_model[4]
        global_model_domain_cls = global_model[5]
        eval_loss, total_count = 0, 0
        predictions, y_true = [], []
        with torch.no_grad():
            for im, label, domain in tqdm(target_dataloader, desc='testing '):
                im = im.cuda()
                label = torch.tensor(label, dtype=torch.long).cuda()
                feature_test = global_model_fe.forward(im)
                feature_domain_test = global_model_domain_fe.forward(im)
                p0 = global_model_cls_domain0.forward(feature_test)
                p1 = global_model_cls_domain1.forward(feature_test)
                p2 = global_model_cls_domain2.forward(feature_test)
                weight = F.softmax(global_model_domain_cls(feature_domain_test), dim=1)
                n = im.shape[0]
                prediction = weight[:, 0:1].expand(n, args.num_classes) * p0
                prediction += weight[:, 1:2].expand(n, args.num_classes) * p1
                prediction += weight[:, 2:3].expand(n, args.num_classes) * p2
                eval_loss += nn.CrossEntropyLoss()(prediction, label)
                total_count += n
                predictions.append(prediction.argmax(dim=1).cpu().numpy())
                y_true.append(label.cpu().numpy())
        predictions = np.concatenate(predictions); y_true = np.concatenate(y_true)
        acc = float(np.mean(predictions == y_true))
        if acc > best_acc:
            best_acc, best_acc_comms = acc, comms
        acc_text.write(f"acc_test:{comms} {acc}\n"); acc_text.flush()
        comms += 1

    with open(f'{args.root_dir}/allacc.txt', "a") as f:
        f.write(f"{args.task} {best_acc} {best_acc_comms} {acc}\n")

    # 训练结束后导出特征
    dump_features(args, global_model, target_dataloader,
                  [source0_dataloader, source1_dataloader, source2_dataloader])


if __name__ == '__main__':
    main()
