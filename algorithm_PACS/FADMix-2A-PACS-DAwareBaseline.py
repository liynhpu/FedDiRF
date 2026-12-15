# 同架构 domain-aware baseline（E1 同架构对照）
# 目的：回应评审 R2-22 / R3-2 / R6-3（domain-aware baseline、same backbone and training budget under FMDG）
#
# 与 FedDiRF（FADMix-2A-PACS.py）完全相同的部分：
#   数据：get_raw_mix_source 读取 FMDG 混合域（data_features_train_0/1/2.npy + domains）
#   模型：GetFedModelFADMixPACS（共享 FE + 3 个域分类头 + 域FE/域分类器 + 生成器/判别器）
#   训练：site_trainFADMix2A 两阶段（local_epochs1 的 CE + local_epochs2 的 alpha 加权 CE+对抗）
#   测试：域分类器 softmax 权重融合 3 个域分类头
# 唯一区别：聚合用标准 FedAvg（所有模块按客户端样本量加权），
#          不含 GA 权重调整（weight_dict_ga）与按域解耦加权（weight_dict_cls_domain）。
# 解读：FedDiRF 与本 baseline 的精度差 = 聚合机制的净贡献。
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import argparse
from utils.log_utils import *
from torch.utils.tensorboard.writer import SummaryWriter
from data.pacs_dataset import *
from utils.classification_metric import Classification
from utils.fed_merge_FADMix import Cal_Weight_Dict, FedUpdateFADMix
from utils.fed_merge_FADMix_baseline import FedAvgFADMix2A_StdAvg
from utils.trainval_func_FADMix_pacs import site_trainFADMix2A, GetFedModelFADMixPACS
from utils.weight_adjust import refine_weight_dict_by_GA
import argparse
from ntpath import join
import time
from easydl import *
import datetime
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn

from network.asme_model import Encoder, CLS, AdversarialNetwork
if is_in_notebook():
    from tqdm import tqdm_notebook as tqdm
from torch import optim
from tensorboardX import SummaryWriter
import torch.backends.cudnn as cudnn
import os
from processDataset.cwru_dataset import *
from matplotlib import pyplot as plt
from PIL import Image
from torchvision import transforms
import seaborn as sns

cudnn.benchmark = True
cudnn.deterministic = True
import copy
from torchstat import stat

import numpy as np
from sklearn.metrics import f1_score
def print_metric(predictions, y_true, loss, total_count):
    predictions = np.concatenate(predictions, axis=0)
    y_true = np.concatenate(y_true, axis=0)
    acc = np.mean((predictions == y_true))
    f1 = f1_score(y_true, predictions, average='weighted')
    return loss / total_count, acc, f1

def get_argparse():
    parser = argparse.ArgumentParser()
    # dataset configs
    parser.add_argument('--task', required=False, default='T41_new', help='dataroot')
    parser.add_argument('--dataroot', required=False,
                        default='/path/to/FedDiRF/dataset/PACS', help='dataroot')
    parser.add_argument('--num_classes', help='number of classes default 10',
                        type=int, default=7)
    parser.add_argument('--num_domains', help='number of domains default 3',
                        type=int, default=3)
    parser.add_argument('--batch_size', help='batch_size', type=int, default=16)
    parser.add_argument('--local_epochs1', help='epochs number', type=int, default=5)
    parser.add_argument('--local_epochs2', help='epochs number', type=int, default=10)
    parser.add_argument('--comm', help='epochs number', type=int, default=40)
    parser.add_argument('--lr', help='learning rate', type=float, default=0.001)
    parser.add_argument('--step_size', help='rate weight step', type=float, default=0.2)
    parser.add_argument("--lr_policy", type=str, default='step', choices=['step'],
                        help="learning rate scheduler policy")
    parser.add_argument("--fair", type=str, default='acc', choices=['acc', 'loss'],
                        help="the fairness metric for FedAvg")
    parser.add_argument('--note', help='note of experimental settings', type=str,
                        default='domain_aware_fedavg_baseline')
    parser.add_argument('--display', help='display in controller', action='store_true')
    parser.add_argument('--w0', type=float, default=0.5, help="threshold value")
    parser.add_argument('--root_dir', type=str,
                        default="/tmp/FedDiRF_logs/DAwareBaseline", help="root dir")
    parser.add_argument('--gpu', type=str, default="0", help="gpu")
    parser.add_argument('--weight_decay', type=float, default=1e-5, help="weight_decay")
    parser.add_argument('--gen_input_size', type=float, default=512, help="gen_input_size")
    parser.add_argument('--alpha', type=float, default=0.85, help="alpha")
    return parser.parse_args()


def main():
    args = get_argparse()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    now = datetime.datetime.now().strftime('%b%d_%H-%M-%S')
    log_dir = f'{args.root_dir}/{args.task}_w0={args.w0}/{now}'
    log_ten = SummaryWriter(log_dir)
    log_file = Get_Logger(file_name=log_dir + 'train.log', display=args.display)
    acc_text = open(log_dir + '/acc.txt', 'w')
    Save_Hyperparameter(log_dir, args)
    '''dataset and dataloader'''
    src0_dataset_path = os.path.join(args.dataroot, args.task, "0")
    src1_dataset_path = os.path.join(args.dataroot, args.task, "1")
    src2_dataset_path = os.path.join(args.dataroot, args.task, "2")
    tgt_dataset_path = os.path.join(args.dataroot, args.task, "3")
    # 与 FedDiRF 相同：每个客户端读取混合域数据（_0/_1/_2 + domains）
    source0_dataloader = get_raw_mix_source(src0_dataset_path, batch_size=args.batch_size)
    source1_dataloader = get_raw_mix_source(src1_dataset_path, batch_size=args.batch_size)
    source2_dataloader = get_raw_mix_source(src2_dataset_path, batch_size=args.batch_size)
    target_dataloader = get_raw_target(tgt_dataset_path, batch_size=args.batch_size)
    source_clinet_name_dict = {
        's0': 'client 0',
        's1': 'client 1',
        's2': 'client 2'
    }
    dataloader_dict = {
        's0': source0_dataloader,
        's1': source1_dataloader,
        's2': source2_dataloader
    }
    client_list = list(source_clinet_name_dict.keys())
    '''model'''
    metric = Classification()
    # 与 FedDiRF 相同的多头 + 域分类器架构
    global_model, model_dict, optimizer_dict, scheduler_dict = GetFedModelFADMixPACS(
        args, client_list)
    weight_dict, weight_dict_cls_domain = Cal_Weight_Dict(dataloader_dict, client_list)
    # 同架构 baseline：不使用 GA 权重调整、不按域分别加权分类头；聚合统一按客户端样本量。
    FedUpdateFADMix(model_dict, global_model)
    best_val = 0.
    best_acc = 0
    best_acc_comms = 0
    step_size_decay = args.step_size / args.comm
    comms = 1
    for i in range(args.comm + 1):
        for domain_name in client_list:
            site_trainFADMix2A(i, domain_name, args, model_dict[domain_name],
                       optimizer_dict[domain_name],
                       scheduler_dict[domain_name],
                       dataloader_dict[domain_name], log_ten, metric,
                       args.num_classes, args.gen_input_size, args.alpha)
        # === 唯一区别：标准 FedAvg 聚合（替代 FedAvgFADMix2A）===
        FedAvgFADMix2A_StdAvg(model_dict, weight_dict, global_model)
        FedUpdateFADMix(model_dict, global_model)
        torch.cuda.empty_cache()
        #---test domain---------（与 FedDiRF 完全相同的测试协议）
        global_model_fe = global_model[0]
        global_model_cls_domain0 = global_model[1][0]
        global_model_cls_domain1 = global_model[1][1]
        global_model_cls_domain2 = global_model[1][2]
        global_model_domain_fe = global_model[4]
        global_model_domain_cls = global_model[5]
        eval_loss = 0
        total_count = 0
        predictions = []
        y_true = []
        with torch.no_grad():
            for i, (im, label, domain) in enumerate(
                    tqdm(target_dataloader, desc='testing ')):
                im = im.cuda()
                label = label.cuda()
                label = torch.tensor(label, dtype=torch.long)
                feature_test = global_model_fe.forward(im)
                feature_domain_test = global_model_domain_fe.forward(im)
                predict_prob_test_domain0 = global_model_cls_domain0.forward(feature_test)
                predict_prob_test_domain1 = global_model_cls_domain1.forward(feature_test)
                predict_prob_test_domain2 = global_model_cls_domain2.forward(feature_test)
                weight = F.softmax(global_model_domain_cls(feature_domain_test), dim=1)
                prediction = weight[:, 0].unsqueeze(1).expand(
                        args.batch_size, args.num_classes) * predict_prob_test_domain0
                prediction += weight[:, 1].unsqueeze(1).expand(
                        args.batch_size, args.num_classes) * predict_prob_test_domain1
                prediction += weight[:, 2].unsqueeze(1).expand(
                        args.batch_size, args.num_classes) * predict_prob_test_domain2
                eval_loss += nn.CrossEntropyLoss()(prediction, label)
                total_count += im.shape[0]
                predictions.append(
                    prediction.argmax(dim=1).cpu().detach().numpy())
                y_true.append(label.cpu().numpy())
        avg_loss, acc, f1 = print_metric(predictions, y_true, eval_loss,
                                             total_count)
        if acc > best_acc:
            best_acc = acc
            best_acc_comms = comms
        acc_text.write(f"acc_test:{comms} {acc}\n")
        acc_text.flush()
        clear_output()
        comms += 1
    with open(f'{args.root_dir}/allacc.txt', "a") as acc_all:
        acc_all.write(f"{args.task} {best_acc} {best_acc_comms} {acc}\n")

if __name__ == '__main__':
    main()
