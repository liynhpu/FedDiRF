#在FADG-Mix的基础上
#添加域分类任务的特征提取模型
#联邦聚合阶段-根据样本量加权
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import argparse
from utils.log_utils import *
from torch.utils.tensorboard.writer import SummaryWriter
#from data.pacs_dataset import PACS_FedDG
from data.pacs_dataset import *
from utils.classification_metric import Classification
from utils.fed_merge_FADMix import Cal_Weight_Dict,FedUpdateFADMix,FedAvgFADMix2A,UpdateWeightGa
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
#from MulticoreTSNE import MulticoreTSNE as TSNE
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
    parser.add_argument('--task',
                        required=False,
                        default='T41_new',
                        help='dataroot')
    parser.add_argument('--dataroot',
                        required=False,
                        default='/path/to/FedDiRF/CWRU',
                        help='dataroot')
    #parser.add_argument("--dataset", type=str, default='pacs', choices=['pacs'], help='Name of dataset')
    # parser.add_argument("--model", type=str, default='resnet18',
    #                     choices=['resnet18', 'resnet50'], help='model name')
    # parser.add_argument("--test_domain", type=str, default='p',
    #                     choices=['p', 'a', 'c', 's'], help='the domain name for testing')
    parser.add_argument('--num_classes',
                        help='number of classes default 10',
                        type=int,
                        default=7)
    parser.add_argument('--num_domains',
                        help='number of classes default 10',
                        type=int,
                        default=3)
    # parser.add_argument('--batch_size',
    #                     help='batch_size',
    #                     type=int,
    #                     default=128)
    parser.add_argument('--batch_size',
                        help='batch_size',
                        type=int,
                        default=16)
    parser.add_argument('--local_epochs1',
                        help='epochs number',
                        type=int,
                        default=5)
    parser.add_argument('--local_epochs2',
                        help='epochs number',
                        type=int,
                        default=10)
    parser.add_argument('--comm', help='epochs number', type=int, default=40)
    parser.add_argument('--lr', help='learning rate', type=float, default=0.001)
    parser.add_argument('--step_size',
                        help='rate weight step',
                        type=float,
                        default=0.2)
    parser.add_argument("--lr_policy",
                        type=str,
                        default='step',
                        choices=['step'],
                        help="learning rate scheduler policy")
    parser.add_argument("--fair",
                        type=str,
                        default='acc',
                        choices=['acc', 'loss'],
                        help="the fairness metric for FedAvg")
    parser.add_argument('--note',
                        help='note of experimental settings',
                        type=str,
                        default='generalization_adjustment')
    parser.add_argument('--display',
                        help='display in controller',
                        action='store_true')
    parser.add_argument('--w0',
                        type=float,
                        default=0.5,
                        help="threshold value")
    parser.add_argument('--root_dir',
                        type=str,
                        default="/path/to/FedDiRF/logFADMix2A-CWRU",
                        help="root dir")
    parser.add_argument('--gpu', type=str, default="5", help="gpu")
    parser.add_argument('--weight_decay',
                        type=float,
                        default=1e-5,
                        help="weight_decay")
    parser.add_argument('--gen_input_size',
                        type=float,
                        default=512,
                        help="gen_input_size")
    # parser.add_argument('--gen_input_size',
    #                     type=float,
    #                     default=1024,
    #                     help="gen_input_size")
    #0.85或0.15
    parser.add_argument('--alpha',
                        type=float,
                        default=0.85,
                        help="alpha")
    return parser.parse_args()


def main():
    args = get_argparse()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    now = datetime.datetime.now().strftime('%b%d_%H-%M-%S')
    log_dir = f'{args.root_dir}/{args.task}_w0={args.w0}/{now}'
    log_ten = SummaryWriter(log_dir)
    log_file = Get_Logger(file_name=log_dir + 'train.log',
                          display=args.display)
    acc_text = open(log_dir + '/acc.txt', 'w')
    Save_Hyperparameter(log_dir, args)
    '''dataset and dataloader'''
    # dataobj = PACS_FedDG(test_domain=args.test_domain, batch_size=args.batch_size)
    # dataloader_dict, dataset_dict = dataobj.GetData()
    src0_dataset_path = os.path.join(args.dataroot, args.task, "0")
    src1_dataset_path = os.path.join(args.dataroot, args.task, "1")
    src2_dataset_path = os.path.join(args.dataroot, args.task, "2")
    tgt_dataset_path = os.path.join(args.dataroot, args.task, "3")
    #source返回的是一个数组，数组的每个元素是每个域的样本
    source0_dataloader = get_raw_mix_source(src0_dataset_path,
                                           batch_size=args.batch_size)
    source1_dataloader = get_raw_mix_source(src1_dataset_path,
                                           batch_size=args.batch_size)
    source2_dataloader = get_raw_mix_source(src2_dataset_path,
                                           batch_size=args.batch_size)
    target_dataloader = get_raw_target(tgt_dataset_path,
                                          batch_size=args.batch_size)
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

    # global_model_fe, global_model_cls, model_dict_fe, model_dict_cls, optimizer_dict_fe, optimizer_dict_cls, scheduler_dict_fe, scheduler_dict_cls = GetFedModel(
    #     args, args.num_classes, client_list)
    global_model, model_dict, optimizer_dict, scheduler_dict = GetFedModelFADMixPACS(
        args, client_list)
    weight_dict, weight_dict_cls_domain=Cal_Weight_Dict(dataloader_dict, client_list)
    weight_dict_ga = {}
    for site_name in client_list:
        weight_dict_ga[site_name] = 1. / 3.
    #print(weight_dict, weight_dict_cls_domain)
    FedUpdateFADMix(model_dict, global_model)
    best_val = 0.
    best_acc = 0
    best_acc_comms=0
    step_size_decay = args.step_size / args.comm
    comms=1
    for i in range(args.comm + 1):
        mmdLoss=[]
        for domain_name in client_list:
            site_trainFADMix2A(i, domain_name, args, model_dict[domain_name],
                       optimizer_dict[domain_name],
                       scheduler_dict[domain_name],
                       dataloader_dict[domain_name], log_ten,metric,args.num_classes, args.gen_input_size,args.alpha)
        FedAvgFADMix2A(model_dict, weight_dict,weight_dict_cls_domain,weight_dict_ga,global_model)
        #     mmdLoss.append(site_trainFADMix2A(i, domain_name, args, model_dict[domain_name],
        #                optimizer_dict[domain_name],
        #                scheduler_dict[domain_name],
        #                dataloader_dict[domain_name], log_ten,metric,args.num_classes, args.gen_input_size,args.alpha))
        # weight_dict_ga=UpdateWeightGa(weight_dict_ga,mmdLoss)
        # FedAvgFADMix2A(model_dict, weight_dict,weight_dict_cls_domain,weight_dict_ga,global_model)
        FedUpdateFADMix(model_dict, global_model)
        torch.cuda.empty_cache()
        #---test domain---------
        global_model_fe=global_model[0]
        global_model_cls_domain0=global_model[1][0]
        global_model_cls_domain1=global_model[1][1]
        global_model_cls_domain2=global_model[1][2]
        global_model_domain_fe=global_model[4]
        global_model_domain_cls=global_model[5]
        eval_loss = 0
        total_count = 0
        predictions = []
        y_true = []
        with torch.no_grad():
            for i, (im, label,domain) in enumerate(
                    tqdm(target_dataloader, desc='testing ')):
                im = im.cuda()
                label = label.cuda()
                label = torch.tensor(label, dtype=torch.long)
                feature_test = global_model_fe.forward(im) 
                feature_domain_test=global_model_domain_fe.forward(im) 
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
            best_acc_comms=comms
        acc_text.write(f"acc_test:{comms} {acc}\n")
        acc_text.flush()
        clear_output()
        comms+=1
    with open(f'{args.root_dir}/allacc.txt',"a") as acc_all:
        acc_all.write(f"{args.task} {best_acc} {best_acc_comms} {acc}\n")

if __name__ == '__main__':
    main()
