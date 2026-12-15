#复现FADGN(第一个面向故障诊断的联邦域泛化方法)，
#其中特征提取器和分类器采用的是瑛瑛代码，非FADGN代码
#联邦聚合阶段根据样本量加权
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import argparse
from utils.log_utils import *
from torch.utils.tensorboard.writer import SummaryWriter
from data.pacs_dataset import PACS_FedDG
from data.cwru_dataset import *
from utils.classification_metric import Classification
from utils.fed_merge import Cal_Weight_Dict, FedAvgADG, FedUpdateADG
from utils.trainval_func import site_trainADG, site_evaluation, GetFedModelFADGNKAT, SaveCheckPoint
from utils.weight_adjust import refine_weight_dict_by_GA
import argparse
from ntpath import join
import time
from easydl import *
import datetime
from tqdm import tqdm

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


def get_argparse():
    parser = argparse.ArgumentParser()
    # dataset configs
    parser.add_argument('--task',
                        required=False,
                        default='T41_new',
                        help='dataroot')
    # parser.add_argument('--dataroot',
    #                     required=False,
    #                     default='/path/to/FedDiRF/CWRU',
    #                     help='dataroot')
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
                        default=10)
    # parser.add_argument('--batch_size',
    #                     help='batch_size',
    #                     type=int,
    #                     default=128)
    parser.add_argument('--batch_size',
                        help='batch_size',
                        type=int,
                        default=64)
    parser.add_argument('--local_epochs1',
                        help='epochs number',
                        type=int,
                        default=5)
    parser.add_argument('--local_epochs2',
                        help='epochs number',
                        type=int,
                        default=10)
    parser.add_argument('--comm', help='epochs number', type=int, default=30)
    parser.add_argument('--lr', help='learning rate', type=float, default=1e-4)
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
                        default="/path/to/FedDiRF/logFADGN-CWRU",
                        help="root dir")
    parser.add_argument('--gpu', type=str, default="5", help="gpu")
    parser.add_argument('--weight_decay',
                        type=float,
                        default=1e-5,
                        help="weight_decay")
    parser.add_argument('--gen_input_size',
                        type=float,
                        default=256,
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
    source0_dataloader = get_raw_1d_target(src0_dataset_path,
                                           batch_size=args.batch_size)[0]
    source1_dataloader = get_raw_1d_target(src1_dataset_path,
                                           batch_size=args.batch_size)[0]
    source2_dataloader = get_raw_1d_target(src2_dataset_path,
                                           batch_size=args.batch_size)[0]
    target_dataloader = get_raw_1d_target(tgt_dataset_path,
                                          batch_size=args.batch_size)[0]
    source_domain_name_dict = {
        's0': 'Working condition1',
        's1': 'Working condition2',
        's2': 'Working condition3'
    }
    dataloader_dict = {
        's0': source0_dataloader,
        's1': source1_dataloader,
        's2': source2_dataloader
    }
    domain_list = list(source_domain_name_dict.keys())
    '''model'''
    metric = Classification()

    # global_model_fe, global_model_cls, model_dict_fe, model_dict_cls, optimizer_dict_fe, optimizer_dict_cls, scheduler_dict_fe, scheduler_dict_cls = GetFedModel(
    #     args, args.num_classes, domain_list)
    global_model, model_dict, optimizer_dict, scheduler_dict = GetFedModelFADGNKAT(
        args, args.num_classes, domain_list)
    weight_dict = Cal_Weight_Dict(dataloader_dict, domain_list)
    # weight_dict = {}
    # # site_results_before_avg = {}
    # # site_results_after_avg = {}

    # for site_name in domain_list:
    #     weight_dict[site_name] = 1. / 3.
    #     # site_results_before_avg[site_name] = None
    #     # site_results_after_avg[site_name] = None

    FedUpdateADG(model_dict, global_model)
    best_val = 0.
    best_acc = 0
    best_acc_comms=0
    step_size_decay = args.step_size / args.comm
    comms=1
    for i in range(args.comm + 1):
        for domain_name in domain_list:
            site_trainADG(i, domain_name, args, model_dict[domain_name],
                       optimizer_dict[domain_name],
                       scheduler_dict[domain_name],
                       dataloader_dict[domain_name], log_ten,metric,args.num_classes, args.gen_input_size,args.alpha)

        FedAvgADG(model_dict, weight_dict,global_model)
        FedUpdateADG(model_dict, global_model)
        #---test domain---------
        global_model_fe=global_model[0]
        global_model_cls=global_model[1]
        source_classes = np.unique(
            np.concatenate((source0_dataloader.dataset.classes,
                            source1_dataloader.dataset.classes,
                            source2_dataloader.dataset.classes), 0))
        counters = [AccuracyCounter() for x in range(len(source_classes) + 1)]
        with TrainingModeManager([global_model_fe,global_model_cls], train=False) as mgr, \
                Accumulator(['predict_prob_test', 'label', 'test_shared_weight']) as target_accumulator, \
                torch.no_grad():
            global predict_prob_test
            global label
            global test_shared_weight
            for i, (im, label) in enumerate(
                    tqdm(target_dataloader, desc='testing ')):
                im = im.cuda()
                label = label.cuda()

                feature_test = global_model_fe.forward(im)
                
                predict_prob_test = global_model_cls.forward(feature_test)
                test_shared_weight = (predict_prob_test.max(1)[0] - torch.sort(
                    predict_prob_test, dim=1, descending=True)[0][:, 1])

                for name in target_accumulator.names:
                    ##print(globals())
                    globals()[name] = variable_to_numpy(globals()[name])

                target_accumulator.updateData(globals())

        for x in target_accumulator:
            globals()[x] = target_accumulator[x]

        counters = [AccuracyCounter() for x in range(11)]
        for (each_predict_prob, each_test_shared_weight,
             each_label) in zip(predict_prob_test, test_shared_weight, label):
            ##print(each_predict_prob, each_test_shared_weight,each_label)
            each_pred_id = np.argmax(each_predict_prob)
            if each_label in source_classes:
                counters[each_label].Ntotal += 1.0
                #if each_pred_id == each_label and each_test_shared_weight >= args.w0:
                if each_pred_id == each_label:
                    counters[each_label].Ncorrect += 1.0
            else:
                counters[-1].Ntotal += 1.0
                if each_test_shared_weight < args.w0:
                    counters[-1].Ncorrect += 1.0

        acc_tests = [
            x.reportAccuracy() for x in counters
            if not np.isnan(x.reportAccuracy())
        ]
        acc_test = torch.ones(1, 1) * np.mean(acc_tests)
        acc_known = [
            x.reportAccuracy() for x in counters[:-1]
            if not np.isnan(x.reportAccuracy())
        ]
        acc_known = torch.ones(1, 1) * np.mean(acc_known)
        acc_unknown = counters[-1].Ncorrect / (counters[-1].Ntotal + 1e-10)
        acc_unknown = torch.ones(1, 1) * acc_unknown

        if acc_test.item() > best_acc:
            best_acc = acc_test.item()
            best_acc_comms=comms
        acc_text.write(f"acc_test:{comms} {acc_test.item()} {acc_tests}\n")
        acc_text.flush()
        clear_output()
        comms+=1
    with open(f'{args.root_dir}/allacc.txt',"a") as acc_all:
        acc_all.write(f"{args.task} {best_acc} {best_acc_comms} {acc_test.item()}\n")


if __name__ == '__main__':
    main()
