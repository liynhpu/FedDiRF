#FedDGGA源域的数据集没有进行训练和测试划分，全部进行训练，全部进行测试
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
from utils.fed_merge import FedAvg, FedUpdate
from utils.trainval_func import site_train, site_evaluation, GetFedModelKAT, SaveCheckPoint
from utils.weight_adjust import refine_weight_dict_by_GA
import argparse
from ntpath import join
import time
from easydl import *
import datetime
from tqdm import tqdm

# sys.path.append("/path/to/FedDiRF")
from network.asme_model import Encoder, CLS, AdversarialNetwork
if is_in_notebook():
    from tqdm import tqdm_notebook as tqdm
from torch import optim
from tensorboardX import SummaryWriter
import torch.backends.cudnn as cudnn
import os
from data.cwru_dataset import *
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
    parser.add_argument('--dataroot',
                        required=False,
                        default='/path/to/FedDiRF/KAT',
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
    parser.add_argument('--batch_size',
                        help='batch_size',
                        type=int,
                        default=128)
    parser.add_argument('--local_epochs',
                        help='epochs number',
                        type=int,
                        default=5)
    parser.add_argument('--comm', help='epochs number', type=int, default=400)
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
                        default="/path/to/FedDiRF/logFedDGGA-KAT",
                        help="number of epochs")
    parser.add_argument('--gpu', type=str, default="5", help="gpu")
    parser.add_argument('--weight_decay',
                        type=float,
                        default=0.001,
                        help="weight_decay")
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

    global_model_fe, global_model_cls, model_dict_fe, model_dict_cls, optimizer_dict_fe, optimizer_dict_cls, scheduler_dict_fe, scheduler_dict_cls = GetFedModelKAT(
        args, args.num_classes, domain_list)
    weight_dict = {}
    site_results_before_avg = {}
    site_results_after_avg = {}

    for site_name in domain_list:
        weight_dict[site_name] = 1. / 3.
        site_results_before_avg[site_name] = None
        site_results_after_avg[site_name] = None

    FedUpdate(model_dict_fe, model_dict_cls, global_model_fe, global_model_cls)
    best_val = 0.
    best_acc = 0
    step_size_decay = args.step_size / args.comm
    comms=1
    for i in range(args.comm + 1):
        for domain_name in domain_list:
            # print("domain_name")
            # print(model_dict_fe[domain_name], model_dict_cls[domain_name])
            #print(dataloader_dict)
            site_train(i, domain_name, args, model_dict_fe[domain_name],
                       model_dict_cls[domain_name],
                       optimizer_dict_fe[domain_name],
                       optimizer_dict_cls[domain_name],
                       scheduler_dict_fe[domain_name],
                       scheduler_dict_cls[domain_name],
                       dataloader_dict[domain_name], log_ten, metric)

            site_results_before_avg[domain_name] = site_evaluation(
                i,
                domain_name,
                args,
                model_dict_fe[domain_name],
                model_dict_cls[domain_name],
                dataloader_dict[domain_name],
                log_file,
                log_ten,
                metric,
                note='before_fed')

        FedAvg(model_dict_fe, model_dict_cls, weight_dict, global_model_fe,
               global_model_cls)
        FedUpdate(model_dict_fe, model_dict_cls, global_model_fe,
                  global_model_cls)

        fed_val = 0.
        for domain_name in domain_list:
            site_results_after_avg[domain_name] = site_evaluation(
                i, domain_name, args, model_dict_fe[domain_name],
                model_dict_cls[domain_name], dataloader_dict[domain_name],
                log_file, log_ten, metric)
            fed_val += site_results_after_avg[domain_name][
                'acc'] * weight_dict[domain_name]
        if fed_val >= best_val:
            best_val = fed_val
            # SaveCheckPoint(args,
            #                global_model_fe,
            #                args.comm,
            #                os.path.join(log_dir, 'fe-checkpoints'),
            #                note='best_val_model')
            # SaveCheckPoint(args,
            #                global_model_cls,
            #                args.comm,
            #                os.path.join(log_dir, 'cls-checkpoints'),
            #                note='best_val_model')
            log_file.info(f'Model saved! Best Val Acc: {best_val*100:.2f}%')
        #site_evaluation(i, "target", args, model_dict_fe['s0'],model_dict_cls['s0'], target_dataloader, log_file, log_ten, metric, note='test_domain')
        weight_dict = refine_weight_dict_by_GA(weight_dict,
                                               site_results_before_avg,
                                               site_results_after_avg,
                                               args.step_size -
                                               (i - 1) * step_size_decay,
                                               fair_metric=args.fair)
        log_str = f'Round {i} FedAvg weight: {weight_dict}'
        log_file.info(log_str)
        #---test domain---------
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
                #print(feature_test,test_shared_weight,predict_prob_test)

                for name in target_accumulator.names:
                    #print(globals())
                    globals()[name] = variable_to_numpy(globals()[name])

                target_accumulator.updateData(globals())

        for x in target_accumulator:
            globals()[x] = target_accumulator[x]

        counters = [AccuracyCounter() for x in range(11)]
        for (each_predict_prob, each_test_shared_weight,
             each_label) in zip(predict_prob_test, test_shared_weight, label):
            print(each_predict_prob, each_test_shared_weight,each_label)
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
        if fed_val>=0.9990:
            log_file.info(f'Best Val Acc=1,Stop Training')
            break
        comms+=1
    with open(f'{args.root_dir}/allacc.txt',"a") as acc_all:
        acc_all.write(f"{args.task} {best_acc} {best_acc_comms} {acc_test.item()}\n")

    # SaveCheckPoint(args,
    #                global_model_fe,
    #                args.comm,
    #                os.path.join(log_dir, 'fe-checkpoints'),
    #                note='last_model')
    # SaveCheckPoint(args,
    #                global_model_cls,
    #                args.comm,
    #                os.path.join(log_dir, 'cls-checkpoints'),
    #                note='last_model')


if __name__ == '__main__':
    main()
