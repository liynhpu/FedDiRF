import sys

import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import argparse
from utils.log_utils import *
from torch.utils.tensorboard.writer import SummaryWriter
from data.pacs_dataset import *
from data.cwru_dataset import *
from utils.classification_metric import Classification
from utils.fed_merge import Cal_Weight_Dict, FedAvg, FedUpdate
from utils.trainval_func_pacs import site_train, site_evaluation, SaveCheckPoint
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
from data.cwru_dataset import *
from matplotlib import pyplot as plt
from PIL import Image
from torchvision import transforms
import seaborn as sns

from network.ResNet import ResNet, BasicBlock
import torch.nn as nn
import torch.nn.functional as F


# 继承FedAvg-SA-VLCS中的网络定义
class NonLinearClassifierVLCS(nn.Module):
    def __init__(self, in_features, num_classes):
        super(NonLinearClassifierVLCS, self).__init__()
        self.fc1 = nn.Linear(in_features, 256)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


def GetNetworkVLCS(args, num_classes, pretrained=True, **kwargs):
    import torchvision.models as models

    feature_extractor = models.resnet18(pretrained=True).cuda()
    feature_extractor = nn.Sequential(*list(feature_extractor.children())[:-1])

    def freeze_bn(model):
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    freeze_bn(feature_extractor)

    classifier = NonLinearClassifierVLCS(512, num_classes).cuda()
    return feature_extractor, classifier


def GetFedModelVLCS(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetworkVLCS(args, num_classes, True)
    model_dict_fe, model_dict_cls = {}, {}
    optimizer_dict_fe, optimizer_dict_cls = {}, {}
    scheduler_dict_fe, scheduler_dict_cls = {}, {}

    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkVLCS(
            args, num_classes, is_train
        )
        optimizer_dict_fe[domain_name] = optim.SGD(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls[domain_name] = optim.SGD(
            model_dict_cls[domain_name].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

        total_epochs = args.local_epochs * args.comm
        if args.lr_policy == "step":
            scheduler_dict_fe[domain_name] = torch.optim.lr_scheduler.StepLR(
                optimizer_dict_fe[domain_name],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_cls[domain_name] = torch.optim.lr_scheduler.StepLR(
                optimizer_dict_cls[domain_name],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )

    return (
        global_model_fe,
        global_model_cls,
        model_dict_fe,
        model_dict_cls,
        optimizer_dict_fe,
        optimizer_dict_cls,
        scheduler_dict_fe,
        scheduler_dict_cls,
    )


def get_argparse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=False, default="T41_new", help="dataroot")
    parser.add_argument(
        "--dataroot",
        required=False,
        default="/path/to/FedDiRF/dataset/VLCS",
        help="dataroot",
    )
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--local_epochs", type=int, default=5)
    parser.add_argument("--comm", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--step_size", type=float, default=0.2)
    parser.add_argument("--lr_policy", type=str, default="step", choices=["step"])
    parser.add_argument("--fair", type=str, default="acc", choices=["acc", "loss"])
    parser.add_argument("--note", type=str, default="generalization_adjustment")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--w0", type=float, default=0.5)
    parser.add_argument(
        "--root_dir", type=str, default="/path/to/FedDiRF/log/logFedAM-VLCS"
    )
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--resnet18", type=bool, default=True)
    parser.add_argument("--data_augmentation", type=bool, default=True)
    parser.add_argument("--nonlinear_classifier", type=bool, default=True)
    parser.add_argument("--resnet_dropout", type=float, default=0.0)
    parser.add_argument("--class_balanced", type=bool, default=False)
    return parser.parse_args()


def main():
    args = get_argparse()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    now = datetime.datetime.now().strftime("%b%d_%H-%M-%S")
    log_dir = f"{args.root_dir}/{args.task}_w0={args.w0}/{now}"
    log_ten = SummaryWriter(log_dir)
    log_file = Get_Logger(file_name=log_dir + "train.log", display=args.display)
    acc_text = open(log_dir + "/acc.txt", "w")
    Save_Hyperparameter(log_dir, args)

    src0_dataset_path = os.path.join(args.dataroot, args.task, "0")
    src1_dataset_path = os.path.join(args.dataroot, args.task, "1")
    src2_dataset_path = os.path.join(args.dataroot, args.task, "2")
    tgt_dataset_path = os.path.join(args.dataroot, args.task, "3")
    source0_dataloader = get_raw_target(src0_dataset_path, batch_size=args.batch_size)
    source1_dataloader = get_raw_target(src1_dataset_path, batch_size=args.batch_size)
    source2_dataloader = get_raw_target(src2_dataset_path, batch_size=args.batch_size)
    target_dataloader = get_raw_target(tgt_dataset_path, batch_size=args.batch_size)

    source_domain_name_dict = {"s0": "Caltech101", "s1": "LabelMe", "s2": "SUN09"}
    dataloader_dict = {
        "s0": source0_dataloader,
        "s1": source1_dataloader,
        "s2": source2_dataloader,
    }

    domain_list = list(source_domain_name_dict.keys())
    metric = Classification()

    (
        global_model_fe,
        global_model_cls,
        model_dict_fe,
        model_dict_cls,
        optimizer_dict_fe,
        optimizer_dict_cls,
        scheduler_dict_fe,
        scheduler_dict_cls,
    ) = GetFedModelVLCS(args, args.num_classes, domain_list)
    weight_dict = Cal_Weight_Dict(dataloader_dict, domain_list)

    FedUpdate(model_dict_fe, model_dict_cls, global_model_fe, global_model_cls)
    best_val = 0.0
    best_acc = 0
    comms = 1  # 或1，根据你表示的轮次
    best_acc_comms = 0
    step_size_decay = args.step_size / args.comm

    for i in range(args.comm + 1):
        for domain_name in domain_list:
            site_train(
                i,
                domain_name,
                args,
                model_dict_fe[domain_name],
                model_dict_cls[domain_name],
                optimizer_dict_fe[domain_name],
                optimizer_dict_cls[domain_name],
                scheduler_dict_fe[domain_name],
                scheduler_dict_cls[domain_name],
                dataloader_dict[domain_name],
                log_ten,
                metric,
            )

        FedAvg(
            model_dict_fe,
            model_dict_cls,
            weight_dict,
            global_model_fe,
            global_model_cls,
        )
        FedUpdate(model_dict_fe, model_dict_cls, global_model_fe, global_model_cls)

        # 测试目标域
        source_classes = [0, 1, 2, 3, 4]
        counters = [AccuracyCounter() for x in range(args.num_classes + 1)]
        with TrainingModeManager(
            [global_model_fe, global_model_cls], train=False
        ) as mgr, Accumulator(
            ["predict_prob_test", "label", "test_shared_weight"]
        ) as target_accumulator, torch.no_grad():
            global predict_prob_test
            global label
            global test_shared_weight
            # print(len(target_dataloader))
            # print(kkk)
            for i, (im, label, domain_label) in enumerate(
                tqdm(target_dataloader, desc="testing ")
            ):
                im = im.cuda()
                label = label.cuda()
                # print(label)
                # print(kkk)

                feature_test = global_model_fe.forward(im)

                predict_prob_test = global_model_cls.forward(feature_test)
                test_shared_weight = (
                    predict_prob_test.max(1)[0]
                    - torch.sort(predict_prob_test, dim=1, descending=True)[0][:, 1]
                )
                # print(feature_test,test_shared_weight,predict_prob_test)

                for name in target_accumulator.names:
                    # print(globals())
                    globals()[name] = variable_to_numpy(globals()[name])

                target_accumulator.updateData(globals())

        for x in target_accumulator:
            globals()[x] = target_accumulator[x]

        counters = [AccuracyCounter() for x in range(args.num_classes + 1)]
        for each_predict_prob, each_test_shared_weight, each_label in zip(
            predict_prob_test, test_shared_weight, label
        ):
            # print(each_predict_prob, each_test_shared_weight,each_label)
            each_pred_id = np.argmax(each_predict_prob)
            if each_label in source_classes:
                counters[each_label].Ntotal += 1.0
                # if each_pred_id == each_label and each_test_shared_weight >= args.w0:
                if each_pred_id == each_label:
                    counters[each_label].Ncorrect += 1.0
            else:
                counters[-1].Ntotal += 1.0
                if each_test_shared_weight < args.w0:
                    counters[-1].Ncorrect += 1.0

        acc_tests = [
            x.reportAccuracy() for x in counters if not np.isnan(x.reportAccuracy())
        ]
        acc_test = torch.ones(1, 1) * np.mean(acc_tests)
        acc_known = [
            x.reportAccuracy()
            for x in counters[:-1]
            if not np.isnan(x.reportAccuracy())
        ]
        acc_known = torch.ones(1, 1) * np.mean(acc_known)
        acc_unknown = counters[-1].Ncorrect / (counters[-1].Ntotal + 1e-10)
        acc_unknown = torch.ones(1, 1) * acc_unknown

        if acc_test.item() > best_acc:
            best_acc = acc_test.item()
            best_acc_comms = comms
        acc_text.write(f"acc_test:{comms} {acc_test.item()} {acc_tests}\n")
        acc_text.flush()
        clear_output()
        comms += 1
    with open(f"{args.root_dir}/allacc.txt", "a") as acc_all:
        acc_all.write(f"{args.task} {best_acc} {best_acc_comms} {acc_test.item()}\n")


if __name__ == "__main__":
    main()
