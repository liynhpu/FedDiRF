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
from network.ResNet import ResNet, BasicBlock

if is_in_notebook():
    from tqdm import tqdm_notebook as tqdm
from torch import optim
from network.ResNet import ResNet, Bottleneck
from tensorboardX import SummaryWriter
import torch.backends.cudnn as cudnn
import os
from data.cwru_dataset import *
from matplotlib import pyplot as plt
from PIL import Image
from torchvision import transforms
import seaborn as sns
import torch.nn as nn
import torch.nn.functional as F

# 设置PIL自动加载截断图像
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

cudnn.benchmark = True
cudnn.deterministic = True
import copy
from torchstat import stat


# 自定义非线性分类器
class NonLinearClassifier(nn.Module):
    def __init__(self, in_features, num_classes):
        super(NonLinearClassifier, self).__init__()
        self.fc1 = nn.Linear(in_features, 1024)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# 自定义GetNetworkOfficehome函数
def GetNetworkOfficehome(args, num_classes, pretrained=True, **kwargs):
    # 使用ResNet-50而非ResNet-18
    feature_extractor = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs).cuda()

    # 加载ImageNet预训练权重
    if pretrained:
        from torch.utils.model_zoo import load_url

        model_urls = {
            "resnet50": "https://download.pytorch.org/models/resnet50-19c8e357.pth"
        }
        feature_extractor.load_state_dict(
            load_url(model_urls["resnet50"]), strict=False
        )

    # 冻结BN层参数
    for module in feature_extractor.modules():
        if isinstance(module, nn.BatchNorm2d):
            for param in module.parameters():
                param.requires_grad = False

    # 使用非线性分类器
    classifier = NonLinearClassifier(2048, num_classes).cuda()

    return feature_extractor, classifier


# 自定义GetFedModelOfficehome函数
def GetFedModelOfficehome(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetworkOfficehome(args, num_classes, True)
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}

    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkOfficehome(
            args, num_classes, is_train
        )

        # 使用SGD优化器，权重衰减为0.0
        optimizer_dict_fe[domain_name] = optim.SGD(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=0.0,  # 权重衰减为0.0
        )
        optimizer_dict_cls[domain_name] = optim.SGD(
            model_dict_cls[domain_name].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=0.0,  # 权重衰减为0.0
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
    # dataset configs
    parser.add_argument("--task", required=False, default="T41_new", help="dataroot")
    parser.add_argument(
        "--dataroot",
        required=False,
        default="/path/to/FedDiRF/dataset/VLCS",
        help="dataroot",
    )
    parser.add_argument(
        "--num_classes", help="number of classes default 5", type=int, default=5
    )
    parser.add_argument("--batch_size", help="batch_size", type=int, default=32)
    parser.add_argument("--local_epochs", help="epochs number", type=int, default=5)
    parser.add_argument("--comm", help="epochs number", type=int, default=20)
    parser.add_argument(
        "--lr", help="learning rate", type=float, default=1e-3
    )  # 学习率1e-3
    parser.add_argument("--step_size", help="rate weight step", type=float, default=0.2)
    parser.add_argument(
        "--lr_policy",
        type=str,
        default="step",
        choices=["step"],
        help="learning rate scheduler policy",
    )
    parser.add_argument(
        "--fair",
        type=str,
        default="acc",
        choices=["acc", "loss"],
        help="the fairness metric for FedAvg",
    )
    parser.add_argument(
        "--note",
        help="note of experimental settings",
        type=str,
        default="generalization_adjustment",
    )
    parser.add_argument("--display", help="display in controller", action="store_true")
    parser.add_argument("--w0", type=float, default=0.5, help="threshold value")
    parser.add_argument(
        "--root_dir",
        type=str,
        default="/path/to/FedDiRF/log/logFedDGGA-VLCS",
        help="number of epochs",
    )
    parser.add_argument("--gpu", type=str, default="0", help="gpu")
    parser.add_argument(
        "--weight_decay", type=float, default=0.0, help="weight_decay"  # 权重衰减为0.0
    )
    parser = argparse.ArgumentParser()
    # dataset configs
    parser.add_argument("--task", required=False, default="T1-S1-0", help="dataroot")
    parser.add_argument(
        "--dataroot",
        required=False,
        default="/path/to/FedDiRF/dataset/Officehome",
        help="dataroot",
    )
    parser.add_argument(
        "--num_classes", help="number of classes default 65", type=int, default=65
    )
    parser.add_argument("--batch_size", help="batch_size", type=int, default=32)
    parser.add_argument("--local_epochs", help="epochs number", type=int, default=5)
    parser.add_argument("--comm", help="epochs number", type=int, default=20)
    parser.add_argument(
        "--lr", help="learning rate", type=float, default=1e-3
    )  # 学习率1e-3
    parser.add_argument("--step_size", help="rate weight step", type=float, default=0.2)
    parser.add_argument(
        "--lr_policy",
        type=str,
        default="step",
        choices=["step"],
        help="learning rate scheduler policy",
    )
    parser.add_argument(
        "--fair",
        type=str,
        default="acc",
        choices=["acc", "loss"],
        help="the fairness metric for FedAvg",
    )
    parser.add_argument(
        "--note",
        help="note of experimental settings",
        type=str,
        default="generalization_adjustment",
    )
    parser.add_argument("--display", help="display in controller", action="store_true")
    parser.add_argument("--w0", type=float, default=0.5, help="threshold value")
    parser.add_argument(
        "--root_dir",
        type=str,
        default="/path/to/FedDiRF/log/logFedAVG-Officehome",
        help="number of epochs",
    )
    parser.add_argument("--gpu", type=str, default="0", help="gpu")
    parser.add_argument(
        "--weight_decay", type=float, default=0.0, help="weight_decay"  # 权重衰减为0.0
    )
    # 添加新的参数
    parser.add_argument(
        "--resnet18",
        type=bool,
        default=False,  # 使用ResNet-50而非ResNet-18
        help="use ResNet-18 or ResNet-50",
    )
    parser.add_argument(
        "--data_augmentation",
        type=bool,
        default=True,  # 启用数据增强
        help="use data augmentation",
    )
    parser.add_argument(
        "--nonlinear_classifier",
        type=bool,
        default=True,  # 使用非线性分类器
        help="use nonlinear classifier",
    )
    parser.add_argument(
        "--resnet_dropout",
        type=float,
        default=0.0,  # ResNet的dropout率
        help="dropout rate for ResNet",
    )
    parser.add_argument(
        "--class_balanced",
        type=bool,
        default=False,  # 不使用类别平衡
        help="use class balanced sampling",
    )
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
    """dataset and dataloader"""
    src0_dataset_path = os.path.join(args.dataroot, args.task, "0")
    src1_dataset_path = os.path.join(args.dataroot, args.task, "1")
    src2_dataset_path = os.path.join(args.dataroot, args.task, "2")
    tgt_dataset_path = os.path.join(args.dataroot, args.task, "3")
    source0_dataloader = get_raw_target(src0_dataset_path, batch_size=args.batch_size)
    source1_dataloader = get_raw_target(src1_dataset_path, batch_size=args.batch_size)
    source2_dataloader = get_raw_target(src2_dataset_path, batch_size=args.batch_size)
    target_dataloader = get_raw_target(tgt_dataset_path, batch_size=args.batch_size)
    source_domain_name_dict = {
        "s0": "Working condition1",
        "s1": "Working condition2",
        "s2": "Working condition3",
    }
    dataloader_dict = {
        "s0": source0_dataloader,
        "s1": source1_dataloader,
        "s2": source2_dataloader,
    }
    domain_list = list(source_domain_name_dict.keys())
    """model"""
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
    ) = GetFedModelOfficehome(args, args.num_classes, domain_list)
    weight_dict = {}
    site_results_before_avg = {}
    site_results_after_avg = {}

    for site_name in domain_list:
        weight_dict[site_name] = 1.0 / 3.0
        site_results_before_avg[site_name] = None
        site_results_after_avg[site_name] = None

    FedUpdate(model_dict_fe, model_dict_cls, global_model_fe, global_model_cls)
    best_val = 0.0
    best_acc = 0
    step_size_decay = args.step_size / args.comm
    comms = 1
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
                note="before_fed",
            )

        FedAvg(
            model_dict_fe,
            model_dict_cls,
            weight_dict,
            global_model_fe,
            global_model_cls,
        )
        FedUpdate(model_dict_fe, model_dict_cls, global_model_fe, global_model_cls)

        fed_val = 0.0
        for domain_name in domain_list:
            site_results_after_avg[domain_name] = site_evaluation(
                i,
                domain_name,
                args,
                model_dict_fe[domain_name],
                model_dict_cls[domain_name],
                dataloader_dict[domain_name],
                log_file,
                log_ten,
                metric,
            )
            fed_val += (
                site_results_after_avg[domain_name]["acc"] * weight_dict[domain_name]
            )
        if fed_val >= best_val:
            best_val = fed_val
            log_file.info(f"Model saved! Best Val Acc: {best_val*100:.2f}%")

        weight_dict = refine_weight_dict_by_GA(
            weight_dict,
            site_results_before_avg,
            site_results_after_avg,
            args.step_size - (i - 1) * step_size_decay,
            fair_metric=args.fair,
        )
        log_str = f"Round {i} FedAvg weight: {weight_dict}"
        log_file.info(log_str)

        # ---test domain---------
        source_classes = list(range(65))
        counters = [AccuracyCounter() for x in range(args.num_classes + 1)]
        with TrainingModeManager(
            [global_model_fe, global_model_cls], train=False
        ) as mgr, Accumulator(
            ["predict_prob_test", "label", "test_shared_weight"]
        ) as target_accumulator, torch.no_grad():
            global predict_prob_test
            global label
            global test_shared_weight
            for i, (im, label, domain_label) in enumerate(
                tqdm(target_dataloader, desc="testing ")
            ):
                im = im.cuda()
                label = label.cuda()

                feature_test = global_model_fe.forward(im)

                predict_prob_test = global_model_cls.forward(feature_test)
                test_shared_weight = (
                    predict_prob_test.max(1)[0]
                    - torch.sort(predict_prob_test, dim=1, descending=True)[0][:, 1]
                )

                for name in target_accumulator.names:
                    globals()[name] = variable_to_numpy(globals()[name])

                target_accumulator.updateData(globals())

        for x in target_accumulator:
            globals()[x] = target_accumulator[x]

        counters = [AccuracyCounter() for x in range(args.num_classes + 1)]
        for each_predict_prob, each_test_shared_weight, each_label in zip(
            predict_prob_test, test_shared_weight, label
        ):
            each_pred_id = np.argmax(each_predict_prob)
            if each_label in source_classes:
                counters[each_label].Ntotal += 1.0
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
        # 移除过于严格的early stopping条件，让训练完整运行
        # if fed_val>=0.9990:
        #     log_file.info(f'Best Val Acc=1,Stop Training')
        #     break
    with open(f"{args.root_dir}/allacc.txt", "a") as acc_all:
        acc_all.write(f"{args.task} {best_acc} {best_acc_comms} {acc_test.item()}\n")


if __name__ == "__main__":
    main()
