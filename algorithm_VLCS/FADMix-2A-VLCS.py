# 在FADG-Mix的基础上
# 添加域分类任务的特征提取模型
# 联邦聚合阶段-根据样本量加权
import sys

import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import argparse
from utils.log_utils import *
from torch.utils.tensorboard.writer import SummaryWriter

# from data.pacs_dataset import *
from data.pacs_dataset import *
from utils.classification_metric import Classification
from utils.fed_merge_FADMix import (
    Cal_Weight_Dict,
    FedUpdateFADMix,
    FedAvgFADMix2A,
    UpdateWeightGa,
)
from utils.trainval_func_FADMix_pacs import site_trainFADMix2A
from utils.weight_adjust import refine_weight_dict_by_GA
import argparse
from ntpath import join
import time
from easydl import *
import datetime
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn

from network.asme_model import (
    Encoder,
    CLS,
    AdversarialNetwork,
    GeneDistrNet,
    Discriminator,
)
from network.ResNet import ResNet, BasicBlock

if is_in_notebook():
    from tqdm import tqdm_notebook as tqdm
from torch import optim
from tensorboardX import SummaryWriter
import torch.backends.cudnn as cudnn
import os
from matplotlib import pyplot as plt
from PIL import Image
from torchvision import transforms
import seaborn as sns
import numpy as np
from sklearn.metrics import f1_score
from collections import Counter

# 设置PIL自动加载截断图像
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

cudnn.benchmark = True
cudnn.deterministic = True
import copy
from torchstat import stat


# 自定义非线性分类器
class NonLinearClassifierVLCS(nn.Module):
    def __init__(self, in_features, num_classes):
        super(NonLinearClassifierVLCS, self).__init__()
        self.fc1 = nn.Linear(in_features, 256)  # ResNet-18输出512维，中间层256维
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(256, num_classes)  # 输出VLCS的类别数

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# 自定义GetNetworkVLCS函数，与FedIIR保持一致
def GetNetworkVLCS(args, num_classes, pretrained=True, **kwargs):
    # 使用ResNet-18作为特征提取器，与FedIIR一致
    import torchvision.models as models

    feature_extractor = models.resnet18(pretrained=True).cuda()

    # 移除最后的全连接层，只保留特征提取部分
    feature_extractor = nn.Sequential(*list(feature_extractor.children())[:-1])

    # 冻结BN层参数，与FedIIR一致
    def freeze_bn(model):
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    freeze_bn(feature_extractor)

    # 使用与FedIIR一致的分类器
    classifier = NonLinearClassifierVLCS(512, num_classes).cuda()  # ResNet-18输出512维

    return feature_extractor, classifier


# 自定义GetNetworkFADMixVLCS函数
def GetNetworkFADMixVLCS(args, pretrained=True, **kwargs):
    # 使用与FADMix-2A-PACS.py相同的ResNet实现
    from network.ResNet import resnet18

    feature_extractor = resnet18(
        pretrained=pretrained, num_classes=args.num_classes, **kwargs
    ).cuda()

    # 冻结BN层参数
    def freeze_bn(model):
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    freeze_bn(feature_extractor)

    # 域012的标签分类器 - 使用非线性分类器
    cls_domain0 = NonLinearClassifierVLCS(512, args.num_classes).cuda()
    cls_domain1 = NonLinearClassifierVLCS(512, args.num_classes).cuda()
    cls_domain2 = NonLinearClassifierVLCS(512, args.num_classes).cuda()

    # 生成器和判别器
    generator = GeneDistrNet(
        num_labels=args.num_classes,
        input_size=args.gen_input_size,
        hidden_size=args.gen_input_size,
    ).cuda()
    discriminator = Discriminator(args.gen_input_size, args.num_classes).cuda()

    # 领域特征提取器和领域分类器
    domain_fe = resnet18(
        pretrained=pretrained, num_classes=args.num_classes, **kwargs
    ).cuda()
    freeze_bn(domain_fe)

    domain_cls = nn.Linear(512, args.num_domains).cuda()

    return [
        feature_extractor,
        [cls_domain0, cls_domain1, cls_domain2],
        generator,
        discriminator,
        domain_fe,
        domain_cls,
    ]


# 自定义GetFedModelFADMixVLCS函数
def GetFedModelFADMixVLCS(args, domain_list, is_train=True):
    # 0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
    global_model = GetNetworkFADMixVLCS(args, True)
    model_dict = {}
    optimizer_dict = {}
    scheduler_dict = {}

    for domain_name in domain_list:
        # 0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
        model_dict[domain_name] = GetNetworkFADMixVLCS(args, is_train)

        # 使用SGD优化器，与FedIIR一致
        optimizer_dict_fe = optim.SGD(
            model_dict[domain_name][0].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

        optimizer_dict_cls_domain0 = optim.SGD(
            model_dict[domain_name][1][0].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

        optimizer_dict_cls_domain1 = optim.SGD(
            model_dict[domain_name][1][1].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

        optimizer_dict_cls_domain2 = optim.SGD(
            model_dict[domain_name][1][2].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

        optimizer_dict_domain_fe = optim.SGD(
            model_dict[domain_name][4].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

        optimizer_dict_domain_cls = optim.SGD(
            model_dict[domain_name][5].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

        optimizer_dict_ge = optim.Adam(
            model_dict[domain_name][2].parameters(), lr=0.0007, weight_decay=1e-5
        )
        optimizer_dict_dis = optim.Adam(
            model_dict[domain_name][3].parameters(), lr=0.0007, weight_decay=1e-5
        )

        optimizer_dict[domain_name] = [
            optimizer_dict_fe,
            [
                optimizer_dict_cls_domain0,
                optimizer_dict_cls_domain1,
                optimizer_dict_cls_domain2,
            ],
            optimizer_dict_ge,
            optimizer_dict_dis,
            optimizer_dict_domain_fe,
            optimizer_dict_domain_cls,
        ]

        total_epochs = (args.local_epochs1 + args.local_epochs2) * args.comm
        if args.lr_policy == "step":
            scheduler_dict_fe = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][0],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_cls_domain0 = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][1][0],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_cls_domain1 = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][1][1],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_cls_domain2 = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][1][2],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_domain_fe = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][4],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_domain_cls = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][5],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_ge = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][2],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_dis = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][3],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict[domain_name] = [
                scheduler_dict_fe,
                [
                    scheduler_dict_cls_domain0,
                    scheduler_dict_cls_domain1,
                    scheduler_dict_cls_domain2,
                ],
                scheduler_dict_ge,
                scheduler_dict_dis,
                scheduler_dict_domain_fe,
                scheduler_dict_domain_cls,
            ]

    return global_model, model_dict, optimizer_dict, scheduler_dict


# 类别平衡损失函数
def class_balanced_loss(outputs, labels, num_classes=5):
    """计算类别平衡的交叉熵损失"""
    # 计算每个类别的权重
    class_counts = Counter(labels.cpu().numpy())
    total_samples = sum(class_counts.values())
    class_weights = {
        cls: total_samples / (num_classes * count)
        for cls, count in class_counts.items()
    }

    # 转换为张量
    weights = torch.tensor(
        [class_weights.get(i, 1.0) for i in range(num_classes)], dtype=torch.float
    ).to(outputs.device)

    # 计算加权交叉熵损失
    criterion = nn.CrossEntropyLoss(weight=weights)
    return criterion(outputs, labels)


def print_metric(predictions, y_true, loss, total_count):
    predictions = np.concatenate(predictions, axis=0)
    y_true = np.concatenate(y_true, axis=0)
    acc = np.mean((predictions == y_true))
    f1 = f1_score(y_true, predictions, average="weighted")
    return loss / total_count, acc, f1


def get_argparse():
    parser = argparse.ArgumentParser()
    # dataset configs
    parser.add_argument("--task", required=False, default="T4-S3-1", help="dataroot")
    parser.add_argument(
        "--dataroot",
        required=False,
        default="/path/to/FedDiRF/dataset/VLCS",
        help="dataroot",
    )
    parser.add_argument(
        "--num_classes", help="number of classes default 5", type=int, default=5
    )
    parser.add_argument(
        "--num_domains", help="number of domains default 3", type=int, default=3
    )
    parser.add_argument("--batch_size", help="batch_size", type=int, default=32)
    parser.add_argument("--local_epochs1", help="epochs number", type=int, default=5)
    parser.add_argument("--local_epochs2", help="epochs number", type=int, default=10)
    parser.add_argument("--comm", help="epochs number", type=int, default=20)
    parser.add_argument("--lr", help="learning rate", type=float, default=1e-3)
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
        default="/path/to/FedDiRF/log/logFADMix2A-VLCS",
        help="root dir",
    )
    parser.add_argument("--gpu", type=str, default="0", help="gpu")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay")
    parser.add_argument(
        "--gen_input_size", type=float, default=512, help="gen_input_size"
    )
    parser.add_argument("--alpha", type=float, default=0.85, help="alpha")
    # 添加新的参数
    parser.add_argument(
        "--resnet18",
        type=bool,
        default=True,  # 使用ResNet-18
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

    # source返回的是一个数组，数组的每个元素是每个域的样本
    source0_dataloader = get_raw_mix_source(
        src0_dataset_path, batch_size=args.batch_size
    )
    source1_dataloader = get_raw_mix_source(
        src1_dataset_path, batch_size=args.batch_size
    )
    source2_dataloader = get_raw_mix_source(
        src2_dataset_path, batch_size=args.batch_size
    )
    target_dataloader = get_raw_target(tgt_dataset_path, batch_size=args.batch_size)

    source_clinet_name_dict = {"s0": "client 0", "s1": "client 1", "s2": "client 2"}

    dataloader_dict = {
        "s0": source0_dataloader,
        "s1": source1_dataloader,
        "s2": source2_dataloader,
    }

    client_list = list(source_clinet_name_dict.keys())

    """model"""
    metric = Classification()
    global_model, model_dict, optimizer_dict, scheduler_dict = GetFedModelFADMixVLCS(
        args, client_list
    )

    weight_dict, weight_dict_cls_domain = Cal_Weight_Dict(dataloader_dict, client_list)
    weight_dict_ga = {}
    for site_name in client_list:
        weight_dict_ga[site_name] = 1.0 / 3.0

    FedUpdateFADMix(model_dict, global_model)

    best_val = 0.0
    best_acc = 0
    best_acc_comms = 0
    step_size_decay = args.step_size / args.comm
    comms = 1

    for i in range(args.comm + 1):
        mmdLoss = []
        for domain_name in client_list:
            site_trainFADMix2A(
                i,
                domain_name,
                args,
                model_dict[domain_name],
                optimizer_dict[domain_name],
                scheduler_dict[domain_name],
                dataloader_dict[domain_name],
                log_ten,
                metric,
                args.num_classes,
                args.gen_input_size,
                args.alpha,
            )

        FedAvgFADMix2A(
            model_dict,
            weight_dict,
            weight_dict_cls_domain,
            weight_dict_ga,
            global_model,
        )
        #     mmdLoss.append(site_trainFADMix2A(i, domain_name, args, model_dict[domain_name],
        #                optimizer_dict[domain_name],
        #                scheduler_dict[domain_name],
        #                dataloader_dict[domain_name], log_ten,metric,args.num_classes, args.gen_input_size,args.alpha))
        # weight_dict_ga=UpdateWeightGa(weight_dict_ga,mmdLoss)
        # FedAvgFADMix2A(model_dict, weight_dict,weight_dict_cls_domain,weight_dict_ga,global_model)
        FedUpdateFADMix(model_dict, global_model)

        torch.cuda.empty_cache()

        # ---test domain---------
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
                tqdm(target_dataloader, desc="testing ")
            ):
                im = im.cuda()
                label = label.cuda()
                feature_test = global_model_fe.forward(im)
                feature_domain_test = global_model_domain_fe.forward(im)
                predict_prob_test_domain0 = global_model_cls_domain0.forward(
                    feature_test
                )
                predict_prob_test_domain1 = global_model_cls_domain1.forward(
                    feature_test
                )
                predict_prob_test_domain2 = global_model_cls_domain2.forward(
                    feature_test
                )
                weight = F.softmax(global_model_domain_cls(feature_domain_test), dim=1)
                batch_size_actual = im.shape[0]  # 使用实际批次大小
                prediction = (
                    weight[:, 0]
                    .unsqueeze(1)
                    .expand(batch_size_actual, args.num_classes)
                    * predict_prob_test_domain0
                )
                prediction += (
                    weight[:, 1]
                    .unsqueeze(1)
                    .expand(batch_size_actual, args.num_classes)
                    * predict_prob_test_domain1
                )
                prediction += (
                    weight[:, 2]
                    .unsqueeze(1)
                    .expand(batch_size_actual, args.num_classes)
                    * predict_prob_test_domain2
                )
                eval_loss += nn.CrossEntropyLoss()(prediction, label)
                total_count += im.shape[0]
                predictions.append(prediction.argmax(dim=1).cpu().detach().numpy())
                y_true.append(label.cpu().numpy())
        avg_loss, acc, f1 = print_metric(predictions, y_true, eval_loss, total_count)
        if acc > best_acc:
            best_acc = acc
            best_acc_comms = comms
        acc_text.write(f"acc_test:{comms} {acc}\n")
        acc_text.flush()
        clear_output()
        comms += 1

    with open(f"{args.root_dir}/allacc.txt", "a") as acc_all:
        acc_all.write(f"{args.task} {best_acc} {best_acc_comms} {acc}\n")


if __name__ == "__main__":
    main()
