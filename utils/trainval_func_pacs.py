import os
import torch.autograd as autograd

# from network.get_network import *
from network.get_network import *
import torch
from configs.default import *
import torch.nn.functional as F
from tqdm import tqdm
import random
from torch import optim
from easydl import *
import torch.distributions as dist
from collections import OrderedDict
import operator
from utils.dp import Clip
from numbers import Number
from torch import nn
from utils.mmd import MMD_loss
from network.FedProx import FedProx
from network.Scaffold import *
from copy import deepcopy

# 这里需要修改，不需要avg_pool，即不需要每个像素所得结果平均，直接获取结果即可
# 先不修改，看下结果
from torch.optim.lr_scheduler import _LRScheduler
from torch.optim.lr_scheduler import ReduceLROnPlateau


def epoch_site_trainSR(
    epochs,
    site_name,
    model_fe,
    model_cls,
    optimizer_fe,
    optimizer_cls,
    scheduler_fe,
    scheduler_cls,
    dataloader,
    log_ten,
    metric,
    args,
):
    model_fe.train()
    model_cls.train()
    for i, (imgs, labels, domain_label) in enumerate(dataloader):
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        features_params = model_fe.forward(imgs)
        z_dim = int(features_params.shape[-1] / 2)
        if len(features_params.shape) == 2:
            z_mu = features_params[:, :z_dim]
            z_sigma = F.softplus(features_params[:, z_dim:])
            z_dist = dist.Independent(dist.normal.Normal(z_mu, z_sigma), 1)
            features = z_dist.rsample()
        elif len(features_params.shape) == 3:
            flattened_features_params = features_params.view(
                -1, features_params.shape[-1]
            )
            z_mu = flattened_features_params[:, :z_dim]
            z_sigma = F.softplus(flattened_features_params[:, z_dim:])
            z_dist = dist.Independent(dist.normal.Normal(z_mu, z_sigma), 1)
            features = z_dist.rsample()
            features = features.view(imgs.shape[0], -1, z_dim)
        # predict_probs = model_cls.forward(features_params)
        predict_probs = model_cls.forward(features)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)

        obj = loss
        num_samples = features.shape[0]
        regL2R = torch.sum(features**2) / num_samples
        obj = obj + args.L2R_coeff * regL2R

        num_samples = labels.shape[0]
        reference_params = nn.Parameter(
            torch.ones(args.num_classes, features_params.shape[1])
        ).cuda()
        # dimension = reference_params.shape[1] / 2
        target_mu = reference_params[labels.to(dtype=torch.long).cuda(), :z_dim].cuda()
        target_sigma = F.softplus(
            reference_params[labels.to(dtype=torch.long), z_dim:]
        ).cuda()
        ##print("target_mu,target_sigma,z_sigma,z_mu",target_mu.shape,target_sigma.shape,z_sigma.shape,z_mu.shape)
        regCMI = (
            torch.sum(
                (
                    torch.log(target_sigma)
                    - torch.log(z_sigma)
                    + (z_sigma**2 + (target_mu - z_mu) ** 2) / (2 * target_sigma**2)
                    - 0.5
                )
            )
            / num_samples
        )
        obj = obj + args.CMI_coeff * regCMI

        with OptimizerManager([optimizer_fe, optimizer_cls]):
            obj.backward()
        log_ten.add_scalar(
            f"{site_name}_train_loss", obj.item(), epochs * len(dataloader) + i
        )
        metric.update(predict_probs, labels)
    log_ten.add_scalar(f"{site_name}_train_acc", metric.results()["acc"], epochs)
    scheduler_fe.step()
    scheduler_cls.step()


def site_trainSR(
    comm_rounds,
    site_name,
    args,
    model_fe,
    model_cls,
    optimizer_fe,
    optimizer_cls,
    scheduler_fe,
    scheduler_cls,
    dataloader,
    log_ten,
    metric,
):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        tbar.set_description(f"{site_name}_train")
        epoch_site_trainSR(
            comm_rounds * args.local_epochs + local_epoch,
            site_name,
            model_fe,
            model_cls,
            optimizer_fe,
            optimizer_cls,
            scheduler_fe,
            scheduler_cls,
            dataloader,
            log_ten,
            metric,
            args,
        )


class GradualWarmupScheduler(_LRScheduler):
    """Gradually warm-up(increasing) learning rate in optimizer.
    Proposed in 'Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour'.
    Args:
        optimizer (Optimizer): Wrapped optimizer.
        multiplier: target learning rate = base lr * multiplier
        total_epoch: target learning rate is reached at total_epoch, gradually
        after_scheduler: after target_epoch, use this scheduler(eg. ReduceLROnPlateau)
    """

    def __init__(self, optimizer, total_epoch, init_lr=1e-7, after_scheduler=None):
        self.init_lr = init_lr
        assert init_lr > 0, "Initial LR should be greater than 0."
        self.total_epoch = total_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    self.finished = True
                return self.after_scheduler.get_lr()
            return self.base_lrs

        return [
            (
                ((base_lr - self.init_lr) / self.total_epoch) * self.last_epoch
                + self.init_lr
            )
            for base_lr in self.base_lrs
        ]

    def step_ReduceLROnPlateau(self, metrics, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = (
            epoch if epoch != 0 else 1
        )  # ReduceLROnPlateau is called at the end of epoch, whereas others are called at beginning
        if self.last_epoch <= self.total_epoch:
            warmup_lr = [
                (
                    ((base_lr - self.init_lr) / self.total_epoch) * self.last_epoch
                    + self.init_lr
                )
                for base_lr in self.base_lrs
            ]
            for param_group, lr in zip(self.optimizer.param_groups, warmup_lr):
                param_group["lr"] = lr
        else:
            if epoch is None:
                self.after_scheduler.step(metrics, None)
            else:
                self.after_scheduler.step(metrics, epoch - self.total_epoch)

    def step(self, epoch=None, metrics=None):
        if type(self.after_scheduler) != ReduceLROnPlateau:
            if (self.finished and self.after_scheduler) or self.total_epoch == 0:
                if epoch is None:
                    self.after_scheduler.step(None)
                else:
                    self.after_scheduler.step(epoch - self.total_epoch)
            else:
                return super(GradualWarmupScheduler, self).step(epoch)
        else:
            self.step_ReduceLROnPlateau(metrics, epoch)


class CSSRCriterion(nn.Module):

    def get_onehot_label(self, y, clsnum):
        y = torch.reshape(y, [-1, 1]).long()
        return torch.zeros(y.shape[0], clsnum).cuda().scatter_(1, y, 1)

    def __init__(self, avg_order, enable_sigma=True):
        super().__init__()
        self.avg_order = {"avg_softmax": 1, "softmax_avg": 2}[avg_order]
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.enable_sigma = enable_sigma

    def forward(self, x, y=None, prob=False, pred=False):
        if self.avg_order == 1:
            g = self.avg_pool(x).view(x.shape[0], -1)
            g = torch.softmax(g, dim=1)
        elif self.avg_order == 2:
            g = torch.softmax(x, dim=1)
            g = self.avg_pool(g).view(x.size(0), -1)
        if prob:
            return g
        if pred:
            return torch.argmax(g, dim=1)
        loss = -torch.sum(
            self.get_onehot_label(y, g.shape[1]) * torch.log(g), dim=1
        ).mean()
        return loss


class OVALoss(nn.Module):
    def __init__(self):
        super(OVALoss, self).__init__()

    def forward(self, input, label):
        assert len(input.size()) == 3
        assert input.size(1) == 2

        input = F.softmax(input, 1)
        label_p = torch.zeros((input.size(0), input.size(2))).long().cuda()
        label_range = torch.range(0, input.size(0) - 1).long()
        label_p[label_range, label] = 1
        label_n = 1 - label_p
        open_loss_pos = torch.mean(
            torch.sum(-torch.log(input[:, 1, :] + 1e-8) * label_p, 1)
        )
        open_loss_neg = torch.mean(
            torch.max(-torch.log(input[:, 0, :] + 1e-8) * label_n, 1)[0]
        )
        return 0.5 * (open_loss_pos + open_loss_neg)


class ParamDict(OrderedDict):
    """Code adapted from https://github.com/Alok/rl_implementations/tree/master/reptile.
    A dictionary where the values are Tensors, meant to represent weights of
    a model. This subclass lets you perform arithmetic on weights directly."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, *kwargs)

    def sign(self):
        return ParamDict({k: torch.sign(v) for k, v in self.items()})

    def ge(self, number):
        return ParamDict({k: torch.ge(v, number) for k, v in self.items()})

    def le(self, number):
        return ParamDict({k: torch.le(v, number) for k, v in self.items()})

    def gt(self, number):
        return ParamDict({k: torch.gt(v, number) for k, v in self.items()})

    def lt(self, number):
        return ParamDict({k: torch.lt(v, number) for k, v in self.items()})

    def abs(self):
        return ParamDict({k: torch.abs(v) for k, v in self.items()})

    def _prototype(self, other, op):
        if isinstance(other, Number):
            return ParamDict({k: op(v, other) for k, v in self.items()})
        elif isinstance(other, dict):
            return ParamDict({k: op(self[k], other[k]) for k in self})
        else:
            raise NotImplementedError

    def __add__(self, other):
        return self._prototype(other, operator.add)

    def __rmul__(self, other):
        return self._prototype(other, operator.mul)

    __mul__ = __rmul__

    def __neg__(self):
        return ParamDict({k: -v for k, v in self.items()})

    def __rsub__(self, other):
        # a- b := a + (-b)
        return self.__add__(other.__neg__())

    __sub__ = __rsub__

    def __truediv__(self, other):
        return self._prototype(other, operator.truediv)

    def to(self, device):
        return ParamDict({k: v.to(device) for k, v in self.items()})


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0
        self.sum = 0

    def update(self, val, n=1):
        self.count += n
        self.sum += val * n

    def average(self):
        return self.sum / self.count

    def __repr__(self):
        r = self.sum / self.count
        if r < 1e-3:
            return "{:.2e}".format(r)
        else:
            return "%.4f" % (r)


def Shuffle_Batch_Data(data_in):
    len_total = len(data_in)
    idx_list = list(range(len_total))
    random.shuffle(idx_list)
    return data_in[idx_list]


def epoch_site_train(
    epochs,
    site_name,
    model_fe,
    model_cls,
    optimizer_fe,
    optimizer_cls,
    scheduler_fe,
    scheduler_cls,
    dataloader,
    log_ten,
    metric,
):
    model_fe.train()
    model_cls.train()
    for i, (imgs, labels, domain_labels) in enumerate(dataloader):
        # imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        # domain_labels = domain_labels.cuda()
        fcs = model_fe.forward(imgs)
        predict_probs = model_cls.forward(fcs)
        # optimzier.zero_grad()
        # output = model(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        with OptimizerManager([optimizer_fe, optimizer_cls]):
            loss.backward()
        # loss.backward()
        # optimzier.step()
        log_ten.add_scalar(
            f"{site_name}_train_loss", loss.item(), epochs * len(dataloader) + i
        )
        metric.update(predict_probs, labels)
    log_ten.add_scalar(f"{site_name}_train_acc", metric.results()["acc"], epochs)
    scheduler_fe.step()
    scheduler_cls.step()


def epoch_site_trainMeta(
    epochs,
    site_name,
    model_cls,
    optimizer_cls,
    scheduler_cls,
    dataloader_support,
    dataloader_query,
    log_ten,
    metric,
    inner_lr,
):
    model_cls.train()
    loss_sum = 0.0
    support_num_sample = []
    for i, (imgs, labels) in enumerate(dataloader_support):
        # imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        num_sample = labels.size(0)
        predict_probs = model_cls.forward(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        loss_sum += loss * num_sample
        support_num_sample.append(num_sample)
    grads = torch.autograd.grad(
        loss_sum / sum(support_num_sample),
        list(model_cls.parameters()),
        create_graph=True,
        retain_graph=True,
    )
    for p, g in zip(model_cls.parameters(), grads):
        p.data.add_(g.data, alpha=-inner_lr)
    for p in model_cls.parameters():
        if p.grad is not None:
            p.grad.zero_()
    loss_sum = 0
    query_num_sample = []
    for i, (imgs, labels) in enumerate(dataloader_query):
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        num_sample = labels.size(0)
        predict_probs = model_cls.forward(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        loss_sum += loss * num_sample
        query_num_sample.append(num_sample)
    spt_sz = np.sum(support_num_sample)
    qry_sz = np.sum(query_num_sample)
    # 这个优化器的唯一作用是清除网络多余的梯度信息
    # self.optimizer.zero_grad()
    # 获取此使的梯度, 这个梯度为一个 tensor
    grads = torch.autograd.grad(loss_sum / qry_sz, list(model_cls.parameters()))
    for p in model_cls.parameters():
        if p.grad is not None:
            p.grad.zero_()
    return grads


def compute_grad(
    model,
    data_batch,
    v=None,
    second_order_grads=False,
):
    imgs, labels = data_batch
    imgs = Variable(imgs.cuda())
    labels = Variable(labels.cuda())
    if second_order_grads:
        frz_model_params = deepcopy(model.state_dict())
        delta = 1e-3
        dummy_model_params_1 = OrderedDict()
        dummy_model_params_2 = OrderedDict()
        with torch.no_grad():
            for (layer_name, param), grad in zip(model.named_parameters(), v):
                dummy_model_params_1.update({layer_name: param + delta * grad})
                dummy_model_params_2.update({layer_name: param - delta * grad})

        model.load_state_dict(dummy_model_params_1, strict=False)
        predict_probs_1 = model.forward(imgs)
        loss_1 = nn.CrossEntropyLoss()(predict_probs_1, labels)
        grads_1 = torch.autograd.grad(loss_1, model.parameters())

        model.load_state_dict(dummy_model_params_2, strict=False)
        predict_probs_2 = model.forward(imgs)
        loss_2 = nn.CrossEntropyLoss()(predict_probs_2, labels)
        grads_2 = torch.autograd.grad(loss_2, model.parameters())

        model.load_state_dict(frz_model_params)

        grads = []
        with torch.no_grad():
            for g1, g2 in zip(grads_1, grads_2):
                grads.append((g1 - g2) / (2 * delta))
        return grads

    else:
        predict_probs = model.forward(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        grads = torch.autograd.grad(loss, model.parameters())
        return grads


def epoch_site_trainMaml(
    epochs,
    site_name,
    model_cls,
    optimizer_cls,
    scheduler_cls,
    dataloader,
    log_ten,
    metric,
    alpha,
    beta,
):
    model_cls.train()
    dataloader_iter = iter(dataloader)
    temp_model = deepcopy(model_cls)
    while True:
        try:
            data_batch_1 = next(dataloader_iter)
            grads = compute_grad(temp_model, data_batch_1)

            for param, grad in zip(temp_model.parameters(), grads):
                param.data.sub_(alpha * grad)

            data_batch_2 = next(dataloader_iter)
            grads_1st = compute_grad(temp_model, data_batch_2)

            data_batch_3 = next(dataloader_iter)
            grads_2nd = compute_grad(
                model_cls, data_batch_3, v=grads_1st, second_order_grads=True
            )
            # NOTE: Go check https://github.com/KarhouTam/Per-FedAvg/issues/2 if you confuse about the model update.
            for param, grad1, grad2 in zip(
                model_cls.parameters(), grads_1st, grads_2nd
            ):
                param.data.sub_(beta * grad1 - beta * alpha * grad2)
        except StopIteration:
            # 当迭代器没有更多数据时，结束循环
            break

    # for i, (imgs, labels) in enumerate(dataloader):
    #     #imgs, labels, domain_labels = data_list
    #     imgs = Variable(imgs.cuda())
    #     labels =  Variable(labels.cuda())
    #     predict_probs = model_cls.forward(imgs)
    #     loss = nn.CrossEntropyLoss()(predict_probs, labels)
    #     with OptimizerManager(
    #             [optimizer_fe,optimizer_cls]):
    #         loss.backward()
    #     log_ten.add_scalar(f'{site_name}_train_loss', loss.item(), epochs*len(dataloader)+i)
    #     metric.update(predict_probs, labels)
    # log_ten.add_scalar(f'{site_name}_train_acc', metric.results()['acc'], epochs)
    # scheduler_cls.step()


def site_train(
    comm_rounds,
    site_name,
    args,
    model_fe,
    model_cls,
    optimizer_fe,
    optimizer_cls,
    scheduler_fe,
    scheduler_cls,
    dataloader,
    log_ten,
    metric,
):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        tbar.set_description(f"{site_name}_train")
        epoch_site_train(
            comm_rounds * args.local_epochs + local_epoch,
            site_name,
            model_fe,
            model_cls,
            optimizer_fe,
            optimizer_cls,
            scheduler_fe,
            scheduler_cls,
            dataloader,
            log_ten,
            metric,
        )


def site_train(
    comm_rounds,
    site_name,
    args,
    model_fe,
    model_cls,
    optimizer_fe,
    optimizer_cls,
    scheduler_fe,
    scheduler_cls,
    dataloader,
    log_ten,
    metric,
):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        tbar.set_description(f"{site_name}_train")
        epoch_site_train(
            comm_rounds * args.local_epochs + local_epoch,
            site_name,
            model_fe,
            model_cls,
            optimizer_fe,
            optimizer_cls,
            scheduler_fe,
            scheduler_cls,
            dataloader,
            log_ten,
            metric,
        )


def site_train_iir1(site_name, args, model_fe, model_cls, dataloader):
    grad_sum = tuple(torch.zeros_like(g) for g in list(model_cls.parameters()))
    total_batch = 0
    for i, (imgs, labels) in enumerate(dataloader):
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        fcs = model_fe.forward(imgs)
        predict_probs = model_cls.forward(fcs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        grad_batch = autograd.grad(loss, model_cls.parameters(), create_graph=False)
        grad_sum = tuple(g1 + g2 for g1, g2 in zip(grad_sum, grad_batch))
        total_batch += 1
    grad_mean_new = tuple(grad / total_batch for grad in grad_sum)
    return grad_mean_new


def site_train_iir2(
    comm_rounds,
    grad_mean,
    site_name,
    args,
    model_fe,
    model_cls,
    optimizer_fe,
    optimizer_cls,
    dataloader,
    log_ten,
    metric,
):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        model_fe.train()
        model_cls.train()
        for i, (imgs, labels) in enumerate(dataloader):
            imgs = Variable(imgs.cuda())
            labels = Variable(labels.cuda())
            # optimizer_fe.zero_grad()
            # optimizer_cls.zero_grad()
            fcs = model_fe.forward(imgs)
            predict_probs = model_cls.forward(fcs)
            loss_erm = nn.CrossEntropyLoss()(predict_probs, labels)
            grad_client = autograd.grad(
                loss_erm, model_cls.parameters(), create_graph=True
            )
            penalty_value = 0
            for g_client, g_m in zip(grad_client, grad_mean):
                penalty_value += (g_client - g_m).pow(2).sum()
            loss = loss_erm + args.penalty_weight * penalty_value
            loss.backward(retain_graph=True)
            optimizer_fe.step()
            optimizer_cls.step()
            optimizer_fe.zero_grad()
            optimizer_cls.zero_grad()


def site_trainMaml(
    comm_rounds,
    site_name,
    args,
    model_cls,
    optimizer_cls,
    scheduler_cls,
    dataloader,
    log_ten,
    metric,
):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        tbar.set_description(f"{site_name}_train")
        epoch_site_trainMaml(
            comm_rounds * args.local_epochs + local_epoch,
            site_name,
            model_cls,
            optimizer_cls,
            scheduler_cls,
            dataloader,
            log_ten,
            metric,
            args.alpha,
            args.beta,
        )


def site_trainMeta(
    comm_rounds,
    site_name,
    args,
    model_cls,
    optimizer_cls,
    scheduler_cls,
    dataloader_support,
    dataloader_query,
    log_ten,
    metric,
):
    grads = epoch_site_trainMeta(
        comm_rounds * args.local_epochs,
        site_name,
        model_cls,
        optimizer_cls,
        scheduler_cls,
        dataloader_support,
        dataloader_query,
        log_ten,
        metric,
        args.lr,
    )
    return grads


def site_evaluation(
    epochs,
    site_name,
    args,
    model_fe,
    model_cls,
    dataloader,
    log_file,
    log_ten,
    metric,
    note="after_fed",
):
    model_fe.eval()
    model_cls.eval()
    with torch.no_grad():
        for i, (imgs, labels, domain_label) in enumerate(dataloader):
            imgs = Variable(imgs.cuda())
            output = model_cls(model_fe(imgs))
            metric.update(output, labels)
    results_dict = metric.results()
    log_ten.add_scalar(f"{note}_{site_name}_loss", results_dict["loss"], epochs)
    log_ten.add_scalar(f"{note}_{site_name}_acc", results_dict["acc"], epochs)
    log_file.info(
        f'{note} Round: {epochs:3d} | Epochs: {args.local_epochs*epochs:3d} | Domain: {site_name} | loss: {results_dict["loss"]:.4f} | Acc: {results_dict["acc"]*100:.2f}%'
    )

    return results_dict


def site_evaluation_class_level(
    epochs,
    site_name,
    args,
    model,
    dataloader,
    log_file,
    log_ten,
    metric,
    note="after_fed",
):
    model.eval()
    with torch.no_grad():
        for (
            imgs,
            labels,
            domain_labels,
        ) in dataloader:
            imgs = imgs.cuda()
            output = model(imgs)
            metric.update(output, labels)
    results_dict = metric.results()
    log_ten.add_scalar(f"{note}_{site_name}_loss", results_dict["loss"], epochs)
    log_ten.add_scalar(f"{note}_{site_name}_acc", results_dict["acc"], epochs)
    log_ten.add_scalar(
        f"{note}_{site_name}_class_acc", results_dict["class_level_acc"], epochs
    )
    log_file.info(
        f'{note} Round: {epochs:3d} | Epochs: {args.local_epochs*epochs:3d} | Domain: {site_name} | loss: {results_dict["loss"]:.4f} | Acc: {results_dict["acc"]*100:.2f}% | C Acc: {results_dict["class_level_acc"]*100:.2f}%'
    )

    return results_dict


def site_only_evaluation(model, dataloader, metric):
    model.eval()
    with torch.no_grad():
        for (
            imgs,
            labels,
            domain_labels,
        ) in dataloader:
            imgs = imgs.cuda()
            output = model(imgs)
            metric.update(output, labels)
    results_dict = metric.results()
    return results_dict


def GetFedModel(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetwork(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetwork(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.Adam(
            model_dict_fe[domain_name].module.parameters(),
            lr=args.lr / 10,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls[domain_name] = optim.Adam(
            model_dict_cls[domain_name].module.parameters(),
            lr=args.lr,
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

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


def GetFedModelSGD(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetwork(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetwork(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.SGD(
            model_dict_fe[domain_name].module.parameters(),
            lr=args.lr / 10,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls[domain_name] = optim.SGD(
            model_dict_cls[domain_name].module.parameters(),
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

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


def GetFedModelPACS(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetworkPACS(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkPACS(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        # optimizer_dict_fe[domain_name] = optim.SGD(model_dict_fe[domain_name].module.parameters(), lr=args.lr, momentum=0.9,
        #                                               weight_decay=5e-4)
        # optimizer_dict_cls[domain_name] = optim.SGD(model_dict_cls[domain_name].module.parameters(), lr=args.lr,lr=args.lr, momentum=0.9,
        #                                               weight_decay=5e-4)
        optimizer_dict_fe[domain_name] = optim.SGD(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=5e-4,
        )
        optimizer_dict_cls[domain_name] = optim.SGD(
            model_dict_cls[domain_name].module.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=5e-4,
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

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


def GetFedModelKAT(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetworkKAT(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkKAT(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.Adam(
            model_dict_fe[domain_name].module.parameters(),
            lr=args.lr / 10,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls[domain_name] = optim.Adam(
            model_dict_cls[domain_name].module.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        # optimizer_dict_fe[domain_name] = optim.SGD(model_dict_fe[domain_name].module.parameters(), lr=args.lr,momentum=0.9,weight_decay=args.weight_decay)
        # optimizer_dict_cls[domain_name] = optim.SGD(model_dict_cls[domain_name].module.parameters(), lr=args.lr,momentum=0.9,weight_decay=args.weight_decay)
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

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


# def GetFedModelKAT(args, num_classes, domain_list,is_train=True):
#     global_model_fe, global_model_cls = GetNetworkKAT(args, args.num_classes, True)
#     #global_model = global_model.cuda()
#     model_dict_fe = {}
#     model_dict_cls = {}
#     optimizer_dict_fe = {}
#     optimizer_dict_cls = {}
#     scheduler_dict_fe = {}
#     scheduler_dict_cls = {}
#     for domain_name in domain_list:
#         model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkKAT(args, num_classes, is_train)
#         #model_dict[domain_name] = model_dict[domain_name].cuda()
#         optimizer_dict_fe[domain_name] = optim.Adam(model_dict_fe[domain_name].module.parameters(), lr=args.lr/10,weight_decay=args.weight_decay)
#         optimizer_dict_cls[domain_name] = optim.Adam(model_dict_cls[domain_name].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
#         total_epochs = args.local_epochs * args.comm
#         if args.lr_policy == 'step':
#             scheduler_dict_fe[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_fe[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
#             scheduler_dict_cls[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_cls[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
#         # elif args.lr_policy == 'mul_step':
#         #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
#         # elif args.lr_policy == 'exp95':
#         #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
#         # elif args.lr_policy == 'exp98':
#         #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
#         # elif args.lr_policy == 'exp99':
#         #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
#         # elif args.lr_policy == 'cos':
#         #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

#     return global_model_fe, global_model_cls,model_dict_fe,model_dict_cls, optimizer_dict_fe,optimizer_dict_cls, scheduler_dict_fe,scheduler_dict_cls


def GetFedModelMamlKAT(args, num_classes, domain_list, is_train=True):
    global_model_cls = GetNetworkMamlKAT(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_cls = {}
    optimizer_dict_cls = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_cls[domain_name] = GetNetworkMamlKAT(args, num_classes, is_train)
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_cls[domain_name] = optim.Adam(
            model_dict_cls[domain_name].module.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        total_epochs = args.local_epochs * args.comm
        if args.lr_policy == "step":
            scheduler_dict_cls[domain_name] = torch.optim.lr_scheduler.StepLR(
                optimizer_dict_cls[domain_name],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

    return global_model_cls, model_dict_cls, optimizer_dict_cls, scheduler_dict_cls


def GetFedModelProxKAT(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetwork(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetwork(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        # optimizer_dict_fe[domain_name] = optim.Adam(model_dict_fe[domain_name].module.parameters(), lr=args.lr/10,weight_decay=args.weight_decay)
        # optimizer_dict_cls[domain_name] = optim.Adam(model_dict_cls[domain_name].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_fe[domain_name] = FedProx(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr / 10,
            momentum=args.weight_decay,
            weight_decay=args.weight_decay,
            mu=args.mu,
        )
        optimizer_dict_fe[domain_name].update_old_init(
            global_model_fe.parameters()
        )  # 保存初始化的wt
        optimizer_dict_cls[domain_name] = FedProx(
            model_dict_cls[domain_name].parameters(),
            lr=args.lr,
            momentum=args.weight_decay,
            weight_decay=args.weight_decay,
            mu=args.mu,
        )
        optimizer_dict_cls[domain_name].update_old_init(
            global_model_cls.parameters()
        )  # 保存初始化的wt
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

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


def GetFedModelProx(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetwork(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetwork(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        # optimizer_dict_fe[domain_name] = optim.Adam(model_dict_fe[domain_name].module.parameters(), lr=args.lr/10,weight_decay=args.weight_decay)
        # optimizer_dict_cls[domain_name] = optim.Adam(model_dict_cls[domain_name].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_fe[domain_name] = FedProx(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr / 10,
            momentum=args.weight_decay,
            weight_decay=args.weight_decay,
            mu=args.mu,
        )
        optimizer_dict_fe[domain_name].update_old_init(
            global_model_fe.parameters()
        )  # 保存初始化的wt
        optimizer_dict_cls[domain_name] = FedProx(
            model_dict_cls[domain_name].parameters(),
            lr=args.lr,
            momentum=args.weight_decay,
            weight_decay=args.weight_decay,
            mu=args.mu,
        )
        optimizer_dict_cls[domain_name].update_old_init(
            global_model_cls.parameters()
        )  # 保存初始化的wt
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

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


def GetFedModelScafKAT(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetworkKAT(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    ci_dict_fe = {}
    ci_dict_cls = {}
    c_fe = GenZeroParamList(global_model_fe)
    c_cls = GenZeroParamList(global_model_cls)
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkKAT(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        ci_dict_fe[domain_name] = GenZeroParamList(model_dict_fe[domain_name])
        ci_dict_cls[domain_name] = GenZeroParamList(model_dict_cls[domain_name])
        optimizer_dict_fe[domain_name] = Scaffold(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr / 10,
            momentum=args.weight_decay,
            weight_decay=5e-4,
        )
        optimizer_dict_cls[domain_name] = Scaffold(
            model_dict_cls[domain_name].parameters(),
            lr=args.lr,
            momentum=args.weight_decay,
            weight_decay=5e-4,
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

    return (
        global_model_fe,
        global_model_cls,
        model_dict_fe,
        model_dict_cls,
        optimizer_dict_fe,
        optimizer_dict_cls,
        scheduler_dict_fe,
        scheduler_dict_cls,
        ci_dict_fe,
        ci_dict_cls,
        c_fe,
        c_cls,
    )


def GetFedModelScaf(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetwork(args, args.num_classes, True)
    # global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    ci_dict_fe = {}
    ci_dict_cls = {}
    c_fe = GenZeroParamList(global_model_fe)
    c_cls = GenZeroParamList(global_model_cls)
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetwork(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        ci_dict_fe[domain_name] = GenZeroParamList(model_dict_fe[domain_name])
        ci_dict_cls[domain_name] = GenZeroParamList(model_dict_cls[domain_name])
        optimizer_dict_fe[domain_name] = Scaffold(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr / 10,
            momentum=args.weight_decay,
            weight_decay=5e-4,
        )
        optimizer_dict_cls[domain_name] = Scaffold(
            model_dict_cls[domain_name].parameters(),
            lr=args.lr,
            momentum=args.weight_decay,
            weight_decay=5e-4,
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
        # elif args.lr_policy == 'mul_step':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.MultiStepLR(optimizer_dict[domain_name], milestones=[int(total_epochs*0.3), int(total_epochs*0.8)], gamma=0.1)
        # elif args.lr_policy == 'exp95':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.95)
        # elif args.lr_policy == 'exp98':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.98)
        # elif args.lr_policy == 'exp99':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.ExponentialLR(optimizer_dict[domain_name], gamma=0.99)
        # elif args.lr_policy == 'cos':
        #     scheduler_dict[domain_name] = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_dict[domain_name], T_max=total_epochs)

    return (
        global_model_fe,
        global_model_cls,
        model_dict_fe,
        model_dict_cls,
        optimizer_dict_fe,
        optimizer_dict_cls,
        scheduler_dict_fe,
        scheduler_dict_cls,
        ci_dict_fe,
        ci_dict_cls,
        c_fe,
        c_cls,
    )


def GetFedModelSR(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetworkSR(args, args.num_classes, True)
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}

    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkSR(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.Adam(
            model_dict_fe[domain_name].module.parameters(),
            lr=args.lr / 10,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls[domain_name] = optim.Adam(
            model_dict_cls[domain_name].module.parameters(),
            lr=args.lr,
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


def GetFedModelSRPACS(args, num_classes, domain_list, is_train=True):
    global_model_fe, global_model_cls = GetNetworkSRPACS(args, args.num_classes, True)
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkSRPACS(
            args, num_classes, is_train
        )
        # model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.SGD(
            model_dict_fe[domain_name].parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=5e-4,
        )
        optimizer_dict_cls[domain_name] = optim.SGD(
            model_dict_cls[domain_name].module.parameters(),
            lr=args.lr,
            momentum=0.9,
            weight_decay=5e-4,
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


def SaveCheckPoint(
    args, model, epochs, path, optimizer=None, schedule=None, note="best_val"
):
    check_dict = {
        "args": args,
        "epochs": epochs,
        "model": model.state_dict(),
        "note": note,
    }
    if optimizer is not None:
        check_dict["optimizer"] = optimizer.state_dict()
    if schedule is not None:
        check_dict["shceduler"] = schedule.state_dict()
    if not os.path.isdir(path):
        os.makedirs(path)

    torch.save(check_dict, os.path.join(path, note + ".pt"))


def epoch_site_trainADG(
    epochs, site_name, model, optimizer, scheduler, dataloader, log_ten, metric
):
    model[0].train()
    model[1].train()
    model[2].train()
    model[3].train()
    for i, (imgs, labels, domain_label) in enumerate(dataloader):
        # imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        labels = torch.tensor(labels, dtype=torch.long)
        # domain_labels = domain_labels.cuda()
        fcs = model[0].forward(imgs)
        predict_probs = model[1].forward(fcs)
        # optimzier.zero_grad()
        # output = model(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        with OptimizerManager([optimizer[0], optimizer[1]]):
            loss.backward()
        # loss.backward()
        # optimzier.step()
        log_ten.add_scalar(
            f"{site_name}_train_loss", loss.item(), epochs * len(dataloader) + i
        )
        metric.update(predict_probs, labels)
    log_ten.add_scalar(f"{site_name}_train_acc", metric.results()["acc"], epochs)
    scheduler[0].step()
    scheduler[1].step()


def epoch_site_secondtrainADMMD(
    epochs,
    site_name,
    model,
    optimizer,
    scheduler,
    dataloader,
    log_ten,
    metric,
    num_classes,
    gen_input_size,
    alpha,
):
    total = 0
    mmdloss = 0
    mmd = MMD_loss().cuda()
    for i, (imgs, labels) in enumerate(dataloader):
        total += 1
        model[2].eval()
        model[3].eval()
        # imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        labels_hot = torch.zeros(labels.size(0), num_classes).cuda()
        labels_hot.scatter_(1, labels.view(-1, 1), 0.6)
        randomn = torch.rand(labels.size(0), gen_input_size).cuda()
        # domain_labels = domain_labels.cuda()
        fcs = model[0].forward(imgs)
        predict_probs = model[1].forward(fcs)
        # optimzier.zero_grad()
        # output = model(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)

        loss_enc = torch.mean(torch.pow(1 - model[3](labels_hot, fcs), 2))
        loss_cla = alpha * loss + (1 - alpha) * loss_enc
        with OptimizerManager([optimizer[0], optimizer[1]]):
            loss_cla.backward()
        # loss.backward()
        # optimzier.step()
        # log_ten.add_scalar(f'{site_name}_train_loss', loss.item(), epochs*len(dataloader)+i)
        # metric.update(predict_probs, labels)
        # log_ten.add_scalar(f'{site_name}_train_acc', metric.results()['acc'], epochs)
        scheduler[0].step()
        scheduler[1].step()

        # training discriminator
        model[0].eval()
        model[3].train()
        optimizer[3].zero_grad()
        feature = model[0].forward(imgs)
        gen_feature = model[2](y=labels_hot, x=randomn)
        ##print("feature,gen_feature",feature.shape,gen_feature.shape,labels_hot.shape)
        loss_discriminator = -torch.mean(
            torch.pow(model[3](labels_hot, gen_feature), 2)
            + torch.pow(1 - model[3](labels_hot, feature), 2)
        )
        loss_discriminator.backward()
        optimizer[3].step()
        model[3].eval()

        # training distribution generator
        model[2].train()
        optimizer[2].zero_grad()
        gen_feature = model[2](y=labels_hot, x=randomn).detach()
        loss_gene = torch.mean(torch.pow(1 - model[3](labels_hot, gen_feature), 2))
        loss_gene.backward()
        optimizer[2].step()
        model[2].eval()

        gen_feature = model[2](y=labels_hot, x=randomn).detach()
        feature = model[0].forward(imgs)
        mmdloss += mmd(gen_feature, feature)
    return mmdloss / total


def epoch_site_secondtrainADG(
    epochs,
    site_name,
    model,
    optimizer,
    scheduler,
    dataloader,
    log_ten,
    metric,
    num_classes,
    gen_input_size,
    alpha,
):
    for i, (imgs, labels, domain_label) in enumerate(dataloader):
        model[2].eval()
        model[3].eval()
        # imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels = Variable(labels.cuda())
        labels = torch.tensor(labels, dtype=torch.long)
        labels_hot = torch.zeros(labels.size(0), num_classes).cuda()
        labels_hot.scatter_(1, labels.view(-1, 1), 0.6)
        randomn = torch.rand(labels.size(0), gen_input_size).cuda()
        # domain_labels = domain_labels.cuda()
        fcs = model[0].forward(imgs)
        predict_probs = model[1].forward(fcs)
        # optimzier.zero_grad()
        # output = model(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)

        loss_enc = torch.mean(torch.pow(1 - model[3](labels_hot, fcs), 2))
        loss_cla = alpha * loss + (1 - alpha) * loss_enc
        with OptimizerManager([optimizer[0], optimizer[1]]):
            loss_cla.backward()
        # loss.backward()
        # optimzier.step()
        # log_ten.add_scalar(f'{site_name}_train_loss', loss.item(), epochs*len(dataloader)+i)
        # metric.update(predict_probs, labels)
        # log_ten.add_scalar(f'{site_name}_train_acc', metric.results()['acc'], epochs)
        scheduler[0].step()
        scheduler[1].step()

        # training discriminator
        model[0].eval()
        model[3].train()
        optimizer[3].zero_grad()
        feature = model[0].forward(imgs)
        gen_feature = model[2](y=labels_hot, x=randomn)
        ##print("feature,gen_feature",feature.shape,gen_feature.shape,labels_hot.shape)
        loss_discriminator = -torch.mean(
            torch.pow(model[3](labels_hot, gen_feature), 2)
            + torch.pow(1 - model[3](labels_hot, feature), 2)
        )
        loss_discriminator.backward()
        optimizer[3].step()
        model[3].eval()

        # training distribution generator
        model[2].train()
        optimizer[2].zero_grad()
        gen_feature = model[2](y=labels_hot, x=randomn).detach()
        loss_gene = torch.mean(torch.pow(1 - model[3](labels_hot, gen_feature), 2))
        loss_gene.backward()
        optimizer[2].step()
        model[2].eval()


def site_trainADG(
    comm_rounds,
    site_name,
    args,
    model,
    optimizer,
    scheduler,
    dataloader,
    log_ten,
    metric,
    num_classes,
    gen_input_size,
    alpha,
):
    tbar1 = tqdm(range(args.local_epochs1))
    tbar2 = tqdm(range(args.local_epochs2))
    for local_epoch in tbar1:
        tbar1.set_description(f"{site_name}_train")
        epoch_site_trainADG(
            comm_rounds * args.local_epochs1 + local_epoch,
            site_name,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
        )
    for local_epoch in tbar2:
        tbar2.set_description(f"{site_name}_secondtrain")
        epoch_site_secondtrainADG(
            comm_rounds * args.local_epochs2 + local_epoch,
            site_name,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
            num_classes,
            gen_input_size,
            alpha,
        )


def site_trainADMMD(
    comm_rounds,
    site_name,
    args,
    model,
    optimizer,
    scheduler,
    dataloader,
    log_ten,
    metric,
    num_classes,
    gen_input_size,
    alpha,
):
    tbar1 = tqdm(range(args.local_epochs1))
    tbar2 = tqdm(range(args.local_epochs2))
    for local_epoch in tbar1:
        tbar1.set_description(f"{site_name}_train")
        epoch_site_trainADG(
            comm_rounds * args.local_epochs1 + local_epoch,
            site_name,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
        )
    for local_epoch in tbar2:
        tbar2.set_description(f"{site_name}_secondtrain")
        mmdloss = epoch_site_secondtrainADMMD(
            comm_rounds * args.local_epochs2 + local_epoch,
            site_name,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
            num_classes,
            gen_input_size,
            alpha,
        )
    return mmdloss


def site_trainADGC(
    comm_rounds,
    site_name,
    args,
    pre_model,
    model,
    optimizer,
    scheduler,
    dataloader,
    log_ten,
    metric,
    num_classes,
    gen_input_size,
    alpha,
):
    tbar1 = tqdm(range(args.local_epochs1))
    tbar2 = tqdm(range(args.local_epochs2))
    for local_epoch in tbar1:
        tbar1.set_description(f"{site_name}_train")
        epoch_site_trainADG(
            comm_rounds * args.local_epochs1 + local_epoch,
            site_name,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
        )
    for local_epoch in tbar2:
        tbar2.set_description(f"{site_name}_secondtrain")
        epoch_site_secondtrainADGC(
            comm_rounds * args.local_epochs2 + local_epoch,
            site_name,
            pre_model,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
            num_classes,
            gen_input_size,
            alpha,
        )


def site_trainADGOpen(
    comm_rounds,
    site_name,
    args,
    model,
    optimizer,
    scheduler,
    dataloader,
    log_ten,
    metric,
    num_classes,
    gen_input_size,
    alpha,
):
    tbar1 = tqdm(range(args.local_epochs1))
    tbar2 = tqdm(range(args.local_epochs2))
    for local_epoch in tbar1:
        tbar1.set_description(f"{site_name}_train")
        epoch_site_trainADGOpen(
            comm_rounds * args.local_epochs1 + local_epoch,
            site_name,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
        )
    for local_epoch in tbar2:
        tbar2.set_description(f"{site_name}_secondtrain")
        epoch_site_secondtrainADGOpen(
            comm_rounds * args.local_epochs2 + local_epoch,
            site_name,
            model,
            optimizer,
            scheduler,
            dataloader,
            log_ten,
            metric,
            num_classes,
            gen_input_size,
            alpha,
        )


def GetFedModelFADGN(args, num_classes, domain_list, is_train=True):
    global_model = GetNetworkFADGN(args, args.num_classes, True)
    model_dict = {}
    optimizer_dict = {}
    scheduler_dict = {}

    for domain_name in domain_list:
        model_dict[domain_name] = GetNetworkFADGN(args, num_classes, is_train)
        optimizer_dict_fe = optim.Adam(
            model_dict[domain_name][0].module.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls = optim.Adam(
            model_dict[domain_name][1].module.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_ge = optim.Adam(
            model_dict[domain_name][2].module.parameters(), lr=0.0007, weight_decay=1e-5
        )
        optimizer_dict_dis = optim.Adam(
            model_dict[domain_name][3].module.parameters(), lr=0.0007, weight_decay=1e-5
        )
        optimizer_dict[domain_name] = [
            optimizer_dict_fe,
            optimizer_dict_cls,
            optimizer_dict_ge,
            optimizer_dict_dis,
        ]
        total_epochs = (args.local_epochs1 + args.local_epochs2) * args.comm
        if args.lr_policy == "step":
            scheduler_dict_fe = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][0],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_cls = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][1],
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
                scheduler_dict_cls,
                scheduler_dict_ge,
                scheduler_dict_dis,
            ]
    return global_model, model_dict, optimizer_dict, scheduler_dict


def GetFedModelFADGNKAT(args, num_classes, domain_list, is_train=True):
    global_model = GetNetworkFADGNKAT(args, args.num_classes, True)
    model_dict = {}
    optimizer_dict = {}
    scheduler_dict = {}

    for domain_name in domain_list:
        model_dict[domain_name] = GetNetworkFADGNKAT(args, num_classes, is_train)
        optimizer_dict_fe = optim.Adam(
            model_dict[domain_name][0].module.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls = optim.Adam(
            model_dict[domain_name][1].module.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_ge = optim.Adam(
            model_dict[domain_name][2].module.parameters(), lr=0.0007, weight_decay=1e-5
        )
        optimizer_dict_dis = optim.Adam(
            model_dict[domain_name][3].module.parameters(), lr=0.0007, weight_decay=1e-5
        )
        optimizer_dict[domain_name] = [
            optimizer_dict_fe,
            optimizer_dict_cls,
            optimizer_dict_ge,
            optimizer_dict_dis,
        ]
        total_epochs = (args.local_epochs1 + args.local_epochs2) * args.comm
        if args.lr_policy == "step":
            scheduler_dict_fe = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][0],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_cls = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][1],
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
                scheduler_dict_cls,
                scheduler_dict_ge,
                scheduler_dict_dis,
            ]
    return global_model, model_dict, optimizer_dict, scheduler_dict


def GetFedModelFADGNPACS(args, num_classes, domain_list, is_train=True):
    global_model = GetNetworkFADGNPACS(args, args.num_classes, True)
    model_dict = {}
    optimizer_dict = {}
    scheduler_dict = {}

    for domain_name in domain_list:
        model_dict[domain_name] = GetNetworkFADGNPACS(args, num_classes, is_train)
        optimizer_dict_fe = optim.Adam(
            model_dict[domain_name][0].parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_cls = optim.Adam(
            model_dict[domain_name][1].module.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizer_dict_ge = optim.Adam(
            model_dict[domain_name][2].module.parameters(), lr=0.0007, weight_decay=1e-5
        )
        optimizer_dict_dis = optim.Adam(
            model_dict[domain_name][3].module.parameters(), lr=0.0007, weight_decay=1e-5
        )
        optimizer_dict[domain_name] = [
            optimizer_dict_fe,
            optimizer_dict_cls,
            optimizer_dict_ge,
            optimizer_dict_dis,
        ]
        total_epochs = (args.local_epochs1 + args.local_epochs2) * args.comm
        if args.lr_policy == "step":
            scheduler_dict_fe = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][0],
                step_size=int(total_epochs * 0.8),
                gamma=0.1,
            )
            scheduler_dict_cls = torch.optim.lr_scheduler.StepLR(
                optimizer_dict[domain_name][1],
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
                scheduler_dict_cls,
                scheduler_dict_ge,
                scheduler_dict_dis,
            ]
    return global_model, model_dict, optimizer_dict, scheduler_dict
