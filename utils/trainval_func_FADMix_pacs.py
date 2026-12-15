import os
from network.get_network_FADMix import GetNetworkFADMix,GetNetworkFADMixPACS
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
from numbers import Number
from torch import nn
from utils.mmd import MMD_loss
#这里需要修改，不需要avg_pool，即不需要每个像素所得结果平均，直接获取结果即可
#先不修改，看下结果
from torch.optim.lr_scheduler import _LRScheduler
from torch.optim.lr_scheduler import ReduceLROnPlateau

class GradualWarmupScheduler(_LRScheduler):

    """ Gradually warm-up(increasing) learning rate in optimizer.
    Proposed in 'Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour'.
    Args:
        optimizer (Optimizer): Wrapped optimizer.
        multiplier: target learning rate = base lr * multiplier
        total_epoch: target learning rate is reached at total_epoch, gradually
        after_scheduler: after target_epoch, use this scheduler(eg. ReduceLROnPlateau)
    """

    def __init__(self, optimizer, total_epoch, init_lr=1e-7, after_scheduler=None):
        self.init_lr = init_lr
        assert init_lr > 0, 'Initial LR should be greater than 0.'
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

        return [(((base_lr - self.init_lr) / self.total_epoch) * self.last_epoch + self.init_lr) for base_lr in
                self.base_lrs]

    def step_ReduceLROnPlateau(self, metrics, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch if epoch != 0 else 1  # ReduceLROnPlateau is called at the end of epoch, whereas others are called at beginning
        if self.last_epoch <= self.total_epoch:
            warmup_lr = [(((base_lr - self.init_lr) / self.total_epoch) * self.last_epoch + self.init_lr) for base_lr in
                         self.base_lrs]
            for param_group, lr in zip(self.optimizer.param_groups, warmup_lr):
                param_group['lr'] = lr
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
    def update(self,val,n=1):
        self.count += n
        self.sum += val*n
    def average(self):
        return self.sum/self.count
    def __repr__(self):
        r = self.sum/self.count
        if r<1e-3:
            return '{:.2e}'.format(r)
        else:
            return '%.4f'%(r)
def Shuffle_Batch_Data(data_in):
    len_total = len(data_in)
    idx_list = list(range(len_total))
    random.shuffle(idx_list)
    return data_in[idx_list]

def epoch_site_train(epochs, site_name, model_fe, model_cls, optimizer_fe, optimizer_cls,scheduler_fe, scheduler_cls, dataloader, log_ten, metric):
    model_fe.train()
    model_cls.train()
    for i, (imgs, labels) in enumerate(dataloader):
        #imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels =  Variable(labels.cuda())
        #domain_labels = domain_labels.cuda()
        fcs = model_fe.forward(imgs)
        predict_probs = model_cls.forward(fcs)
        # optimzier.zero_grad()
        # output = model(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        with OptimizerManager(
                [optimizer_fe,optimizer_cls]):
            loss.backward()
        # loss.backward()
        # optimzier.step()
        log_ten.add_scalar(f'{site_name}_train_loss', loss.item(), epochs*len(dataloader)+i)
        metric.update(predict_probs, labels)
    log_ten.add_scalar(f'{site_name}_train_acc', metric.results()['acc'], epochs)
    scheduler_fe.step()
    scheduler_cls.step()

    
def site_train(comm_rounds, site_name, args, model_fe,model_cls, optimizer_fe, 
optimizer_cls,scheduler_fe, scheduler_cls,dataloader, log_ten, metric):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        tbar.set_description(f'{site_name}_train')
        epoch_site_train(comm_rounds*args.local_epochs + local_epoch, site_name, model_fe, model_cls, optimizer_fe, optimizer_cls,scheduler_fe, scheduler_cls, dataloader, log_ten, metric)

def site_evaluation(epochs, site_name, args, model_fe,model_cls, dataloader, log_file, log_ten, metric, note='after_fed'):
    model_fe.eval()
    model_cls.eval()
    with torch.no_grad():
        for i, (imgs, labels) in enumerate(dataloader):
            imgs = Variable(imgs.cuda())
            output = model_cls(model_fe(imgs))
            metric.update(output, labels)
    results_dict = metric.results()
    log_ten.add_scalar(f'{note}_{site_name}_loss', results_dict['loss'], epochs)
    log_ten.add_scalar(f'{note}_{site_name}_acc', results_dict['acc'], epochs)
    log_file.info(f'{note} Round: {epochs:3d} | Epochs: {args.local_epochs*epochs:3d} | Domain: {site_name} | loss: {results_dict["loss"]:.4f} | Acc: {results_dict["acc"]*100:.2f}%')

    return results_dict

def site_evaluation_class_level(epochs, site_name, args, model, dataloader, log_file, log_ten, metric, note='after_fed'):
    model.eval()
    with torch.no_grad():
        for imgs, labels, domain_labels, in dataloader:
            imgs = imgs.cuda()
            output = model(imgs)
            metric.update(output, labels)
    results_dict = metric.results()
    log_ten.add_scalar(f'{note}_{site_name}_loss', results_dict['loss'], epochs)
    log_ten.add_scalar(f'{note}_{site_name}_acc', results_dict['acc'], epochs)
    log_ten.add_scalar(f'{note}_{site_name}_class_acc', results_dict['class_level_acc'], epochs)
    log_file.info(f'{note} Round: {epochs:3d} | Epochs: {args.local_epochs*epochs:3d} | Domain: {site_name} | loss: {results_dict["loss"]:.4f} | Acc: {results_dict["acc"]*100:.2f}% | C Acc: {results_dict["class_level_acc"]*100:.2f}%')

    return results_dict

def site_only_evaluation(model, dataloader, metric):
    model.eval()
    with torch.no_grad():
        for imgs, labels, domain_labels, in dataloader:
            imgs = imgs.cuda()
            output = model(imgs)
            metric.update(output, labels)
    results_dict = metric.results()
    return results_dict

def GetFedModel(args, num_classes, domain_list,is_train=True):
    global_model_fe, global_model_cls = GetNetwork(args, args.num_classes, True)
    #global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}

        
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetwork(args, num_classes, is_train)
        #model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.Adam(model_dict_fe[domain_name].module.parameters(), lr=args.lr/10,weight_decay=args.weight_decay)                                              
        optimizer_dict_cls[domain_name] = optim.Adam(model_dict_cls[domain_name].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        total_epochs = args.local_epochs * args.comm
        if args.lr_policy == 'step':
            scheduler_dict_fe[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_fe[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_cls[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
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
            
    return global_model_fe, global_model_cls,model_dict_fe,model_dict_cls, optimizer_dict_fe,optimizer_dict_cls, scheduler_dict_fe,scheduler_dict_cls


def SaveCheckPoint(args, model, epochs, path, optimizer=None, schedule=None, note='best_val'):
    check_dict = {'args':args, 'epochs':epochs, 'model':model.state_dict(), 'note': note}
    if optimizer is not None:
        check_dict['optimizer'] = optimizer.state_dict()
    if schedule is not None:
        check_dict['shceduler'] = schedule.state_dict()
    if not os.path.isdir(path):
        os.makedirs(path)
        
    torch.save(check_dict, os.path.join(path, note+'.pt'))

def epoch_site_trainFADMix(epochs, site_name, model, optimizer,scheduler, dataloader, log_ten,metric):
    #0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
    model[0].train()
    model[1][0].train()
    model[1][1].train()
    model[1][2].train()
    model[2].train()
    model[3].train()
    model[4].train()
    model[5].train()
    for domain in range(3):
        if dataloader[domain]!=0:
            for i, (imgs, labels,domains) in enumerate(dataloader[domain]):
                #imgs, labels, domain_labels = data_list
                # print("imgs, labels,domains",imgs.shape, labels.shape,domains.shape)
                #print(labels)
                imgs = Variable(imgs.cuda())
                labels =  Variable(labels.cuda())
                labels = torch.tensor(labels, dtype=torch.long)
                domains =  Variable(domains.cuda())
                domains = torch.tensor(domains, dtype=torch.long)
                fcs = model[0].forward(imgs)
                domainfcs=model[4].forward(imgs)
                #标签分类器的损失
                predict_probs = model[1][domain].forward(fcs)
                #print(predict_probs)
                loss_label = nn.CrossEntropyLoss()(predict_probs, labels)
                #领域分类器的损失
                domain_predict_probs = model[5].forward(domainfcs)
                loss_domain = nn.CrossEntropyLoss()(domain_predict_probs, domains)
                #总损失
                loss=loss_label+loss_domain
                with OptimizerManager(
                        [optimizer[0],optimizer[1][domain],optimizer[4],optimizer[5]]):
                    loss.backward()
    scheduler[0].step()
    scheduler[1][domain].step()
    scheduler[4].step()
    scheduler[5].step()

def epoch_site_secondtrainFADMix(epochs, site_name, model, optimizer,scheduler, dataloader, log_ten,metric,num_classes,gen_input_size,alpha):
    #0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
    for domain in range(3):
        if dataloader[domain]!=0:
            for i, (imgs, labels, domains) in enumerate(dataloader[domain]):
                model[2].eval()
                model[3].eval()
                #imgs, labels, domain_labels = data_list
                imgs = Variable(imgs.cuda())
                labels =  Variable(labels.cuda())
                labels_hot=torch.zeros(labels.size(0), num_classes).cuda()
                labels_hot.scatter_(1, labels.view(-1, 1), 0.6)
                randomn = torch.rand(labels.size(0), gen_input_size).cuda()
                #domain_labels = domain_labels.cuda()
                fcs = model[0].forward(imgs)
                predict_probs= model[1][domain].forward(fcs)
                # optimzier.zero_grad()
                # output = model(imgs)
                loss = nn.CrossEntropyLoss()(predict_probs, labels)

                loss_enc=torch.mean(torch.pow(1 - model[3](labels_hot, fcs), 2))
                loss_cla = alpha * loss + (1 - alpha) * loss_enc
                with OptimizerManager(
                        [optimizer[0],optimizer[1][domain]]):
                    loss_cla.backward()
                scheduler[0].step()
                scheduler[1][domain].step()

                # training discriminator
                model[0].eval()
                model[3].train()
                optimizer[3].zero_grad()
                feature = model[0].forward(imgs)
                gen_feature = model[2](y=labels_hot,x=randomn)
                #print("feature,gen_feature",feature.shape,gen_feature.shape,labels_hot.shape)
                loss_discriminator = -torch.mean(torch.pow(model[3](labels_hot, gen_feature), 2) + torch.pow(1-model[3](labels_hot, feature),2))
                loss_discriminator.backward()
                optimizer[3].step()
                model[3].eval()

                # training distribution generator
                model[2].train()
                optimizer[2].zero_grad()
                gen_feature = model[2](y=labels_hot,x=randomn).detach()
                loss_gene = torch.mean(torch.pow(1-model[3](labels_hot, gen_feature), 2))
                loss_gene.backward()
                optimizer[2].step()
                model[2].eval()

def epoch_site_secondtrainFADMix2A(epochs, site_name, model, optimizer,scheduler, dataloader, log_ten,metric,num_classes,gen_input_size,alpha):
    #0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
    total=0
    mmdloss=0
    mmd = MMD_loss().cuda()
    for domain in range(3):
        if dataloader[domain]!=0:
            for i, (imgs, labels, domains) in enumerate(dataloader[domain]):
                total+=1
                model[2].eval()
                model[3].eval()
                #imgs, labels, domain_labels = data_list
                imgs = Variable(imgs.cuda())
                labels =  Variable(labels.cuda())
                labels = labels.to(torch.int64)
                labels_hot=torch.zeros(labels.size(0), num_classes).cuda()
                labels_hot.scatter_(1, labels.view(-1, 1), 0.6)
                randomn = torch.rand(labels.size(0), gen_input_size).cuda()
                #domain_labels = domain_labels.cuda()
                fcs = model[0].forward(imgs)
                predict_probs= model[1][domain].forward(fcs)
                # optimzier.zero_grad()
                # output = model(imgs)
                loss = nn.CrossEntropyLoss()(predict_probs, labels)

                loss_enc=torch.mean(torch.pow(1 - model[3](labels_hot, fcs), 2))
                loss_cla = alpha * loss + (1 - alpha) * loss_enc
                with OptimizerManager(
                        [optimizer[0],optimizer[1][domain]]):
                    loss_cla.backward()
                scheduler[0].step()
                scheduler[1][domain].step()

                # training discriminator
                model[0].eval()
                model[3].train()
                optimizer[3].zero_grad()
                feature = model[0].forward(imgs)
                gen_feature = model[2](y=labels_hot,x=randomn)
                #print("feature,gen_feature",feature.shape,gen_feature.shape,labels_hot.shape)
                loss_discriminator = -torch.mean(torch.pow(model[3](labels_hot, gen_feature), 2) + torch.pow(1-model[3](labels_hot, feature),2))
                loss_discriminator.backward()
                optimizer[3].step()
                model[3].eval()

                # training distribution generator
                model[2].train()
                optimizer[2].zero_grad()
                gen_feature = model[2](y=labels_hot,x=randomn).detach()
                loss_gene = torch.mean(torch.pow(1-model[3](labels_hot, gen_feature), 2))
                loss_gene.backward()
                optimizer[2].step()
                model[2].eval()    

                # gen_feature = model[2](y=labels_hot,x=randomn).detach()
                # feature = model[0].forward(imgs)
                # feature=feature.view(feature.size(0), -1)
                # # print("gen_feature,feature",gen_feature.shape,feature.shape)
                # # print(kkk)
                # mmdloss+=mmd(gen_feature, feature)
    # return mmdloss/total

def site_trainFADMix(comm_rounds, site_name, args, 
                  model,
                  optimizer,
                  scheduler,
                  dataloader, log_ten,metric,num_classes,gen_input_size,alpha):
    tbar1 = tqdm(range(args.local_epochs1))
    tbar2 = tqdm(range(args.local_epochs2))
    for local_epoch in tbar1:
        tbar1.set_description(f'{site_name}_train')
        epoch_site_trainFADMix(comm_rounds*args.local_epochs1 + local_epoch, site_name, 
                            model, optimizer,scheduler, dataloader, log_ten,metric)
    for local_epoch in tbar2:
        tbar2.set_description(f'{site_name}_secondtrain')
        epoch_site_secondtrainFADMix(comm_rounds*args.local_epochs2 + local_epoch, site_name, model, optimizer,scheduler, dataloader, log_ten,metric,num_classes,gen_input_size,alpha)

def site_trainFADMix2A(comm_rounds, site_name, args, 
                  model,
                  optimizer,
                  scheduler,
                  dataloader, log_ten,metric,num_classes,gen_input_size,alpha):
    tbar1 = tqdm(range(args.local_epochs1))
    tbar2 = tqdm(range(args.local_epochs2))
    for local_epoch in tbar1:
        tbar1.set_description(f'{site_name}_train')
        epoch_site_trainFADMix(comm_rounds*args.local_epochs1 + local_epoch, site_name, 
                            model, optimizer,scheduler, dataloader, log_ten,metric)
    for local_epoch in tbar2:
        tbar2.set_description(f'{site_name}_secondtrain')
        epoch_site_secondtrainFADMix2A(comm_rounds*args.local_epochs2 + local_epoch, site_name, model, optimizer,scheduler, dataloader, log_ten,metric,num_classes,gen_input_size,alpha)
    #     mmdloss=epoch_site_secondtrainFADMix2A(comm_rounds*args.local_epochs2 + local_epoch, site_name, model, optimizer,scheduler, dataloader, log_ten,metric,num_classes,gen_input_size,alpha)
    # return mmdloss


def GetFedModelFADMix(args, domain_list,is_train=True):
    #0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
    global_model = GetNetworkFADMix(args, True)
    model_dict={}
    optimizer_dict={}
    scheduler_dict={}

    for domain_name in domain_list:
        #0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
        model_dict[domain_name] = GetNetworkFADMix(args, is_train)
        optimizer_dict_fe = optim.Adam(model_dict[domain_name][0].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)                                              
        optimizer_dict_cls_domain0 = optim.Adam(model_dict[domain_name][1][0].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_cls_domain1 = optim.Adam(model_dict[domain_name][1][1].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_cls_domain2 = optim.Adam(model_dict[domain_name][1][2].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_domain_fe = optim.Adam(model_dict[domain_name][4].module.parameters(), lr=args.lr,weight_decay=args.weight_decay) 
        optimizer_dict_domain_cls = optim.Adam(model_dict[domain_name][5].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_ge = optim.Adam(model_dict[domain_name][2].module.parameters(), lr=0.0007,weight_decay=1e-5)
        optimizer_dict_dis = optim.Adam(model_dict[domain_name][3].module.parameters(), lr=0.0007,weight_decay=1e-5)
        optimizer_dict[domain_name]=[optimizer_dict_fe,[optimizer_dict_cls_domain0,optimizer_dict_cls_domain1,optimizer_dict_cls_domain2],optimizer_dict_ge,optimizer_dict_dis,optimizer_dict_domain_fe,optimizer_dict_domain_cls]
        total_epochs = (args.local_epochs1+args.local_epochs2) * args.comm
        if args.lr_policy == 'step':
            scheduler_dict_fe = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][0], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls_domain0 = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][1][0], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls_domain1 = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][1][1], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls_domain2 = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][1][2], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_domain_fe = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][4], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_domain_cls = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][5], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_ge = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][2], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_dis = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][3], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict[domain_name]=[scheduler_dict_fe,[scheduler_dict_cls_domain0,scheduler_dict_cls_domain1,scheduler_dict_cls_domain2],scheduler_dict_ge,scheduler_dict_dis,scheduler_dict_domain_fe,scheduler_dict_domain_cls]        
    return global_model,model_dict, optimizer_dict, scheduler_dict

def GetFedModelFADMixPACS(args, domain_list,is_train=True):
    #0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
    global_model = GetNetworkFADMixPACS(args, True)
    model_dict={}
    optimizer_dict={}
    scheduler_dict={}

    for domain_name in domain_list:
        #0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域分类器
        model_dict[domain_name] = GetNetworkFADMixPACS(args, is_train)
        optimizer_dict_fe = optim.Adam(model_dict[domain_name][0].parameters(), lr=args.lr,weight_decay=args.weight_decay)                                              
        optimizer_dict_cls_domain0 = optim.Adam(model_dict[domain_name][1][0].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_cls_domain1 = optim.Adam(model_dict[domain_name][1][1].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_cls_domain2 = optim.Adam(model_dict[domain_name][1][2].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_domain_fe = optim.Adam(model_dict[domain_name][4].parameters(), lr=args.lr,weight_decay=args.weight_decay) 
        optimizer_dict_domain_cls = optim.Adam(model_dict[domain_name][5].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_ge = optim.Adam(model_dict[domain_name][2].module.parameters(), lr=0.0007,weight_decay=1e-5)
        optimizer_dict_dis = optim.Adam(model_dict[domain_name][3].module.parameters(), lr=0.0007,weight_decay=1e-5)
        optimizer_dict[domain_name]=[optimizer_dict_fe,[optimizer_dict_cls_domain0,optimizer_dict_cls_domain1,optimizer_dict_cls_domain2],optimizer_dict_ge,optimizer_dict_dis,optimizer_dict_domain_fe,optimizer_dict_domain_cls]
        total_epochs = (args.local_epochs1+args.local_epochs2) * args.comm
        if args.lr_policy == 'step':
            scheduler_dict_fe = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][0], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls_domain0 = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][1][0], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls_domain1 = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][1][1], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls_domain2 = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][1][2], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_domain_fe = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][4], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_domain_cls = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][5], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_ge = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][2], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_dis = torch.optim.lr_scheduler.StepLR(optimizer_dict[domain_name][3], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict[domain_name]=[scheduler_dict_fe,[scheduler_dict_cls_domain0,scheduler_dict_cls_domain1,scheduler_dict_cls_domain2],scheduler_dict_ge,scheduler_dict_dis,scheduler_dict_domain_fe,scheduler_dict_domain_cls]        
    return global_model,model_dict, optimizer_dict, scheduler_dict