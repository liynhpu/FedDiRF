from utils.dp import Clip
import torch
import torch.nn as nn
import torch.utils.data as Data
import torchvision
from math import sqrt
import numpy as np
import os, queue, random, time
import matplotlib.pyplot as plt
import json
from torch.utils.data import Dataset
from torchvision import transforms
import torch.optim as optim
import math
import os
import torch.autograd as autograd
#from network.get_network import *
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
def GetFedModelKAT(args, num_classes, domain_list,is_train=True):
    global_model_fe, global_model_cls = GetNetworkKAT(args, args.num_classes, True)
    optimizer_global_fe = optim.Adam(global_model_fe.module.parameters(), lr=args.lr/10,weight_decay=args.weight_decay)                                              
    optimizer_global_cls = optim.Adam(global_model_cls.module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
    #global_model = global_model.cuda()
    model_dict_fe = {}
    model_dict_cls = {}
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name] = GetNetworkKAT(args, num_classes, is_train)
        #model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.Adam(model_dict_fe[domain_name].module.parameters(), lr=args.lr/10,weight_decay=args.weight_decay)                                              
        optimizer_dict_cls[domain_name] = optim.Adam(model_dict_cls[domain_name].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        # optimizer_dict_fe[domain_name] = optim.SGD(model_dict_fe[domain_name].module.parameters(), lr=args.lr,momentum=0.9,weight_decay=args.weight_decay)                                              
        # optimizer_dict_cls[domain_name] = optim.SGD(model_dict_cls[domain_name].module.parameters(), lr=args.lr,momentum=0.9,weight_decay=args.weight_decay)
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
            
    return global_model_fe, global_model_cls,optimizer_global_fe,optimizer_global_cls,model_dict_fe,model_dict_cls, optimizer_dict_fe,optimizer_dict_cls, scheduler_dict_fe,scheduler_dict_cls

def zerosgrad(Layers_shape):
    zerograd = []
    for i in range(len(Layers_shape)):
        zerograd.append(torch.zeros(Layers_shape[i]))
    return zerograd
def Addnoise(Tensor, Clipbound):
    z = 0.5
    device = 'cuda:0'
    Clipbound = Clipbound.to(device)
    if len(Clipbound) == 1:
        for i in range(len(Tensor)):
            Tensor[i] = Tensor[i] + z * Clipbound[0] * torch.randn(Tensor[i].shape,device=device)
    if len(Clipbound) > 1:
        for i in range(len(Tensor)):
            Tensor[i] = Tensor[i] + z * Clipbound[i] * torch.randn(Tensor[i].shape)
    return Tensor
def site_train_iir1_dp(site_name, args, model_fe,model_cls, dataloader,ClipBound):
    grad_sum = tuple(torch.zeros_like(g) for g in list(model_cls.parameters()))
    total_batch=0
    for i, (imgs, labels) in enumerate(dataloader):
        imgs = Variable(imgs.cuda())
        labels =  Variable(labels.cuda())
        fcs = model_fe.forward(imgs)
        predict_probs = model_cls.forward(fcs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        grad_batch = autograd.grad(loss, model_cls.parameters(), create_graph=False)
        grad_sum = [g1 + g2 for g1, g2 in zip(grad_sum, grad_batch)]
        total_batch += 1
    grad_mean_new = [grad / total_batch for grad in grad_sum]
    grads_ = Clip(grad_mean_new, ClipBound)[0]
    grads_noise =Addnoise(grads_,ClipBound)
    return tuple(grads_noise)

def site_train_iir2_dp(comm_rounds, grad_mean,site_name, args, model_fe,model_cls, optimizer_fe, 
optimizer_cls,dataloader, log_ten, metric,ClipBound_fe,ClipBound_cls):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        model_fe.train()
        model_cls.train()
        for i, (imgs, labels) in enumerate(dataloader):
            imgs = Variable(imgs.cuda())
            labels =  Variable(labels.cuda())
            # optimizer_fe.zero_grad()
            # optimizer_cls.zero_grad()
            fcs = model_fe.forward(imgs)
            predict_probs = model_cls.forward(fcs)
            loss_erm = nn.CrossEntropyLoss()(predict_probs, labels)
            grad_client = autograd.grad(loss_erm, model_cls.parameters(), create_graph=True)
            penalty_value = 0
            for g_client, g_m in zip(grad_client,grad_mean):
                penalty_value += (g_client - g_m).pow(2).sum()
            loss = loss_erm + args.penalty_weight * penalty_value
            loss.backward(retain_graph=True)
            optimizer_fe.step()
            optimizer_cls.step()
            optimizer_fe.zero_grad()
            optimizer_cls.zero_grad()
    grads_sample_fe=[]
    grads_sample_cls=[]
    for params in model_fe.parameters():
        grads_sample_fe.append(params.grad.data)
    for params in model_cls.parameters():
        grads_sample_cls.append(params.grad.data)
    grads_sample_fe = Clip(grads_sample_fe, ClipBound_fe)[0]
    grads_sample_cls = Clip(grads_sample_cls, ClipBound_cls)[0]
    grads_noise_fe =Addnoise(grads_sample_fe,ClipBound_fe)
    grads_noise_cls =Addnoise(grads_sample_cls,ClipBound_cls)
    return grads_noise_fe,grads_noise_cls


def site_train(comm_rounds, site_name, args, model_fe,model_cls, optimizer_fe, 
optimizer_cls,scheduler_fe, scheduler_cls,dataloader, log_ten, metric):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        tbar.set_description(f'{site_name}_train')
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
        scheduler_fe.step()
        scheduler_cls.step()

    grad_fe=[p.grad.data for p in model_fe.module.parameters()]
    grad_cls=[p.grad.data for p in model_cls.module.parameters()]
    return grad_fe,grad_cls