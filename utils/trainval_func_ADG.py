import os
from network.get_network import GetNetwork,GetNetworkADG
import torch
from configs.default import *
import torch.nn.functional as F
from tqdm import tqdm
import random
from torch import optim
from easydl import *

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

def epoch_site_trainADG(epochs, site_name, model, optimizer,scheduler, dataloader, log_ten,metric):
    model[0].train()
    model[1].train()
    model[2].train()
    model[3].train()
    for i, (imgs, labels) in enumerate(dataloader):
        #imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels =  Variable(labels.cuda())
        #domain_labels = domain_labels.cuda()
        fcs = model[0].forward(imgs)
        predict_probs = model[1].forward(fcs)
        # optimzier.zero_grad()
        # output = model(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        with OptimizerManager(
                [optimizer[0],optimizer[1]]):
            loss.backward()
        # loss.backward()
        # optimzier.step()
        log_ten.add_scalar(f'{site_name}_train_loss', loss.item(), epochs*len(dataloader)+i)
        metric.update(predict_probs, labels)
    log_ten.add_scalar(f'{site_name}_train_acc', metric.results()['acc'], epochs)
    scheduler[0].step()
    scheduler[1].step()

def epoch_site_secondtrainADG(epochs, site_name, model, optimizer,scheduler, dataloader, log_ten,metric,num_classes,gen_input_size,alpha):
    for i, (imgs, labels) in enumerate(dataloader):
        model[2].eval()
        model[3].eval()
        #imgs, labels, domain_labels = data_list
        imgs = Variable(imgs.cuda())
        labels =  Variable(labels.cuda())
        labels_hot=torch.zeros(labels.size(0), num_classes)
        labels_hot.scatter_(1, y_true.view(-1, 1), 0.6)
        randomn = torch.rand(y_true.size(0), gen_input_size).to(self.device)
        #domain_labels = domain_labels.cuda()
        fcs = model[0].forward(imgs)
        predict_probs = model[1].forward(fcs)
        # optimzier.zero_grad()
        # output = model(imgs)
        loss = nn.CrossEntropyLoss()(predict_probs, labels)
        loss_enc=torch.mean(torch.pow(1 - model[3](labels_hot, fcs), 2))
        loss_cla = alpha * loss + (1 - alpha) * loss_enc
        with OptimizerManager(
                [optimizer[0],optimizer[1]]):
            loss_cla.backward()
        # loss.backward()
        # optimzier.step()
        # log_ten.add_scalar(f'{site_name}_train_loss', loss.item(), epochs*len(dataloader)+i)
        # metric.update(predict_probs, labels)
        #log_ten.add_scalar(f'{site_name}_train_acc', metric.results()['acc'], epochs)
        scheduler[0].step()
        scheduler[1].step()

        # training discriminator
        model[0].eval()
        model[3].train()
        optimizer[3].zero_grad()
        feature = model[0].forward(imgs).detach()
        gen_feature = model[2](y=labels_hot,x=randomn).detach()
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
    
    
def site_trainADG(comm_rounds, site_name, args, model,optimizer,scheduler,dataloader, log_ten,metric,num_classes,gen_input_size,alpha):
    tbar = tqdm(range(args.local_epochs))
    for local_epoch in tbar:
        tbar.set_description(f'{site_name}_train')
        epoch_site_trainADG(comm_rounds*args.local_epochs + local_epoch, site_name, model, optimizer,scheduler, dataloader, log_ten,metric)
    for local_epoch in tbar:
        tbar.set_description(f'{site_name}_secondtrain')
        epoch_site_secondtrainADG(comm_rounds*args.local_epochs + local_epoch, site_name, model, optimizer,scheduler, dataloader, log_ten,metric,num_classes,gen_input_size,alpha)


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

def GetFedModelADG(args, num_classes, domain_list,is_train=True):
    global_model_fe, global_model_cls,global_model_ge = GetNetworkADG(args, args.num_classes, True)
    global_model=[]
    global_model.append(global_model_fe)
    global_model.append(global_model_cls)
    global_model.append(global_model_ge)
    #global_model = global_model.cuda()
    model_dict=[]
    model_dict_fe = {}
    model_dict_cls = {}
    model_dict_ge={}
    model_dict_dis={}
    optimizer_dict=[]
    optimizer_dict_fe = {}
    optimizer_dict_cls = {}
    optimizer_dict_ge = {}
    optimizer_dict_dis = {}
    scheduler_dict=[]
    scheduler_dict_fe = {}
    scheduler_dict_cls = {}
    scheduler_dict_ge = {}
    scheduler_dict_dis = {}

        
    for domain_name in domain_list:
        model_dict_fe[domain_name], model_dict_cls[domain_name],model_dict_ge[domain_name],model_dict_dis[domain_name] = GetNetworkADG(args, num_classes, is_train)
        model_dict.append(model_dict_fe)
        model_dict.append(model_dict_cls)
        model_dict.append(model_dict_ge)
        model_dict.append(model_dict_dis)
        #model_dict[domain_name] = model_dict[domain_name].cuda()
        optimizer_dict_fe[domain_name] = optim.Adam(model_dict_fe[domain_name].module.parameters(), lr=args.lr/10,weight_decay=args.weight_decay)                                              
        optimizer_dict_cls[domain_name] = optim.Adam(model_dict_cls[domain_name].module.parameters(), lr=args.lr,weight_decay=args.weight_decay)
        optimizer_dict_ge[domain_name] = optim.Adam(model_dict_ge[domain_name].module.parameters(), lr=0.0007,weight_decay=1e-5)
        optimizer_dict_dis[domain_name] = optim.Adam(model_dict_dis[domain_name].module.parameters(), lr=0.0007,weight_decay=1e-5)
        optimizer_dict.append(optimizer_dict_fe)
        optimizer_dict.append(optimizer_dict_cls)
        optimizer_dict.append(optimizer_dict_ge)
        optimizer_dict.append(optimizer_dict_dis)
        total_epochs = args.local_epochs * args.comm
        if args.lr_policy == 'step':
            scheduler_dict_fe[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_fe[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_cls[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_cls[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_ge[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_ge[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict_dis[domain_name] = torch.optim.lr_scheduler.StepLR(optimizer_dict_dis[domain_name], step_size=int(total_epochs *0.8), gamma=0.1)
            scheduler_dict.append(scheduler_dict_fe)
            scheduler_dict.append(scheduler_dict_cls)
            scheduler_dict.append(scheduler_dict_ge)
            scheduler_dict.append(scheduler_dict_dis)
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
            
    return global_model,model_dict, optimizer_dict, scheduler_dict

def SaveCheckPoint(args, model, epochs, path, optimizer=None, schedule=None, note='best_val'):
    check_dict = {'args':args, 'epochs':epochs, 'model':model.state_dict(), 'note': note}
    if optimizer is not None:
        check_dict['optimizer'] = optimizer.state_dict()
    if schedule is not None:
        check_dict['shceduler'] = schedule.state_dict()
    if not os.path.isdir(path):
        os.makedirs(path)
        
    torch.save(check_dict, os.path.join(path, note+'.pt'))
    

