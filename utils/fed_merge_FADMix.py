from utils.trainval_func import ParamDict
import torch
def UpdateWeightGa1(weight_dict,mmdLoss,step_size):
    mmdLoss=torch.tensor(mmdLoss)
    step_size = 1./3. * step_size
    mmdLossMax=torch.max(torch.tensor(mmdLoss))
    for i, site_name in enumerate(weight_dict.keys()):
        norm_gap_list=mmdLoss[i]/mmdLossMax
        weight_dict[site_name] +=norm_gap_list * step_size
    new_total_weight = 0.0
    for key_name in weight_dict.keys():
        weight_dict[key_name] = torch.clip(weight_dict[key_name], 0.0, 1.0)
        new_total_weight += weight_dict[key_name]
    
    for key_name in weight_dict.keys():
        weight_dict[key_name] /= new_total_weight

    return weight_dict
def UpdateWeightGa(weight_dict,mmdLoss,step_size=0.1):
    mmdLoss=torch.tensor(mmdLoss)
    step_size = 1./3. * step_size
    mmdLossMax=torch.max(torch.tensor(mmdLoss))
    for i, site_name in enumerate(weight_dict.keys()):
        norm_gap_list=mmdLoss[i]/mmdLossMax
        weight_dict[site_name] +=norm_gap_list * step_size
    new_total_weight = 0.0
    for key_name in weight_dict.keys():
        weight_dict[key_name] = torch.clip(weight_dict[key_name], 0.0, 1.0)
        new_total_weight += weight_dict[key_name]
    
    for key_name in weight_dict.keys():
        weight_dict[key_name] /= new_total_weight

    return weight_dict
def Cal_Weight_Dict(dataloader_dict, site_list):
    #weight_dict = {'s0':0,'s1':0,'s2':0}
    weight_dict = {}
    weight_dict_cls_domain = {
        's0': [0,0,0],
        's1': [0,0,0],
        's2': [0,0,0]
    }
    #每个域的总数量
    domain_total=[0,0,0]
    #所有client的总数量
    total=0
    for site_name in site_list:
        #记录下每个client的总数量
        weight_dict[site_name]=0
        for i in range(3):
             if(dataloader_dict[site_name][i]!=0):
                lenD=len(dataloader_dict[site_name])
                total=total+lenD
                #print(lenD,total)
                weight_dict[site_name]=weight_dict[site_name]+lenD
                #记录每个client每个域的数量
                weight_dict_cls_domain[site_name][i]=lenD
                domain_total[i]=domain_total[i]+lenD
    ##print("weight_dict,total",weight_dict,total,weight_dict_cls_domain)
    for site_name in site_list:
        weight_dict[site_name] = weight_dict[site_name] / total
        for i in range(3):
            if(dataloader_dict[site_name][i]!=0):
                weight_dict_cls_domain[site_name][i]=weight_dict_cls_domain[site_name][i] / domain_total[i]
    return weight_dict, weight_dict_cls_domain
    
def Dict_weight(dict_in, weight_in):
    for k,v in dict_in.items():
        dict_in[k] = weight_in*v
    return dict_in
def Dict_Add(dict1, dict2):
    for k,v in dict1.items():
        dict1[k] = v + dict2[k]
    return dict1
#0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域特征提取器 5 领域分类器
def FedUpdateFADMix(model_dict,global_model):
    global_model_fe_parameters = global_model[0].state_dict()
    global_model_cls_domain0_parameters = global_model[1][0].state_dict()
    global_model_cls_domain1_parameters = global_model[1][1].state_dict()
    global_model_cls_domain2_parameters = global_model[1][2].state_dict()
    global_model_ge_parameters = global_model[2].state_dict()
    global_model_domain_fe_parameters = global_model[4].state_dict()
    global_model_domain_cls_parameters = global_model[5].state_dict()

    for site_name in model_dict.keys():
        model_dict[site_name][0].load_state_dict(global_model_fe_parameters)
        model_dict[site_name][1][0].load_state_dict(global_model_cls_domain0_parameters)
        model_dict[site_name][1][1].load_state_dict(global_model_cls_domain1_parameters)
        model_dict[site_name][1][2].load_state_dict(global_model_cls_domain2_parameters)
        model_dict[site_name][2].load_state_dict(global_model_ge_parameters)
        model_dict[site_name][4].load_state_dict(global_model_domain_fe_parameters)
        model_dict[site_name][5].load_state_dict(global_model_domain_cls_parameters)
    return None

def FedAvgFADMix(model_dict,weight_dict,weight_dict_cls_domain, global_model=None):
    new_model_dict_fe = None
    new_model_dict_cls_domain0 = None
    new_model_dict_cls_domain1 = None
    new_model_dict_cls_domain2 = None
    new_model_dict_domain_fe = None
    new_model_dict_domain_cls = None
    new_model_dict_gen = None
    for model_name in weight_dict.keys():
        model_fe = model_dict[model_name][0]
        model_cls_domain0 = model_dict[model_name][1][0]
        model_cls_domain1 = model_dict[model_name][1][1]
        model_cls_domain2 = model_dict[model_name][1][2]
        model_gen=model_dict[model_name][2]
        model_domain_fe = model_dict[model_name][4]
        model_domain_cls = model_dict[model_name][5]
        model_state_dict_fe = model_fe.state_dict()
        model_state_dict_cls_domain0 = model_cls_domain0.state_dict()
        model_state_dict_cls_domain1 = model_cls_domain1.state_dict()
        model_state_dict_cls_domain2 = model_cls_domain2.state_dict()
        model_state_dict_domain_fe = model_domain_fe.state_dict()
        model_state_dict_domain_cls = model_domain_cls.state_dict()
        model_state_dict_gen=model_gen.state_dict()
        if new_model_dict_fe is None:
            new_model_dict_fe = Dict_weight(model_state_dict_fe, weight_dict[model_name])
        else:
            new_model_dict_fe = Dict_Add(new_model_dict_fe, Dict_weight(model_state_dict_fe, weight_dict[model_name]))
        if new_model_dict_cls_domain0 is None:
            new_model_dict_cls_domain0 = Dict_weight(model_state_dict_cls_domain0, weight_dict_cls_domain[model_name][0])
        else:
            new_model_dict_cls_domain0 = Dict_Add(new_model_dict_cls_domain0, Dict_weight(model_state_dict_cls_domain0, weight_dict_cls_domain[model_name][0]))
        if new_model_dict_cls_domain1 is None:
            new_model_dict_cls_domain1 = Dict_weight(model_state_dict_cls_domain1, weight_dict_cls_domain[model_name][1])
        else:
            new_model_dict_cls_domain1 = Dict_Add(new_model_dict_cls_domain1, Dict_weight(model_state_dict_cls_domain1, weight_dict_cls_domain[model_name][1]))
        if new_model_dict_cls_domain2 is None:
            new_model_dict_cls_domain2 = Dict_weight(model_state_dict_cls_domain2, weight_dict_cls_domain[model_name][2])
        else:
            new_model_dict_cls_domain2 = Dict_Add(new_model_dict_cls_domain2, Dict_weight(model_state_dict_cls_domain2, weight_dict_cls_domain[model_name][2]))
        if new_model_dict_gen is None:
            new_model_dict_gen = Dict_weight(model_state_dict_gen, weight_dict[model_name])
        else:
            new_model_dict_gen = Dict_Add(new_model_dict_gen, Dict_weight(model_state_dict_gen, weight_dict[model_name]))
        if new_model_dict_domain_cls is None:
            new_model_dict_domain_cls = Dict_weight(model_state_dict_domain_cls, weight_dict[model_name])
        else:
            new_model_dict_domain_cls = Dict_Add(new_model_dict_domain_cls, Dict_weight(model_state_dict_domain_cls, weight_dict[model_name]))
        if new_model_dict_domain_fe is None:
            new_model_dict_domain_fe = Dict_weight(model_state_dict_domain_fe, weight_dict[model_name])
        else:
            new_model_dict_domain_fe = Dict_Add(new_model_dict_domain_fe, Dict_weight(model_state_dict_domain_fe, weight_dict[model_name]))
    if global_model is None:
        global_model=[]
        global_model.append(new_model_dict_fe)
        new_model_dict_cls=[]
        new_model_dict_cls.append(new_model_dict_cls_domain0)
        new_model_dict_cls.append(new_model_dict_cls_domain1)
        new_model_dict_cls.append(new_model_dict_cls_domain2)
        global_model.append(new_model_dict_cls)
        global_model.append(new_model_dict_gen)
        global_model.append(0)
        global_model.append(new_model_dict_domain_fe)
        global_model.append(new_model_dict_domain_cls)
        return global_model
    else:
        global_model[0].load_state_dict(new_model_dict_fe)
        global_model[1][0].load_state_dict(new_model_dict_cls_domain0)
        global_model[1][1].load_state_dict(new_model_dict_cls_domain1)
        global_model[1][2].load_state_dict(new_model_dict_cls_domain2)
        global_model[2].load_state_dict(new_model_dict_gen)
        global_model[4].load_state_dict(new_model_dict_domain_fe)
        global_model[5].load_state_dict(new_model_dict_domain_cls)
        return global_model

def FedAvgFADMix2A(model_dict,weight_dict,weight_dict_cls_domain, weight_dict_ga,global_model=None):
    new_model_dict_fe = None
    new_model_dict_cls_domain0 = None
    new_model_dict_cls_domain1 = None
    new_model_dict_cls_domain2 = None
    new_model_dict_domain_fe = None
    new_model_dict_domain_cls = None
    new_model_dict_gen = None
    for model_name in weight_dict.keys():
        model_fe = model_dict[model_name][0]
        model_cls_domain0 = model_dict[model_name][1][0]
        model_cls_domain1 = model_dict[model_name][1][1]
        model_cls_domain2 = model_dict[model_name][1][2]
        model_gen=model_dict[model_name][2]
        model_domain_fe = model_dict[model_name][4]
        model_domain_cls = model_dict[model_name][5]
        model_state_dict_fe = model_fe.state_dict()
        model_state_dict_cls_domain0 = model_cls_domain0.state_dict()
        model_state_dict_cls_domain1 = model_cls_domain1.state_dict()
        model_state_dict_cls_domain2 = model_cls_domain2.state_dict()
        model_state_dict_domain_fe = model_domain_fe.state_dict()
        model_state_dict_domain_cls = model_domain_cls.state_dict()
        model_state_dict_gen=model_gen.state_dict()
        if new_model_dict_fe is None:
            new_model_dict_fe = Dict_weight(model_state_dict_fe, weight_dict_ga[model_name])
        else:
            new_model_dict_fe = Dict_Add(new_model_dict_fe, Dict_weight(model_state_dict_fe, weight_dict_ga[model_name]))
        if new_model_dict_cls_domain0 is None:
            new_model_dict_cls_domain0 = Dict_weight(model_state_dict_cls_domain0, weight_dict_cls_domain[model_name][0])
        else:
            new_model_dict_cls_domain0 = Dict_Add(new_model_dict_cls_domain0, Dict_weight(model_state_dict_cls_domain0, weight_dict_cls_domain[model_name][0]))
        if new_model_dict_cls_domain1 is None:
            new_model_dict_cls_domain1 = Dict_weight(model_state_dict_cls_domain1, weight_dict_cls_domain[model_name][1])
        else:
            new_model_dict_cls_domain1 = Dict_Add(new_model_dict_cls_domain1, Dict_weight(model_state_dict_cls_domain1, weight_dict_cls_domain[model_name][1]))
        if new_model_dict_cls_domain2 is None:
            new_model_dict_cls_domain2 = Dict_weight(model_state_dict_cls_domain2, weight_dict_cls_domain[model_name][2])
        else:
            new_model_dict_cls_domain2 = Dict_Add(new_model_dict_cls_domain2, Dict_weight(model_state_dict_cls_domain2, weight_dict_cls_domain[model_name][2]))
        if new_model_dict_gen is None:
            new_model_dict_gen = Dict_weight(model_state_dict_gen, weight_dict_ga[model_name])
        else:
            new_model_dict_gen = Dict_Add(new_model_dict_gen, Dict_weight(model_state_dict_gen, weight_dict_ga[model_name]))
        if new_model_dict_domain_cls is None:
            new_model_dict_domain_cls = Dict_weight(model_state_dict_domain_cls, weight_dict[model_name])
        else:
            new_model_dict_domain_cls = Dict_Add(new_model_dict_domain_cls, Dict_weight(model_state_dict_domain_cls, weight_dict[model_name]))
        if new_model_dict_domain_fe is None:
            new_model_dict_domain_fe = Dict_weight(model_state_dict_domain_fe, weight_dict[model_name])
        else:
            new_model_dict_domain_fe = Dict_Add(new_model_dict_domain_fe, Dict_weight(model_state_dict_domain_fe, weight_dict[model_name]))
    if global_model is None:
        global_model=[]
        global_model.append(new_model_dict_fe)
        new_model_dict_cls=[]
        new_model_dict_cls.append(new_model_dict_cls_domain0)
        new_model_dict_cls.append(new_model_dict_cls_domain1)
        new_model_dict_cls.append(new_model_dict_cls_domain2)
        global_model.append(new_model_dict_cls)
        global_model.append(new_model_dict_gen)
        global_model.append(0)
        global_model.append(new_model_dict_domain_fe)
        global_model.append(new_model_dict_domain_cls)
        return global_model
    else:
        global_model[0].load_state_dict(new_model_dict_fe)
        global_model[1][0].load_state_dict(new_model_dict_cls_domain0)
        global_model[1][1].load_state_dict(new_model_dict_cls_domain1)
        global_model[1][2].load_state_dict(new_model_dict_cls_domain2)
        global_model[2].load_state_dict(new_model_dict_gen)
        global_model[4].load_state_dict(new_model_dict_domain_fe)
        global_model[5].load_state_dict(new_model_dict_domain_cls)
        return global_model
