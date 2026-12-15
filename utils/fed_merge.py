from utils.trainval_func import ParamDict
import torch
import torch.autograd as autograd
def Cal_Weight_Dict(dataset_dict, site_list):
    weight_dict = {}
    total_len = 0
    for site_name in site_list:
        total_len += len(dataset_dict[site_name])
    for site_name in site_list:
        site_len = len(dataset_dict[site_name])
        weight_dict[site_name] = site_len/total_len
    return weight_dict
def Dict_weight(dict_in, weight_in):
    for k,v in dict_in.items():
        dict_in[k] = weight_in*v
    return dict_in

def Dict_weight_FedMA(dict_in):
    sum_delta=dict_in
    sign_delta = dict_in.sign()
    return sum_delta,sign_delta
    
def Dict_Add(dict1, dict2):
    for k,v in dict1.items():
        dict1[k] = v + dict2[k]
    return dict1

def Dict_Add_FedMA(sum_delta,sign_delta,new_sum_delta,new_sign_delta):
    sum_delta=sum_delta+new_sum_delta
    sign_delta=sign_delta+new_sign_delta
    return sum_delta,sign_delta

def Dict_Minus(dict1, dict2):
    for k,v in dict1.items():
        dict1[k] = v - dict2[k]
    return dict1

def FedAvg(model_dict_fe,model_dict_cls, weight_dict, global_model_fe=None,global_model_cls=None):
    new_model_dict_fe = None
    new_model_dict_cls = None
    for model_name in weight_dict.keys():
        model_fe = model_dict_fe[model_name]
        model_cls = model_dict_cls[model_name]
        model_state_dict_fe = model_fe.state_dict()
        model_state_dict_cls = model_cls.state_dict()
        if new_model_dict_fe is None:
            new_model_dict_fe = Dict_weight(model_state_dict_fe, weight_dict[model_name])
        else:
            new_model_dict_fe = Dict_Add(new_model_dict_fe, Dict_weight(model_state_dict_fe, weight_dict[model_name]))
        if new_model_dict_cls is None:
            new_model_dict_cls = Dict_weight(model_state_dict_cls, weight_dict[model_name])
        else:
            new_model_dict_cls = Dict_Add(new_model_dict_cls, Dict_weight(model_state_dict_cls, weight_dict[model_name]))
    
    if global_model_fe is None:
        return new_model_dict_fe,new_model_dict_cls
    else:
        global_model_fe.load_state_dict(new_model_dict_fe)
        global_model_cls.load_state_dict(new_model_dict_cls)
        return new_model_dict_fe,new_model_dict_cls

def FedAvgGrad(ema,grad_mean,grad):
    num_tuples = len(grad)
    tuple_length = len(grad[0])  # 假设所有元组长度相同

    # 初始化一个列表来存储每个位置的总和
    sum_positions = [0] * tuple_length

    # 遍历每个元组，累加每个位置的元素
    for tup in grad:
        for i in range(tuple_length):
            sum_positions[i] += tup[i]

    # 计算每个位置的平均值并转换为元组返回
    grad_mean_new = tuple(sum_pos / num_tuples for sum_pos in sum_positions)
    return tuple(ema * g1 + (1 - ema) * g2 
                     for g1, g2 in zip(grad_mean, grad_mean_new))


def FedAvgMaml(model_dict_cls, weight_dict, global_model_cls=None):
    new_model_dict_cls = None
    for model_name in weight_dict.keys():
        model_cls = model_dict_cls[model_name]
        model_state_dict_cls = model_cls.state_dict()
        if new_model_dict_cls is None:
            new_model_dict_cls = Dict_weight(model_state_dict_cls, weight_dict[model_name])
        else:
            new_model_dict_cls = Dict_Add(new_model_dict_cls, Dict_weight(model_state_dict_cls, weight_dict[model_name]))
    
    if new_model_dict_cls is None:
        return new_model_dict_cls
    else:
        global_model_cls.load_state_dict(new_model_dict_cls)
        return new_model_dict_cls

def FedAvgMeta(solns, weight_dict, global_model_cls,outer_lr):
    grads=[]
    for i in range(len(solns['s0'])):
        grad_sum = torch.zeros_like(solns['s0'][i])
        for model_name in weight_dict.keys():
            grad_sum += solns[model_name][i]*weight_dict[model_name]
        grads.append(grad_sum)
    for p, g in zip(global_model_cls.parameters(), grads):
        p.data.add_(g.data, alpha=-outer_lr)

def FedGMA(model_dict_fe,model_dict_cls, weight_dict, global_model_fe=None,global_model_cls=None):
    fe_last_weights = ParamDict(global_model_fe.state_dict())
    cls_last_weights = ParamDict(global_model_cls.state_dict())
    fe_sum_delta=None
    fe_sign_delta = ParamDict()
    cls_sign_delta = ParamDict()
    fe_delta = []
    cls_delta=[]
    for model_name in weight_dict.keys():
        model_fe = model_dict_fe[model_name]
        model_cls = model_dict_cls[model_name]
        model_state_dict_fe = model_fe.state_dict()
        model_state_dict_cls = model_cls.state_dict()
        fe_local_weights = ParamDict(model_state_dict_fe)
        cls_local_weights = ParamDict(model_state_dict_cls)
        fe_delta=weight_dict[model_name] * (fe_local_weights - fe_last_weights)
        cls_delta=weight_dict[model_name] * (cls_local_weights - cls_last_weights)
        if fe_sum_delta is None:
            fe_sum_delta,fe_sign_delta = Dict_weight_FedMA(fe_delta)
            cls_sum_delta,cls_sign_delta = Dict_weight_FedMA(cls_delta)
        else:
            new_fe_sum_delta,new_fe_sign_delta=Dict_weight_FedMA(fe_delta)
            fe_sum_delta,fe_sign_delta = Dict_Add_FedMA(fe_sum_delta,fe_sign_delta,new_fe_sum_delta,new_fe_sign_delta)
            new_cls_sum_delta,new_cls_sign_delta = Dict_weight_FedMA(cls_delta)
            cls_sum_delta,cls_sign_delta = Dict_Add_FedMA(cls_sum_delta,cls_sign_delta,new_cls_sum_delta,new_cls_sign_delta)
    fe_sign_delta /= 3
    fe_abs_sign_delta = fe_sign_delta.abs()
    fe_mask = fe_abs_sign_delta.ge(1)
    fe_final_mask = fe_mask + (0-fe_mask) * fe_abs_sign_delta
    fe_averaged_weights = fe_last_weights + 1 * fe_final_mask * fe_sum_delta 

    cls_sign_delta /= 3
    cls_abs_sign_delta = cls_sign_delta.abs()
    cls_mask = cls_abs_sign_delta.ge(1)
    cls_final_mask = cls_mask + (0-cls_mask) * cls_abs_sign_delta
    cls_averaged_weights = cls_last_weights + 1 * cls_final_mask * cls_sum_delta 

    #print(fe_averaged_weights,cls_averaged_weights)

    global_model_fe.load_state_dict(fe_averaged_weights)
    global_model_cls.load_state_dict(cls_averaged_weights)
    return global_model_fe,global_model_cls

def FedAvgADG(model_dict,weight_dict, global_model=None):
    new_model_dict_fe = None
    new_model_dict_cls = None
    new_model_dict_gen = None
    new_model_dict_genARPL = None
    for model_name in weight_dict.keys():
        model_fe = model_dict[model_name][0]
        model_cls = model_dict[model_name][1]
        model_gen=model_dict[model_name][2]
        model_state_dict_fe = model_fe.state_dict()
        model_state_dict_cls = model_cls.state_dict()
        model_state_dict_gen=model_gen.state_dict()
        if new_model_dict_fe is None:
            new_model_dict_fe = Dict_weight(model_state_dict_fe, weight_dict[model_name])
        else:
            new_model_dict_fe = Dict_Add(new_model_dict_fe, Dict_weight(model_state_dict_fe, weight_dict[model_name]))
        if new_model_dict_cls is None:
            new_model_dict_cls = Dict_weight(model_state_dict_cls, weight_dict[model_name])
        else:
            new_model_dict_cls = Dict_Add(new_model_dict_cls, Dict_weight(model_state_dict_cls, weight_dict[model_name]))
        if new_model_dict_gen is None:
            new_model_dict_gen = Dict_weight(model_state_dict_gen, weight_dict[model_name])
        else:
            new_model_dict_gen = Dict_Add(new_model_dict_gen, Dict_weight(model_state_dict_gen, weight_dict[model_name]))
    if global_model is None:
        global_model=[]
        global_model.append(new_model_dict_fe)
        global_model.append(new_model_dict_cls)
        global_model.append(new_model_dict_gen)
        return global_model
    else:
        global_model[0].load_state_dict(new_model_dict_fe)
        global_model[1].load_state_dict(new_model_dict_cls)
        global_model[2].load_state_dict(new_model_dict_gen)
        return global_model

def FedAvgARPL(model_dict,weight_dict, global_model=None):
    new_model_dict_fe = None
    new_model_dict_cls = None
    new_model_dict_gen = None
    #new_model_dict_genARPL = None
    for model_name in weight_dict.keys():
        model_fe = model_dict[model_name][0]
        model_cls = model_dict[model_name][1]
        model_gen=model_dict[model_name][2]
        #model_genARPL=model_dict[model_name][4]
        model_state_dict_fe = model_fe.state_dict()
        model_state_dict_cls = model_cls.state_dict()
        model_state_dict_gen=model_gen.state_dict()
        #model_state_dict_genARPL=model_genARPL.state_dict()
        if new_model_dict_fe is None:
            new_model_dict_fe = Dict_weight(model_state_dict_fe, weight_dict[model_name])
        else:
            new_model_dict_fe = Dict_Add(new_model_dict_fe, Dict_weight(model_state_dict_fe, weight_dict[model_name]))
        if new_model_dict_cls is None:
            new_model_dict_cls = Dict_weight(model_state_dict_cls, weight_dict[model_name])
        else:
            new_model_dict_cls = Dict_Add(new_model_dict_cls, Dict_weight(model_state_dict_cls, weight_dict[model_name]))
        if new_model_dict_gen is None:
            new_model_dict_gen = Dict_weight(model_state_dict_gen, weight_dict[model_name])
        else:
            new_model_dict_gen = Dict_Add(new_model_dict_gen, Dict_weight(model_state_dict_gen, weight_dict[model_name]))
        # if new_model_dict_genARPL is None:
        #     new_model_dict_genARPL = Dict_weight(model_state_dict_genARPL, weight_dict[model_name])
        # else:
        #     new_model_dict_genARPL = Dict_Add(new_model_dict_genARPL, Dict_weight(model_state_dict_genARPL, weight_dict[model_name]))
    if global_model is None:
        global_model=[]
        global_model.append(new_model_dict_fe)
        global_model.append(new_model_dict_cls)
        global_model.append(new_model_dict_gen)
        #global_model.append(new_model_dict_genARPL)
        return global_model
    else:
        global_model[0].load_state_dict(new_model_dict_fe)
        global_model[1].load_state_dict(new_model_dict_cls)
        global_model[2].load_state_dict(new_model_dict_gen)
        #global_model[4].load_state_dict(new_model_dict_genARPL)
        return global_model

def FedUpdate(model_dict_fe, model_dict_cls,global_model_fe,global_model_cls):
    global_model_fe_parameters = global_model_fe.state_dict()
    global_model_cls_parameters = global_model_cls.state_dict()
    for site_name in model_dict_fe.keys():
        model_dict_fe[site_name].load_state_dict(global_model_fe_parameters)
    for site_name in model_dict_cls.keys():
        model_dict_cls[site_name].load_state_dict(global_model_cls_parameters)
    
    return None

def FedUpdateMaml(model_dict_cls,global_model_cls):
    global_model_cls_parameters = global_model_cls.state_dict()
    for site_name in model_dict_cls.keys():
        model_dict_cls[site_name].load_state_dict(global_model_cls_parameters)
    
    return None

def FedUpdateDGFD(model_dict,global_model):
    global_model_fe_parameters = global_model[0].state_dict()
    global_model_cls_domain0_parameters = global_model[1][0].state_dict()
    global_model_cls_domain1_parameters = global_model[1][1].state_dict()
    global_model_cls_domain2_parameters = global_model[1][2].state_dict()
    # i=0
    # for site_name in model_dict.keys():
    #     global_model_cls_parameters.append(model_dict[site_name][1][i].state_dict())
    #     i=i+1
    for site_name in model_dict.keys():
        model_dict[site_name][0].load_state_dict(global_model_fe_parameters)
        model_dict[site_name][1][0].load_state_dict(global_model_cls_domain0_parameters)
        model_dict[site_name][1][1].load_state_dict(global_model_cls_domain1_parameters)
        model_dict[site_name][1][2].load_state_dict(global_model_cls_domain2_parameters)
    return None

def FedUpdateARPL(model_dict,global_model):
    global_model_fe_parameters = global_model[0].state_dict()
    global_model_cls_parameters = global_model[1].state_dict()
    global_model_ge_parameters = global_model[2].state_dict()
    #global_model_geAR_parameters = global_model[4].state_dict()

    for site_name in model_dict.keys():
        model_dict[site_name][0].load_state_dict(global_model_fe_parameters)
        model_dict[site_name][1].load_state_dict(global_model_cls_parameters)
        model_dict[site_name][2].load_state_dict(global_model_ge_parameters)
        #model_dict[site_name][4].load_state_dict(global_model_geAR_parameters)
    return None

def FedUpdateADG(model_dict,global_model):
    global_model_fe_parameters = global_model[0].state_dict()
    global_model_cls_parameters = global_model[1].state_dict()
    global_model_ge_parameters = global_model[2].state_dict()

    for site_name in model_dict.keys():
        model_dict[site_name][0].load_state_dict(global_model_fe_parameters)
        model_dict[site_name][1].load_state_dict(global_model_cls_parameters)
        model_dict[site_name][2].load_state_dict(global_model_ge_parameters)
    return None

def UpdatePre(pre_model_dict, model_dict):
    for site_name in model_dict.keys():
        pre_model_dict[site_name][0].load_state_dict(model_dict[site_name][0].state_dict())
        pre_model_dict[site_name][1].load_state_dict(model_dict[site_name][1].state_dict())
        pre_model_dict[site_name][2].load_state_dict(model_dict[site_name][2].state_dict())





def MomentumUpdate(model, teacher, alpha=0.99):
    teacher_dict = teacher.state_dict()
    model_dict = model.state_dict()
    for k,v in teacher_dict.items():
        teacher_dict[k] = alpha * v + (1-alpha)*model_dict[k]
    teacher.load_state_dict(teacher_dict)

def FedAvgDGFD(model_dict,weight_dict,global_model=None):
    new_model_dict_fe = None
    index=0
    new_model_dict_cls=[]
    for model_name in weight_dict.keys():
        model_fe = model_dict[model_name][0]
        model_state_dict_fe = model_fe.state_dict()
        new_model_dict_cls.append(model_dict[model_name][1][index].state_dict())
        index=index+1
        if new_model_dict_fe is None:
            new_model_dict_fe = Dict_weight(model_state_dict_fe, weight_dict[model_name])
        else:
            new_model_dict_fe = Dict_Add(new_model_dict_fe, Dict_weight(model_state_dict_fe, weight_dict[model_name]))
    
    if global_model is None:
        global_model=[]
        global_model.append(new_model_dict_fe)
        global_model.append(new_model_dict_cls)
        return global_model
    else:
        global_model[0].load_state_dict(new_model_dict_fe)
        global_model[1][0].load_state_dict(new_model_dict_cls[0])
        global_model[1][1].load_state_dict(new_model_dict_cls[1])
        global_model[1][2].load_state_dict(new_model_dict_cls[2])
        return global_model