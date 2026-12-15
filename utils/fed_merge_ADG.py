def Dict_weight(dict_in, weight_in):
    for k,v in dict_in.items():
        dict_in[k] = weight_in*v
    return dict_in
    
def Dict_Add(dict1, dict2):
    for k,v in dict1.items():
        dict1[k] = v + dict2[k]
    return dict1

def Dict_Minus(dict1, dict2):
    for k,v in dict1.items():
        dict1[k] = v - dict2[k]
    return dict1

def Cal_Weight_Dict(dataset_dict, site_list=None):
    if site_list is None:
        site_list = list(dataset_dict.keys())
    weight_dict = {}
    total_len = 0
    for site_name in site_list:
        total_len += len(dataset_dict[site_name]['test'])
    for site_name in site_list:
        site_len = len(dataset_dict[site_name]['test'])
        weight_dict[site_name] = site_len/total_len
    return weight_dict

def FedAvg(model_dict_fe,model_dict_cls, weight_dict, global_model_fe=None,global_model_cls=None):
    new_model_dict_fe = None
    new_model_dict_cls = None
    new_model_dict_gen = None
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
def FedAvgADG(model_dict,weight_dict, global_model=None):
    new_model_dict_fe = None
    new_model_dict_cls = None
    for model_name in weight_dict.keys():
        model_fe = model_dict[0][model_name]
        model_cls = model_dict[1][model_name]
        model_gen=model_dict[2][model_name]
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

def FedUpdate(model_dict_fe, model_dict_cls,global_model_fe,global_model_cls):
    global_model_fe_parameters = global_model_fe.state_dict()
    global_model_cls_parameters = global_model_cls.state_dict()
    for site_name in model_dict_fe.keys():
        model_dict_fe[site_name].load_state_dict(global_model_fe_parameters)
    for site_name in model_dict_cls.keys():
        model_dict_cls[site_name].load_state_dict(global_model_cls_parameters)
    
    return None

def FedUpdateADG(model_dict,global_model):
    global_model_fe_parameters = global_model[0].state_dict()
    global_model_cls_parameters = global_model[1].state_dict()
    global_model_ge_parameters = global_model[2].state_dict()

    for site_name in model_dict[0].keys():
        model_dict[0][site_name].load_state_dict(global_model_fe_parameters)
    for site_name in model_dict[1].keys():
        model_dict[1][site_name].load_state_dict(global_model_cls_parameters)
    for site_name in model_dict[2].keys():
        model_dict[2][site_name].load_state_dict(global_model_ge_parameters)
    return None





def MomentumUpdate(model, teacher, alpha=0.99):
    teacher_dict = teacher.state_dict()
    model_dict = model.state_dict()
    for k,v in teacher_dict.items():
        teacher_dict[k] = alpha * v + (1-alpha)*model_dict[k]
    teacher.load_state_dict(teacher_dict)