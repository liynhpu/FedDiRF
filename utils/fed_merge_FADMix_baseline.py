# 同架构 domain-aware baseline 的聚合函数
# 目的：回应评审 R2-22 / R3-2 / R6-3（domain-aware baseline、same backbone and training budget under FMDG）
#
# 设计：与 FedDiRF 的 FedAvgFADMix2A 在数据、模型、训练、测试协议上完全相同，
#       唯一区别是聚合权重：
#         - FedDiRF：FE 用 GA 权重(weight_dict_ga)，域分类头按域样本量加权
#           (weight_dict_cls_domain)，域模块按客户端样本量加权(weight_dict)；
#         - 本 baseline：所有模块统一使用按客户端样本量的经典 FedAvg 权重 weight_dict。
#       因此 FedDiRF 与本 baseline 的精度差，可直接归因于 FedDiRF 的聚合机制净贡献。
#
# 复用已验证的 FedAvgFADMix 聚合逻辑：把"按域分类头权重"替换成"客户端样本量权重"，
# 即可让 3 个域分类头都按同一个样本量权重聚合，等价于标准 FedAvg。
from utils.fed_merge_FADMix import FedAvgFADMix


def FedAvgFADMix2A_StdAvg(model_dict, weight_dict, global_model=None):
    """标准 FedAvg 聚合（同架构 domain-aware baseline）。

    参数
    ----
    model_dict : dict
        key 为客户端名(s0/s1/s2)，value 为 [FE, [head0,head1,head2], generator,
        discriminator, domain_FE, domain_cls] 的模块列表。
    weight_dict : dict
        {客户端名: 该客户端样本量占比}，由 Cal_Weight_Dict 计算。
    global_model : list or None
        为 None 时新建全局模型；否则原地 load_state_dict。

    返回
    ----
    global_model : list
        聚合后的全局模型（结构与 FedDiRF 完全一致）。
    """
    weight_dict_cls_domain_std = {
        site: [weight_dict[site], weight_dict[site], weight_dict[site]]
        for site in weight_dict
    }
    return FedAvgFADMix(model_dict, weight_dict, weight_dict_cls_domain_std, global_model)
