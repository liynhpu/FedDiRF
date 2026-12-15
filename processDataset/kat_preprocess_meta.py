import scipy.io as io
import pandas as pd
import torch
import torch.nn.functional as f
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.fftpack import fft,ifft
import matplotlib.pyplot as plt
import math
import os
import torch
import torch.distributions as dist
from pathlib import Path

def matlab_file_to_dic(folder_path):
    """
    Read all the matlab files of the Paderborn Dataset and return a
    dictionary. The key of each item is the filename and the value is the data
    of one matlab file, which also has key value pairs.
    Parameter:
        folder_path:
            Path (Path object) of the folder which contains the matlab files.
    Return:
        output_dic:
            Dictionary which contains data of all files in the folder_path.
    """
    output_dic = {}
    for _, filepath in enumerate(folder_path.glob('*.mat')):
        # strip the folder path and get the filename only.
        # if "N15_M07_F10" in str(filepath):
        key_name = str(filepath).split('\\')[-1]
        output_dic[key_name] = io.loadmat(filepath)

    for _, values in output_dic.items():
        del values['__header__']
        del values['__version__']
        del values['__globals__']

    data_dic = {}
    for _, v in output_dic.items():  # file names, dict
        for k1, v1 in v.items():  # data stored in file name e.g. 'N09_M07_F10_K001_1', dict
            data_dic[k1] = v1

    data_dic_extract = {}
    for k, v in data_dic.items():  # [0][0][2][0]
        for v1 in v:  # numpy.ndarray
            for v2 in v1:
                for i, v3 in enumerate(v2):
                    if i == 2:
                        data_dic_extract[k] = v3

    data_dic_extract_2 = {}
    # dic len 80, e.g KEY = 'N09_M07_F10_K001_1', VALUE = force, phase_current_1,etc
    for k, v in data_dic_extract.items():
        data_dic_temp = {}
        data_cat = ''
        data_num = 0
        for v1 in v:  # array of VALUE, len = 1
            for v2 in v1:  # array of VALUE, len = 7
                for i, v3 in enumerate(v2):  # numpy.void len 16
                    if i == 0:
                        for v4 in v3:  # numpy.ndarray len 1, Data types = force, etc.
                            data_cat = str(v4)
                    if i == 2:
                        for v4 in v3:  # numpy.ndarray len 1, value of Data types
                            data_num = v4
                    if i > 2:
                        break
                data_dic_temp[data_cat] = data_num
        data_dic_extract_2[k] = data_dic_temp

    return data_dic_extract_2

def gen_data_source_hete(task_name,source_id,domain_id,window_size,step,classes,train_index):
    hp_samples_train_con = []
    hp_labels_train_con = []
    hp_domains_train_con = []
    paths=[]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/KAT_Data/{domain}HP/")
    #print("path",path)
    for i in range(3):
        path=paths[i]
        #print("path",path)
        hp_samples_train = []
        hp_labels_train = []
        hp_domains_train = []
        data = matlab_file_to_dic(Path(path))
        #print("data.keys()",data.keys())
        for x,data_k in enumerate(data.keys()):
            samplesx = torch.FloatTensor(data[data_k]['vibration_1']).unfold(0,window_size,step).numpy()
            if "K001" in data_k:
                train_num=int(train_index[i][0].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    #print("train_num,samples",train_num,len(samples))
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    #print("train_num,hp_samples_train,hp_domains_train",train_num,len(hp_samples_train),len(hp_domains_train))
            elif "KA01" in data_k:
                train_num=int(train_index[i][1].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    #samples = torch.FloatTensor(data[data_k]['vibration_1']).unfold(0,window_size,step).numpy()[:train_num]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    #hp_labels_train.extend(np.array([1 for _ in range(samples.shape[0])]))
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KI01" in data_k:
                train_num=int(train_index[i][2].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KA05" in data_k:
                train_num=int(train_index[i][3].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KI05" in data_k:
                train_num=int(train_index[i][4].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KA07" in data_k:
                train_num=int(train_index[i][5].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KA04" in data_k:
                train_num=int(train_index[i][6].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KI21" in data_k:
                train_num=int(train_index[i][7].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
        if not os.path.exists(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/"):
            os.makedirs(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/")
        print("hp_samples_train shape",i,len(hp_samples_train),len(hp_labels_train),len(hp_domains_train))
        np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_features_train_{i}.npy",hp_samples_train)
        np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_labels_train_{i}.npy",hp_labels_train)
        np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_domains_train_{i}.npy",hp_domains_train)
    if not os.path.exists(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/")
    print("hp_samples_train_con shape",len(hp_samples_train_con))
    np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_features_train.npy",hp_samples_train_con)
    np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train_con)
    np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_domains_train.npy",hp_domains_train_con)

def gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta):
    # 模拟从Dirichlet分布生成每个客户端的域分布πi
    domain_distributions = dist.Dirichlet(torch.full((n_domains,), alpha)).sample((n_clients,))
    #print("domain_distributions",domain_distributions)
    # 模拟从Dirichlet分布生成每个客户端的标签分布
    label_distributions = dist.Dirichlet(torch.full((n_label_groups,), beta)).sample()
    #print("label_distributions",label_distributions)

    client_index = []#每个客户端（client_index[i]）-每个域(client_index[i][j])-每个类别的样本数(client_index[i][j][k])
    for i in range(n_clients):
        domain_index=[]
        # 为每个客户端选择样本
        domain_indices = dist.Multinomial(n_samples_per_client, domain_distributions[i]).sample()
        #print("domain_indices:i",i,domain_indices)
        for domain_indice in domain_indices:
            if int(domain_indice.item())==0:
                label_indices=torch.tensor([0,0,0,0,0,0,0,0])
            else:
                label_indices = dist.Multinomial(int(domain_indice.item()), label_distributions).sample()
            #print("label_indices",label_indices)
            domain_index.append(label_indices)
        client_index.append(domain_index)
    target_index=[]
    for i in range(1):
        target_indices=dist.Multinomial(100, label_distributions).sample()
        target_index.append(target_indices)
    #print(int(client_index[0][0][0].item()))
    return client_index,target_index


def gen_data_target_hete(task_name,source_id,domain_id,window_size,step,classes,train_index):
    hp_samples_train_con = []
    hp_labels_train_con = []
    hp_domains_train_con = []
    paths=[]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/dataset/KAT_Data/{domain}HP/")
    #print("path",path)
    for i in range(1):
        path=paths[i]
        #print("path",path)
        hp_samples_train = []
        hp_labels_train = []
        hp_domains_train = []
        data = matlab_file_to_dic(Path(path))
        for x,data_k in enumerate(data.keys()):
            samplesx = torch.FloatTensor(data[data_k]['vibration_1']).unfold(0,window_size,step).numpy()
            if "K001" in data_k:
                train_num=int(train_index[i][0].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KA01" in data_k:
                train_num=int(train_index[i][1].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    #samples = torch.FloatTensor(data[data_k]['vibration_1']).unfold(0,window_size,step).numpy()[:train_num]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    #hp_labels_train.extend(np.array([1 for _ in range(samples.shape[0])]))
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KI01" in data_k:
                train_num=int(train_index[i][2].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KA05" in data_k:
                train_num=int(train_index[i][3].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KI05" in data_k:
                train_num=int(train_index[i][4].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KA07" in data_k:
                train_num=int(train_index[i][5].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KA04" in data_k:
                train_num=int(train_index[i][6].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
            elif "KI21" in data_k:
                train_num=int(train_index[i][7].item())
                if train_num>999:
                    train_num=999
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    for sample in samples:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
    if not os.path.exists(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/")
    print("target data_domains_train shape",len(hp_samples_train_con))
    indices = np.arange(len(hp_samples_train_con))
    np.random.shuffle(indices)
    split_index = int(0.5 * len(hp_samples_train_con))
    print("split_index",split_index)
    a1_indices = indices[:split_index]
    a2_indices = indices[split_index:]
    print("a1",)
    hp_samples_train_support=np.array(hp_samples_train_con)[a1_indices]
    hp_samples_train_query=np.array(hp_samples_train_con)[a2_indices]
    hp_labels_train_support=np.array(hp_labels_train_con)[a1_indices]
    hp_labels_train_query=np.array(hp_labels_train_con)[a2_indices]
    np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_features_train_support.npy",hp_samples_train_support)
    np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_features_train_query.npy",hp_samples_train_query)
    np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_labels_train_support.npy",hp_labels_train_support)
    np.save(f"/path/to/FedDiRF/KAT/{task_name}/{source_id}/data_labels_train_query.npy",hp_labels_train_query)


if __name__ == "__main__":
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    gen_data_target_hete("M1",0,[0],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))
    gen_data_target_hete("M1",1,[1],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))
    gen_data_target_hete("M1",2,[2],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))
    gen_data_target_hete("M1",3,[3],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("C2",0,[1,2,3],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("C2",1,[1,2,3],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("C2",2,[1,2,3],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("C2",3,[0],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("C3",0,[0,1,3],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("C3",1,[0,1,3],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("C3",2,[0,1,3],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("C3",3,[2],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("C4",0,[0,2,3],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("C4",1,[0,2,3],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("C4",2,[0,2,3],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("C4",3,[1],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # print("target_index",target_index[0][4])
    # gen_data_source_hete("S4-3",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S4-3",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S4-3",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S4-3",3,[3],1024,1024,[0,1,2,3,4],target_index)

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S3-3",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S3-3",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S3-3",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S3-3",3,[3],1024,1024,[0,1,2,3,4],target_index)

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S2-3",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S2-3",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S2-3",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S2-3",3,[3],1024,1024,[0,1,2,3,4],target_index)
    
    # # #假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S1-3",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S1-3",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S1-3",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S1-3",3,[3],1024,1024,[0,1,2,3,4],target_index)
    # #假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S1-2",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S1-2",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S1-2",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S1-2",3,[3],1024,1024,[0,1,2,3,4],target_index)

    # # #假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S2-2",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S2-2",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S2-2",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S2-2",3,[3],1024,1024,[0,1,2,3,4],target_index)

    # # #假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S3-2",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S3-2",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S3-2",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S3-2",3,[3],1024,1024,[0,1,2,3,4],target_index)

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S4-2",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S4-2",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S4-2",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S4-2",3,[3],1024,1024,[0,1,2,3,4],target_index)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S4-0",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S4-0",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S4-0",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S4-0",3,[3],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S3-0",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S3-0",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S3-0",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S3-0",3,[3],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))

    # # #假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S2-0",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S2-0",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S2-0",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S2-0",3,[3],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))

    # # #假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S1-0",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S1-0",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S1-0",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S1-0",3,[3],1024,1024,[0,1,2,3,4],torch.tensor([[20,20,20,20,20,20,20,20]]))
    
    # print("test")
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S4-1",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S4-1",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S4-1",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S4-1",3,[3],1024,1024,[0,1,2,3,4],target_index)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S3-1",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S3-1",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S3-1",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S3-1",3,[3],1024,1024,[0,1,2,3,4],target_index)

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S2-1",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S2-1",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S2-1",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S2-1",3,[3],1024,1024,[0,1,2,3,4],target_index)
    # #假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 100  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 8  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # #beta=float('inf') # Dirichlet分布的beta参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S1-1",0,[0,1,2],1024,1024,[0,1,2,3,4],client_index[0])
    # gen_data_source_hete("S1-1",1,[0,1,2],1024,1024,[0,1,2,3,4],client_index[1])
    # gen_data_source_hete("S1-1",2,[0,1,2],1024,1024,[0,1,2,3,4],client_index[2])
    # gen_data_target_hete("S1-1",3,[3],1024,1024,[0,1,2,3,4],target_index)