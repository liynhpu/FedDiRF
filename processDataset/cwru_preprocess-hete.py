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

def gen_data_source_hete(task_name,source_id,domain_id,window_size,step,classes,train_index):
    hp_samples_train_con = []
    hp_labels_train_con = []
    hp_domains_train_con = []
    paths=[]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{domain}HP/")
    #print("path",path)
    for i in range(3):
        path=paths[i]
        #print("path",path)
        hp_samples_train = []
        hp_labels_train = []
        hp_domains_train = []
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            samplesx = torch.FloatTensor(data).unfold(0,window_size,step).numpy()
            #print("samples shape",samples.shape)
            if 'normal' in file:
                train_num=int(train_index[i][0].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                train_num=int(train_index[i][1].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                train_num=int(train_index[i][2].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                train_num=int(train_index[i][3].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                train_num=int(train_index[i][4].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                train_num=int(train_index[i][5].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                train_num=int(train_index[i][6].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                train_num=int(train_index[i][7].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                train_num=int(train_index[i][8].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([8 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                train_num=int(train_index[i][9].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    hp_labels_train_con.extend(np.array([9 for _ in range(train_num)]))
                    hp_domains_train_con.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
                        hp_samples_train_con.append(fft_y[:int(fft_y.shape[0]/2)])
        if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
            os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
        print("hp_samples_train shape",len(hp_samples_train))
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train_{i}.npy",hp_samples_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train_{i}.npy",hp_labels_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train_{i}.npy",hp_domains_train)
    if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    print("hp_samples_train_con shape",len(hp_samples_train_con))
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train_con)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train_con)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train.npy",hp_domains_train_con)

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
                label_indices=torch.tensor([0,0,0,0,0,0,0,0,0,0])
            else:
                label_indices = dist.Multinomial(int(domain_indice.item()), label_distributions).sample()
            #print("label_indices",label_indices)
            domain_index.append(label_indices)
        client_index.append(domain_index)
    target_index=[]
    for i in range(1):
        target_indices=dist.Multinomial(2000, label_distributions).sample()
        target_index.append(target_indices)
    #print(int(client_index[0][0][0].item()))
    return client_index,target_index

def gen_data_target_hete(task_name,source_id,domain_id,window_size,step,classes,train_index):
    hp_samples_train = []
    hp_labels_train = []
    hp_domains_train = []
    paths=[]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{domain}HP/")
    #print("path",path)
    for i in range(1):
        path=paths[i]
        #print("path",path)
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            samplesx = torch.FloatTensor(data).unfold(0,window_size,step).numpy()
            #print("samples shape",samples.shape)
            if 'normal' in file:
                train_num=int(train_index[i][0].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                train_num=int(train_index[i][1].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                train_num=int(train_index[i][2].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                train_num=int(train_index[i][3].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                train_num=int(train_index[i][4].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                train_num=int(train_index[i][5].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                train_num=int(train_index[i][6].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                train_num=int(train_index[i][7].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                train_num=int(train_index[i][8].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                train_num=int(train_index[i][9].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
    if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    print("target data_domains_train shape",len(hp_domains_train))
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train.npy",hp_domains_train)


def gen_data_source(task_name,source_id,domain_id,window_size,step,classes,train_index):
    paths=[]
    train_num=train_index[1]-train_index[0]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{domain}HP/")
    #print("path",path)
    for i in range(3):
        path=paths[i]
        #print("path",path)
        hp_samples_train = []
        hp_labels_train = []
        hp_domains_train = []
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[0]:train_index[1]]
            #print("samples shape",samples.shape)
            if 'normal' in file:
                if 0 in classes:
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                if 1 in classes:
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                if 2 in classes:
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                if 3 in classes:
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                if 4 in classes:
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                if 5 in classes:
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                if 6 in classes:
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                if 7 in classes:
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                if 8 in classes:
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                if 9 in classes:
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
            os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
        #print("data_domains_train shape",len(hp_domains_train),hp_domains_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train_{i}.npy",hp_samples_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train_{i}.npy",hp_labels_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train_{i}.npy",hp_domains_train)

    # if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
    #     os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    # #print("data_domains_train shape",len(hp_domains_train),hp_domains_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train.npy",hp_domains_train)


def gen_data_source_hete_con(task_name,source_id,domain_id,window_size,step,classes,train_index):
    hp_samples_train = []
    hp_labels_train = []
    hp_domains_train = []
    paths=[]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{domain}HP/")
    #print("path",path)
    for i in range(3):
        path=paths[i]
        #print("path",path)
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            samplesx = torch.FloatTensor(data).unfold(0,window_size,step).numpy()
            #print("samples shape",samples.shape)
            if 'normal' in file:
                train_num=int(train_index[i][0].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                train_num=int(train_index[i][1].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                train_num=int(train_index[i][2].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                train_num=int(train_index[i][3].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                train_num=int(train_index[i][4].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                train_num=int(train_index[i][5].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                train_num=int(train_index[i][6].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                train_num=int(train_index[i][7].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                train_num=int(train_index[i][8].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                train_num=int(train_index[i][9].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
    if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    print("data_domains_train shape",len(hp_domains_train))
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train.npy",hp_domains_train)



def gen_data_source_hete_mix(task_name,source_id,domain_id,window_size,step,classes,train_index):
    paths=[]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{domain}HP/")
    #print("path",path)
    for i in range(3):
        path=paths[i]
        #print("path",path)
        hp_samples_train = []
        hp_labels_train = []
        hp_domains_train = []
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            samplesx = torch.FloatTensor(data).unfold(0,window_size,step).numpy()
            #print("samples shape",samples.shape)
            if 'normal' in file:
                train_num=int(train_index[i][0].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                train_num=int(train_index[i][1].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                train_num=int(train_index[i][2].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                train_num=int(train_index[i][3].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                train_num=int(train_index[i][4].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                train_num=int(train_index[i][5].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                train_num=int(train_index[i][6].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                train_num=int(train_index[i][7].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                train_num=int(train_index[i][8].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                train_num=int(train_index[i][9].item())
                if train_num>200:
                    train_num=200
                if train_num>0:
                    indices = np.random.choice(len(samplesx), train_num, replace=False)
                    samples=samplesx[indices]
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
            os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
        print("data_domains_train shape",len(hp_domains_train))
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train_{i}.npy",hp_samples_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train_{i}.npy",hp_labels_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train_{i}.npy",hp_domains_train)


def gen_data_source_random(task_name,source_id,domain_id,window_size,step,classes,train_index):
    paths=[]
    for domain in domain_id:
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{domain}HP/")
    #print("path",path)
    for i in range(3):
        path=paths[i]
        #print("path",path)
        hp_samples_train = []
        hp_labels_train = []
        hp_domains_train = []
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            #print("samples shape",samples.shape)
            if 'normal' in file:
                if 0 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[0][0]:train_index[0][1]]
                    train_num=train_index[0][1]-train_index[0][0]
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                if 1 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[1][0]:train_index[1][1]]
                    train_num=train_index[1][1]-train_index[1][0]
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                if 2 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[2][0]:train_index[2][1]]
                    train_num=train_index[2][1]-train_index[2][0]
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                if 3 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[3][0]:train_index[3][1]]
                    train_num=train_index[3][1]-train_index[3][0]
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                if 4 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[4][0]:train_index[4][1]]
                    train_num=train_index[4][1]-train_index[4][0]
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                if 5 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[5][0]:train_index[5][1]]
                    train_num=train_index[5][1]-train_index[5][0]
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                if 6 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[6][0]:train_index[6][1]]
                    train_num=train_index[6][1]-train_index[6][0]
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                if 7 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[7][0]:train_index[7][1]]
                    train_num=train_index[7][1]-train_index[7][0]
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                if 8 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[8][0]:train_index[8][1]]
                    train_num=train_index[8][1]-train_index[8][0]
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                if 9 in classes:
                    samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[train_index[9][0]:train_index[9][1]]
                    train_num=train_index[9][1]-train_index[9][0]
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
            os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
        #print("data_domains_train shape",len(hp_domains_train),hp_domains_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train_{i}.npy",hp_samples_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train_{i}.npy",hp_labels_train)
        np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train_{i}.npy",hp_domains_train)

    # if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
    #     os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    # #print("data_domains_train shape",len(hp_domains_train),hp_domains_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train.npy",hp_domains_train)

def gen_data_target(task_name,source_id,domain_id,window_size,step,classes,train_num):
    hp_samples_train = []
    hp_labels_train = []
    hp_domains_train=[]
    i=3
    path=f"/path/to/FedDiRF/CWRU_Data/{domain_id}HP/"
    for file in os.listdir(path):
        name = file.split('.')[0].split('_')[-1]
        if name == "97" or name =="98" or name=="99":
            name = 'X0'+name+'_DE_time'
        else:
            name = 'X'+name+'_DE_time'
        data = io.loadmat(path+file)[name].flatten()
        samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[:train_num]
        if 'normal' in file:
            if 0 in classes:
                hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif 'B007' in file:
            if 1 in classes:
                hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif 'B014' in file:
            if 2 in classes:
                hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif 'B021' in file:
            if 3 in classes:
                hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif 'IR007' in file:
            if 4 in classes:
                hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif 'IR014' in file:
            if 5 in classes:
                hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif 'IR021' in file:
            if 6 in classes:
                hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif "OR007" in file:
            if 7 in classes:
                hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif 'OR014' in file:
            if 8 in classes:
                hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
        elif "OR021" in file:
            if 9 in classes:
                hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                hp_domains_train.extend(np.array([i for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    fft_y=np.abs(fft(sample))
                    hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])

    if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    #print("hp_domains_train shape",len(hp_domains_train),hp_domains_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_domains_train.npy",hp_domains_train)

    # if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
    #     os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    # print("hp_samples_train shape",len(hp_samples_train))
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)
    # np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)

if __name__ == "__main__":
    n_clients = 3  # 客户端数量
    n_samples_per_client = 2000  # 每个客户端的样本数
    n_domains = 3  # 工况数量，作为域--
    n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    alpha = 0.1  # Dirichlet分布的α参数
    beta=0.1 # Dirichlet分布的beta参数
    client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    print(client_index,target_index)
    gen_data_source_hete("S4-3",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    gen_data_source_hete("S4-3",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    gen_data_source_hete("S4-3",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    gen_data_target_hete("S4-3",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)

    n_clients = 3  # 客户端数量
    n_samples_per_client = 2000  # 每个客户端的样本数
    n_domains = 3  # 工况数量，作为域--
    n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    alpha = 0.5  # Dirichlet分布的α参数
    beta=0.1 # Dirichlet分布的beta参数
    client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    print(client_index,target_index)
    gen_data_source_hete("S3-3",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    gen_data_source_hete("S3-3",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    gen_data_source_hete("S3-3",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    gen_data_target_hete("S3-3",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)

    n_clients = 3  # 客户端数量
    n_samples_per_client = 2000  # 每个客户端的样本数
    n_domains = 3  # 工况数量，作为域--
    n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    alpha = float('inf')  # Dirichlet分布的α参数
    beta=0.1 # Dirichlet分布的beta参数
    client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    print(client_index,target_index)
    gen_data_source_hete("S2-3",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    gen_data_source_hete("S2-3",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    gen_data_source_hete("S2-3",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    gen_data_target_hete("S2-3",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    
    # 假设参数设置
    n_clients = 3  # 客户端数量
    n_samples_per_client = 2000  # 每个客户端的样本数
    n_domains = 3  # 工况数量，作为域--
    n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    alpha = 1.0  # Dirichlet分布的α参数
    beta=0.1 # Dirichlet分布的beta参数
    client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    print(client_index,target_index)
    gen_data_source_hete("S1-3",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    gen_data_source_hete("S1-3",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    gen_data_source_hete("S1-3",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    gen_data_target_hete("S1-3",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S1-2",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S1-2",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S1-2",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S1-2",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S2-2",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S2-2",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S2-2",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S2-2",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S3-2",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S3-2",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S3-2",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S3-2",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S4-2",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S4-2",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S4-2",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S4-2",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S4-0",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S4-0",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S4-0",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S4-0",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],torch.tensor([[200,200,200,200,200,200,200,200,200,200]]))

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S3-0",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S3-0",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S3-0",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S3-0",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],torch.tensor([[200,200,200,200,200,200,200,200,200,200]]))

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S2-0",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S2-0",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S2-0",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S2-0",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],torch.tensor([[200,200,200,200,200,200,200,200,200,200]]))

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete("S1-0",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S1-0",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S1-0",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S1-0",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],torch.tensor([[200,200,200,200,200,200,200,200,200,200]]))
    
    # print("test")
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S4-1",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S4-1",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S4-1",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S4-1",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S3-1",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S3-1",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S3-1",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S3-1",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)

    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S2-1",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S2-1",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S2-1",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S2-1",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # #beta=float('inf') # Dirichlet分布的beta参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # gen_data_source_hete("S1-1",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete("S1-1",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete("S1-1",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("S1-1",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)




    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # # [[tensor([129.,  94., 172.,   5., 311., 521.,  70., 209.,   0., 300.]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), tensor([15., 11., 18.,  0., 32., 52.,  9., 21.,  0., 31.])], [tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), tensor([139., 119., 162.,   3., 373., 541.,  86., 224.,   0., 353.]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])], [tensor([152., 103., 141.,   5., 399., 530.,  87., 221.,   2., 360.]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]] [tensor([167., 111., 172.,   0., 378., 541.,  66., 220.,   4., 341.])]
    # # data_domains_train shape 1270
    # # data_domains_train shape 0
    # # data_domains_train shape 189
    # # data_domains_train shape 0
    # # data_domains_train shape 1309
    # # data_domains_train shape 0
    # # data_domains_train shape 1290
    # # data_domains_train shape 0
    # # data_domains_train shape 0
    # # target data_domains_train shape 1320
    # # data_domains_train shape 1459
    # # data_domains_train shape 1309
    # # data_domains_train shape 1290
    # # target data_domains_train shape 1320
    # gen_data_source_hete_mix("W4-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("W4-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("W4-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W4-1-Mix",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # gen_data_source_hete_con("W4-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("W4-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("W4-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W4-1-Con",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # # [[tensor([0., 0., 0., 0., 0., 1., 0., 0., 0., 0.]), tensor([122., 168., 156., 186., 498.,  90.,  62., 230.,  43., 119.]), tensor([29., 38., 42., 31., 83., 17., 12., 40.,  9., 24.])], [tensor([174., 208., 195., 214., 498., 122.,  62., 279.,  59., 172.]), tensor([0., 0., 0., 0., 1., 0., 0., 0., 0., 0.]), tensor([2., 0., 2., 1., 5., 1., 0., 3., 2., 0.])], [tensor([ 38.,  50.,  39.,  44., 108.,  23.,  15.,  53.,  18.,  36.]), tensor([ 50.,  66.,  51.,  65., 146.,  39.,  29.,  94.,  22.,  58.]), tensor([ 60., 102.,  94.,  85., 282.,  47.,  25., 146.,  27.,  88.])]] [tensor([167., 203., 198., 209., 561., 114.,  55., 247.,  68., 178.])]
    # # data_domains_train shape 1
    # # data_domains_train shape 1346
    # # data_domains_train shape 325
    # # data_domains_train shape 1584
    # # data_domains_train shape 1
    # # data_domains_train shape 16
    # # data_domains_train shape 424
    # # data_domains_train shape 620
    # # data_domains_train shape 874
    # # target data_domains_train shape 1580
    # # data_domains_train shape 1672
    # # data_domains_train shape 1601
    # # data_domains_train shape 1918
    # # target data_domains_train shape 1580
    # gen_data_source_hete_mix("W3-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("W3-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("W3-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W3-1-Mix",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # gen_data_source_hete_con("W3-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("W3-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("W3-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W3-1-Con",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # # [[tensor([ 77., 235.,  24.,  36.,  31.,  79.,  93.,  52.,  52.,  30.]), tensor([ 67., 223.,  25.,  28.,  25.,  84.,  83.,  54.,  48.,  24.]), tensor([ 74., 205.,  31.,  24.,  28.,  77.,  73.,  59.,  37.,  22.])], [tensor([ 64., 242.,  27.,  26.,  24.,  78., 112.,  54.,  44.,  24.]), tensor([ 65., 210.,  34.,  30.,  22.,  80.,  79.,  52.,  46.,  28.]), tensor([ 64., 229.,  15.,  33.,  28.,  87.,  73.,  57.,  51.,  22.])], [tensor([ 70., 238.,  31.,  31.,  32.,  83.,  77.,  64.,  40.,  23.]), tensor([ 63., 213.,  26.,  31.,  32.,  76.,  75.,  45.,  49.,  20.]), tensor([ 76., 223.,  26.,  25.,  27.,  92.,  88.,  59.,  44.,  21.])]] [tensor([217., 677.,  61.,  83.,  99., 215., 258., 168., 140.,  82.])]
    # # data_domains_train shape 674
    # # data_domains_train shape 638
    # # data_domains_train shape 625
    # # data_domains_train shape 653
    # # data_domains_train shape 636
    # # data_domains_train shape 630
    # # data_domains_train shape 651
    # # data_domains_train shape 617
    # # data_domains_train shape 658
    # # target data_domains_train shape 1433
    # # data_domains_train shape 1937
    # # data_domains_train shape 1919
    # # data_domains_train shape 1926
    # # target data_domains_train shape 1433
    # gen_data_source_hete_mix("W2-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("W2-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("W2-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W2-1-Mix",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # gen_data_source_hete_con("W2-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("W2-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("W2-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W2-1-Con",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # print("test")
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # #beta=float('inf') # Dirichlet分布的beta参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index,target_index)
    # # [[tensor([ 84.,  18.,  32.,  36.,  80.,  67.,   2., 110.,   7.,  10.]), tensor([83., 24., 20., 30., 69., 54.,  3., 87.,  9.,  4.]), tensor([250.,  41.,  66., 111., 221., 163.,  11., 262.,  28.,  18.])], [tensor([220.,  42.,  66.,  84., 214., 145.,  13., 224.,  33.,  14.]), tensor([104.,  11.,  36.,  35.,  86.,  68.,   7., 119.,   6.,   3.]), tensor([119.,  21.,  30.,  36.,  76.,  65.,   3., 103.,  11.,   6.])], [tensor([104.,  10.,  15.,  27.,  71.,  60.,   3.,  83.,  15.,   8.]), tensor([83., 13., 19., 37., 68., 69.,  2., 92., 12.,  6.]), tensor([286.,  32.,  79., 112., 224., 163.,   8., 253.,  33.,  13.])]] [tensor([472.,  53., 131., 191., 332., 288.,  20., 438.,  39.,  36.])]
    # # data_domains_train shape 446
    # # data_domains_train shape 383
    # # data_domains_train shape 1038
    # # data_domains_train shape 997
    # # data_domains_train shape 475
    # # data_domains_train shape 470
    # # data_domains_train shape 396
    # # data_domains_train shape 401
    # # data_domains_train shape 1040
    # # target data_domains_train shape 1270
    # # data_domains_train shape 1867
    # # data_domains_train shape 1942
    # # data_domains_train shape 1837
    # # target data_domains_train shape 1270
    # gen_data_source_hete_mix("W1-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("W1-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("W1-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W1-1-Mix",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # gen_data_source_hete_con("W1-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("W1-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("W1-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target_hete("W1-1-Con",3,[3],512,256,[0,1,2,3,4,5,6,7,8,9],target_index)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), tensor([   0.,  248.,    0.,   76.,    0.,    0.,    0.,    0., 1676.,    0.]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])], [tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), tensor([ 0.,  8.,  0.,  1.,  0.,  0.,  0.,  0., 23.,  0.]), tensor([   0.,  241.,    0.,   91.,    0.,    0.,    0.,    0., 1636.,    0.])], [tensor([   0.,  224.,    0.,  100.,    0.,    0.,    0.,    0., 1626.,    0.]), tensor([ 0., 10.,  0.,  4.,  0.,  0.,  0.,  0., 36.,  0.]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])]]
    # # data_domains_train shape 0
    # # data_domains_train shape 476
    # # data_domains_train shape 0
    # # data_domains_train shape 0
    # # data_domains_train shape 32
    # # data_domains_train shape 491
    # # data_domains_train shape 500
    # # data_domains_train shape 50
    # # data_domains_train shape 0
    # # data_domains_train shape 476
    # # data_domains_train shape 523
    # # data_domains_train shape 550
    # gen_data_source_hete_mix("H4-3-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H4-3-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H4-3-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-3-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H4-3-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H4-3-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H4-3-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-3-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([3., 0., 1., 0., 4., 8., 3., 0., 4., 0.]), tensor([465.,  35.,  22.,  33., 409., 498., 237.,   2., 221.,  55.]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])], [tensor([0., 0., 0., 0., 1., 0., 0., 0., 0., 0.]), tensor([75.,  4.,  3.,  9., 60., 73., 32.,  0., 44., 12.]), tensor([365.,  27.,  21.,  30., 392., 438., 191.,   1., 177.,  45.])], [tensor([0., 0., 0., 1., 0., 0., 0., 0., 2., 0.]), tensor([202.,  21.,  13.,  13., 214., 226., 134.,   0., 107.,  21.]), tensor([277.,  16.,  13.,  24., 214., 256., 112.,   0., 111.,  23.])]]
    # # data_domains_train shape 23
    # # data_domains_train shape 1147
    # # data_domains_train shape 0
    # # data_domains_train shape 1
    # # data_domains_train shape 312
    # # data_domains_train shape 1092
    # # data_domains_train shape 3
    # # data_domains_train shape 909
    # # data_domains_train shape 899
    # # data_domains_train shape 1170
    # # data_domains_train shape 1405
    # # data_domains_train shape 1811
    # gen_data_source_hete_mix("H4-2-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H4-2-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H4-2-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-2-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H4-2-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H4-2-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H4-2-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-2-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index,target_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), tensor([ 4., 24.,  5.,  0., 22., 17., 29., 29.,  3.,  3.]), tensor([ 96., 278.,  46.,  15., 286., 205., 327., 506.,  24.,  81.])], [tensor([1., 7., 3., 0., 3., 3., 6., 7., 0., 2.]), tensor([ 19.,  79.,   9.,   1.,  70.,  48.,  86., 123.,   6.,  28.]), tensor([ 69., 222.,  44.,   8., 204., 188., 283., 401.,  22.,  58.])], [tensor([0., 0., 1., 0., 0., 0., 0., 1., 0., 0.]), tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), tensor([113., 292.,  53.,   8., 271., 243., 337., 565.,  28.,  88.])]]
    # # data_domains_train shape 0
    # # data_domains_train shape 136
    # # data_domains_train shape 1262
    # # data_domains_train shape 32
    # # data_domains_train shape 469
    # # data_domains_train shape 1189
    # # data_domains_train shape 2
    # # data_domains_train shape 0
    # # data_domains_train shape 1290
    # # data_domains_train shape 1398
    # # data_domains_train shape 1690
    # # data_domains_train shape 1292
    # gen_data_source_hete_mix("H4-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H4-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H4-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-1-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H4-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H4-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H4-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-1-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.1  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([144., 140., 127., 142., 146., 134., 124., 143., 152., 134.]), tensor([69., 53., 56., 76., 65., 51., 52., 59., 53., 51.]), tensor([1., 5., 2., 3., 3., 2., 4., 4., 3., 2.])], [tensor([166., 195., 177., 202., 174., 177., 191., 181., 173., 191.]), tensor([10., 11.,  7.,  9.,  8., 11., 11., 10.,  9., 10.]), tensor([ 5.,  5.,  9.,  7., 10.,  6.,  6.,  9., 15.,  5.])], [tensor([165., 180., 193., 183., 191., 184., 192., 197., 179., 187.]), tensor([19., 17., 10.,  7., 11., 13., 14., 11.,  5., 14.]), tensor([6., 1., 1., 4., 4., 3., 2., 2., 3., 2.])]]
    # # data_domains_train shape 1386
    # # data_domains_train shape 585
    # # data_domains_train shape 29
    # # data_domains_train shape 1825
    # # data_domains_train shape 96
    # # data_domains_train shape 77
    # # data_domains_train shape 1851
    # # data_domains_train shape 121
    # # data_domains_train shape 28
    # # data_domains_train shape 2000
    # # data_domains_train shape 1998
    # # data_domains_train shape 2000
    # gen_data_source_hete_mix("H4-0-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H4-0-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H4-0-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-0-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H4-0-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H4-0-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H4-0-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H4-0-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # # [[tensor([ 0.,  0.,  0.,  0.,  0.,  5.,  0.,  0., 26.,  3.]), tensor([  0.,   1.,   2.,  13.,   6.,  84.,  20.,   0., 609.,  53.]), tensor([  0.,   2.,   1.,  27.,   8., 141.,  39.,   0., 885.,  75.])], [tensor([  0.,   0.,   4.,  20.,   1.,  87.,  23.,   0., 583.,  71.]), tensor([  0.,   1.,   2.,  11.,   0.,  72.,  16.,   0., 361.,  35.]), tensor([  0.,   2.,   1.,  12.,   2.,  69.,  15.,   0., 568.,  44.])], [tensor([ 0.,  0.,  0.,  1.,  0.,  4.,  2.,  0., 32.,  2.]), tensor([  0.,   4.,   3.,  18.,   3.,  91.,  23.,   0., 579.,  43.]), tensor([  0.,   0.,   2.,  31.,   9., 153.,  28.,   0., 912.,  60.])]]
    # # data_domains_train shape 34
    # # data_domains_train shape 379
    # # data_domains_train shape 493
    # # data_domains_train shape 406
    # # data_domains_train shape 337
    # # data_domains_train shape 345
    # # data_domains_train shape 41
    # # data_domains_train shape 385
    # # data_domains_train shape 483
    # # data_domains_train shape 906
    # # data_domains_train shape 1088
    # # data_domains_train shape 909
    # print(client_index)
    # gen_data_source_hete_mix("H3-3-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H3-3-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H3-3-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-3-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H3-3-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H3-3-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H3-3-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-3-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # # [[tensor([ 12.,  22.,   2.,   1.,   1., 122.,  71.,   4.,  44.,   0.]), tensor([ 52., 126.,   5.,  11.,  10., 698., 455.,  24., 204.,  25.]), tensor([ 1., 11.,  0.,  0.,  1., 51., 29.,  2., 15.,  1.])], [tensor([ 1.,  6.,  0.,  1.,  0., 28., 17.,  1., 13.,  4.]), tensor([ 13.,  37.,   2.,   4.,   6., 178., 109.,   7.,  67.,   5.]), tensor([ 53., 137.,   8.,   8.,  10., 677., 370.,  20., 200.,  18.])], [tensor([ 6.,  5.,  0.,  0.,  0., 42., 18.,  4., 14.,  3.]), tensor([ 79., 151.,   8.,   4.,  16., 712., 453.,  22., 227.,  35.]), tensor([10., 17.,  0.,  2.,  0., 91., 46.,  4., 26.,  5.])]]
    # # data_domains_train shape 279
    # # data_domains_train shape 853
    # # data_domains_train shape 111
    # # data_domains_train shape 71
    # # data_domains_train shape 428
    # # data_domains_train shape 854
    # # data_domains_train shape 92
    # # data_domains_train shape 915
    # # data_domains_train shape 201
    # # data_domains_train shape 1243
    # # data_domains_train shape 1353
    # # data_domains_train shape 1208
    # print(client_index)
    # gen_data_source_hete_mix("H3-2-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H3-2-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H3-2-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-2-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H3-2-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H3-2-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H3-2-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-2-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([ 97., 104., 228.,  85., 107., 321.,   3., 366., 491., 182.]), tensor([1., 0., 0., 1., 0., 3., 0., 4., 1., 1.]), tensor([0., 1., 1., 0., 0., 1., 0., 2., 0., 0.])], [tensor([ 4.,  8.,  5.,  3.,  3.,  8.,  0., 15., 24.,  2.]), tensor([ 25.,  40.,  82.,  40.,  45., 113.,   3., 142., 183.,  66.]), tensor([ 47.,  72., 147.,  53.,  53., 185.,   3., 241., 280., 108.])], [tensor([19., 25., 43., 16.,  9., 50.,  0., 49., 85., 26.]), tensor([ 12.,  32.,  52.,  23.,  21.,  68.,   1.,  97., 108.,  50.]), tensor([ 49.,  78., 143.,  49.,  81., 188.,   3., 213., 297., 113.])]]
    # # data_domains_train shape 1378
    # # data_domains_train shape 11
    # # data_domains_train shape 5
    # # data_domains_train shape 72
    # # data_domains_train shape 739
    # # data_domains_train shape 1068
    # # data_domains_train shape 322
    # # data_domains_train shape 464
    # # data_domains_train shape 1104
    # # data_domains_train shape 1394
    # # data_domains_train shape 1879
    # # data_domains_train shape 1890
    # gen_data_source_hete_mix("H3-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H3-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H3-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-1-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H3-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H3-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H3-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-1-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 0.5  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([19., 20., 13., 11., 12.,  7., 12., 13., 18., 14.]), tensor([13., 12., 15., 24., 20., 22., 11., 14., 25., 19.]), tensor([165., 179., 171., 170., 170., 177., 172., 162., 148., 172.])], [tensor([17., 31., 30., 35., 27., 25., 33., 27., 20., 26.]), tensor([50., 55., 40., 55., 51., 56., 57., 69., 52., 55.]), tensor([116., 143., 127., 111., 109., 119., 121.,  99., 111., 133.])], [tensor([194., 197., 185., 159., 179., 206., 190., 185., 198., 174.]), tensor([ 7., 10.,  9.,  6., 14.,  3.,  7.,  5.,  5.,  8.]), tensor([3., 4., 7., 9., 7., 6., 5., 6., 6., 6.])]]
    # # data_domains_train shape 139
    # # data_domains_train shape 175
    # # data_domains_train shape 1686
    # # data_domains_train shape 271
    # # data_domains_train shape 540
    # # data_domains_train shape 1189
    # # data_domains_train shape 1861
    # # data_domains_train shape 74
    # # data_domains_train shape 59
    # # data_domains_train shape 2000
    # # data_domains_train shape 2000
    # # data_domains_train shape 1994
    # gen_data_source_hete_mix("H3-0-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H3-0-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H3-0-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-0-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H3-0-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H3-0-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H3-0-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H3-0-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # gen_data_source_hete_mix("H1-0-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H1-0-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H1-0-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-0-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H1-0-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H1-0-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H1-0-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-0-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=float('inf') # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([86., 72., 62., 85., 67., 76., 59., 62., 55., 56.]), tensor([63., 57., 64., 60., 67., 69., 60., 60., 73., 60.]), tensor([65., 70., 58., 62., 68., 67., 78., 66., 85., 68.])], [tensor([63., 61., 63., 54., 78., 79., 78., 48., 73., 74.]), tensor([53., 52., 74., 67., 64., 55., 72., 74., 63., 71.]), tensor([69., 78., 79., 75., 70., 67., 59., 67., 65., 55.])], [tensor([67., 59., 68., 77., 54., 57., 67., 73., 74., 62.]), tensor([69., 64., 70., 72., 77., 72., 64., 61., 74., 70.]), tensor([78., 58., 55., 67., 63., 68., 64., 73., 57., 66.])]]
    # # data_domains_train shape 680
    # # data_domains_train shape 633
    # # data_domains_train shape 687
    # # data_domains_train shape 671
    # # data_domains_train shape 645
    # # data_domains_train shape 684
    # # data_domains_train shape 658
    # # data_domains_train shape 693
    # # data_domains_train shape 649
    # # data_domains_train shape 2000
    # # data_domains_train shape 2000
    # # data_domains_train shape 2000
    # gen_data_source_hete_mix("H2-0-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H2-0-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H2-0-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-0-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H2-0-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H2-0-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H2-0-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-0-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # #beta=float('inf') # Dirichlet分布的beta参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    #[[tensor([ 9.,  5.,  1., 20.,  5., 22.,  0.,  6.,  4.,  1.]), tensor([200., 120.,   0., 381., 132., 354.,  17., 230.,  75.,  32.]), tensor([58., 29.,  1., 71., 31., 98.,  2., 63., 23., 10.])], [tensor([ 80.,  48.,   1., 182.,  65., 174.,   8.,  96.,  33.,   9.]), tensor([27., 19.,  0., 69., 16., 62.,  1., 33., 11.,  4.]), tensor([109.,  82.,   1., 254., 100., 269.,  11., 139.,  62.,  35.])], [tensor([45., 35.,  0., 99., 24., 76.,  5., 53., 21.,  8.]), tensor([172.,  88.,   0., 332., 132., 334.,  14., 197.,  50.,  30.]), tensor([29., 21.,  0., 69., 21., 72.,  5., 45., 16.,  7.])]]
    # gen_data_source_hete_mix("H1-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H1-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H1-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-1-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H1-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H1-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H1-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-1-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=1.0 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([  9.,  68.,   9.,  95.,  81.,  33., 197.,  35.,  28., 103.]), tensor([  8.,  73.,   5., 104.,  76.,  34., 201.,  23.,  31., 127.]), tensor([ 12.,  88.,   7.,  82.,  73.,  31., 204.,  28.,  31., 104.])], [tensor([  5.,  65.,   8., 110.,  78.,  34., 193.,  43.,  40., 128.]), tensor([  7.,  82.,   5.,  87.,  81.,  35., 198.,  33.,  32., 101.]), tensor([  7.,  60.,   5., 115.,  73.,  32., 175.,  25.,  45.,  98.])], [tensor([  5.,  68.,   8.,  97.,  73.,  34., 197.,  26.,  33.,  91.]), tensor([  9.,  81.,   6., 124.,  67.,  30., 196.,  31.,  35.,  94.]), tensor([  6.,  76.,   7., 104.,  90.,  37., 196.,  27.,  32., 120.])]]
    # # data_domains_train shape 658
    # # data_domains_train shape 681
    # # data_domains_train shape 656
    # # data_domains_train shape 704
    # # data_domains_train shape 661
    # # data_domains_train shape 635
    # # data_domains_train shape 632
    # # data_domains_train shape 673
    # # data_domains_train shape 695
    # # data_domains_train shape 1995
    # # data_domains_train shape 2000
    # # data_domains_train shape 2000
    # gen_data_source_hete_mix("H2-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H2-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H2-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-1-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H2-1-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H2-1-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H2-1-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-1-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # #[[tensor([ 0.,  3., 26.,  2.,  3.,  9.,  9.,  6., 11., 15.]), tensor([  4.,  76., 433.,  48.,  24.,  88., 223., 175., 241., 321.]), tensor([ 2.,  8., 62., 17.,  3., 20., 42., 26., 45., 58.])], [tensor([  2.,  21., 125.,  13.,  10.,  42.,  72.,  45.,  78., 111.]), tensor([  0.,  21., 149.,  12.,   7.,  33.,  66.,  55., 112., 102.]), tensor([  2.,  40., 266.,  32.,  19.,  49., 110.,  94., 134., 178.])], [tensor([ 2.,  5., 60.,  5.,  8., 14., 32., 18., 23., 50.]), tensor([  6.,  53., 309.,  20.,  21.,  56., 122., 106., 135., 221.]), tensor([  5.,  28., 210.,  12.,  12.,  42.,  92.,  74., 106., 153.])]]
    # gen_data_source_hete_mix("H1-2-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H1-2-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H1-2-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-2-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H1-2-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H1-2-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H1-2-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-2-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=0.5 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([372., 120.,   3.,  68.,  36.,   7.,   1.,  10.,  14.,  43.]), tensor([356.,  95.,   0.,  60.,  51.,   7.,   2.,  16.,  11.,  48.]), tensor([364., 111.,   3.,  64.,  34.,  13.,   2.,  19.,  20.,  50.])], [tensor([335., 104.,   0.,  77.,  36.,  10.,   2.,  15.,  18.,  44.]), tensor([385., 115.,   2.,  55.,  31.,   8.,   4.,  15.,  15.,  48.]), tensor([382., 104.,   2.,  67.,  42.,   8.,   1.,  12.,  17.,  46.])], [tensor([380., 111.,   2.,  68.,  36.,  12.,   4.,  17.,  18.,  46.]), tensor([358., 115.,   0.,  60.,  32.,  11.,   3.,  18.,  11.,  39.]), tensor([348., 119.,   0.,  60.,  48.,  13.,   1.,  16.,  15.,  39.])]]
    # # data_domains_train shape 502
    # # data_domains_train shape 490
    # # data_domains_train shape 516
    # # data_domains_train shape 506
    # # data_domains_train shape 493
    # # data_domains_train shape 499
    # # data_domains_train shape 514
    # # data_domains_train shape 489
    # # data_domains_train shape 511
    # # data_domains_train shape 1508
    # # data_domains_train shape 1498
    # # data_domains_train shape 1514
    # gen_data_source_hete_mix("H2-2-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H2-2-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H2-2-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-2-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H2-2-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H2-2-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H2-2-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-2-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)

    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = 1.0  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([  9., 821.,  11.,  40.,   4.,  67.,   0.,  63.,   0.,   3.]), tensor([  2., 153.,   0.,   5.,   0.,  15.,   0.,  14.,   0.,   0.]), tensor([ 10., 664.,   6.,  24.,   1.,  39.,   0.,  47.,   0.,   2.])], [tensor([ 2., 55.,  1.,  5.,  0.,  3.,  0.,  4.,  0.,  0.]), tensor([  7., 750.,   2.,  21.,   5.,  61.,   0.,  72.,   0.,   1.]), tensor([ 12., 810.,   8.,  37.,   3.,  74.,   0.,  62.,   0.,   5.])], [tensor([ 2., 35.,  0.,  2.,  0.,  2.,  0.,  6.,  0.,  0.]), tensor([   9., 1034.,    7.,   42.,    4.,   97.,    0.,  101.,    0.,    5.]), tensor([  5., 527.,   4.,  25.,   1.,  42.,   0.,  49.,   0.,   1.])]]
    # # data_domains_train shape 397
    # # data_domains_train shape 189
    # # data_domains_train shape 329
    # # data_domains_train shape 70
    # # data_domains_train shape 369
    # # data_domains_train shape 401
    # # data_domains_train shape 47
    # # data_domains_train shape 465
    # # data_domains_train shape 327
    # # data_domains_train shape 915
    # # data_domains_train shape 840
    # # data_domains_train shape 839
    # gen_data_source_hete_mix("H1-3-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H1-3-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H1-3-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-3-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H1-3-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H1-3-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H1-3-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H1-3-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    
    # # 假设参数设置
    # n_clients = 3  # 客户端数量
    # n_samples_per_client = 2000  # 每个客户端的样本数
    # n_domains = 3  # 工况数量，作为域--
    # n_label_groups = 10  # 故障模式数量---对应着分类器的标签数量
    # alpha = float('inf')  # Dirichlet分布的α参数
    # beta=0.1 # Dirichlet分布的beta参数
    # client_index=gen_hete(n_clients,n_samples_per_client,n_domains,n_label_groups,alpha,beta)
    # print(client_index)
    # # [[tensor([  0.,  11.,   0.,   0.,  66.,   7., 299.,   0.,  93., 214.]), tensor([  0.,   7.,   0.,   0.,  71.,   5., 255.,   0., 102., 212.]), tensor([  0.,   3.,   0.,   0.,  59.,   9., 265.,   0., 101., 221.])], [tensor([  0.,  10.,   0.,   0.,  67.,   7., 240.,   0., 113., 208.]), tensor([  0.,   8.,   0.,   0.,  78.,   7., 270.,   0.,  92., 213.]), tensor([  0.,   5.,   0.,   0.,  76.,   7., 283.,   0.,  94., 222.])], [tensor([  0.,   8.,   0.,   0.,  72.,   8., 278.,   0.,  91., 193.]), tensor([  0.,  10.,   0.,   1.,  66.,   6., 271.,   0., 116., 204.]), tensor([  0.,   8.,   0.,   0.,  74.,   8., 267.,   0.,  91., 228.])]]
    # # data_domains_train shape 577
    # # data_domains_train shape 585
    # # data_domains_train shape 572
    # # data_domains_train shape 597
    # # data_domains_train shape 585
    # # data_domains_train shape 582
    # # data_domains_train shape 572
    # # data_domains_train shape 599
    # # data_domains_train shape 581
    # # data_domains_train shape 1734
    # # data_domains_train shape 1764
    # # data_domains_train shape 1752
    # gen_data_source_hete_mix("H2-3-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_mix("H2-3-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_mix("H2-3-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-3-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_hete_con("H2-3-Con",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[0])
    # gen_data_source_hete_con("H2-3-Con",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[1])
    # gen_data_source_hete_con("H2-3-Con",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],client_index[2])
    # gen_data_target("H2-3-Con",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    #task_name,client_id,domain_id,window_size,step,classes,train_num
    # gen_data_source("Test",0,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T1-0-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T1-0-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T1-0-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_target("T1-0-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    #类别相同，但样本数量不同
    # gen_data_source("T1-1-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],[0,100])
    # gen_data_source("T1-1-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],[100,150])
    # gen_data_source("T1-1-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],[150,200])
    # gen_data_target("T1-1-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_random("T1-2-Mix",0,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],[[0, 109], [0, 80], [0, 136], [0, 179], [0, 60], [0, 54], [0, 131], [0, 76], [0, 72], [0, 125]])
    # gen_data_source_random("T1-2-Mix",1,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],[[109, 183], [80, 180], [136, 198], [179, 193], [60, 66], [54, 181], [131, 153], [76, 81], [72, 75], [125, 159]])
    # gen_data_source_random("T1-2-Mix",2,[0,1,2],512,256,[0,1,2,3,4,5,6,7,8,9],[[183, 200], [180, 200], [198, 200], [193, 200], [66, 200], [181, 200], [153, 200], [81, 200], [75, 200], [159, 200]])
    # gen_data_target("T1-2-Mix",3,3,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T2-0-Mix",0,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T2-0-Mix",1,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T2-0-Mix",2,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_target("T2-0-Mix",3,2,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T2-1-Mix",0,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[0,100])
    # gen_data_source("T2-1-Mix",1,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[100,150])
    # gen_data_source("T2-1-Mix",2,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[150,200])
    # gen_data_target("T2-1-Mix",3,2,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_random("T2-2-Mix",0,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[0, 109], [0, 80], [0, 136], [0, 179], [0, 60], [0, 54], [0, 131], [0, 76], [0, 72], [0, 125]])
    # gen_data_source_random("T2-2-Mix",1,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[109, 183], [80, 180], [136, 198], [179, 193], [60, 66], [54, 181], [131, 153], [76, 81], [72, 75], [125, 159]])
    # gen_data_source_random("T2-2-Mix",2,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[183, 200], [180, 200], [198, 200], [193, 200], [66, 200], [181, 200], [153, 200], [81, 200], [75, 200], [159, 200]])
    # gen_data_target("T2-2-Mix",3,2,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T3-0-Mix",0,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T3-0-Mix",1,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T3-0-Mix",2,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_target("T3-0-Mix",3,1,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T3-1-Mix",0,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[0,100])
    # gen_data_source("T3-1-Mix",1,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[100,150])
    # gen_data_source("T3-1-Mix",2,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[150,200])
    # gen_data_target("T3-1-Mix",3,1,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_random("T3-2-Mix",0,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[0, 109], [0, 80], [0, 136], [0, 179], [0, 60], [0, 54], [0, 131], [0, 76], [0, 72], [0, 125]])
    # gen_data_source_random("T3-2-Mix",1,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[109, 183], [80, 180], [136, 198], [179, 193], [60, 66], [54, 181], [131, 153], [76, 81], [72, 75], [125, 159]])
    # gen_data_source_random("T3-2-Mix",2,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[183, 200], [180, 200], [198, 200], [193, 200], [66, 200], [181, 200], [153, 200], [81, 200], [75, 200], [159, 200]])
    # gen_data_target("T3-2-Mix",3,1,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T4-0-Mix",0,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T4-0-Mix",1,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T4-0-Mix",2,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_target("T4-0-Mix",3,0,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T4-1-Mix",0,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[0,100])
    # gen_data_source("T4-1-Mix",1,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[100,150])
    # gen_data_source("T4-1-Mix",2,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[150,200])
    # gen_data_target("T4-1-Mix",3,0,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source_random("T4-2-Mix",0,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[0, 109], [0, 80], [0, 136], [0, 179], [0, 60], [0, 54], [0, 131], [0, 76], [0, 72], [0, 125]])
    # gen_data_source_random("T4-2-Mix",1,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[109, 183], [80, 180], [136, 198], [179, 193], [60, 66], [54, 181], [131, 153], [76, 81], [72, 75], [125, 159]])
    # gen_data_source_random("T4-2-Mix",2,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[183, 200], [180, 200], [198, 200], [193, 200], [66, 200], [181, 200], [153, 200], [81, 200], [75, 200], [159, 200]])
    # gen_data_target("T4-2-Mix",3,0,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_dataNew("W1",0,0,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W1",1,1,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W1",2,2,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W1",3,3,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)

    # gen_dataNew("W2",1,0,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W2",2,1,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W2",3,2,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W2",0,3,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)

    # gen_dataNew("W3",0,0,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W3",2,1,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W3",3,2,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W3",1,3,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)

    # gen_dataNew("W4",0,0,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W4",1,1,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W4",3,2,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)
    # gen_dataNew("W4",2,3,1024,1024,[0,1,2,3,4,5,6,7,8,9],100)

    # gen_dataNew("T10_new",0,0,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T10_new",1,1,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T10_new",2,2,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T10_new",3,3,1024,1024,[0,1,2,3,4,5],100)

    # gen_dataNew("T20_new",0,0,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T20_new",1,1,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T20_new",2,2,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T20_new",3,3,1024,1024,[0,3,4,5],100)

    # gen_dataNew("T21_new",0,0,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T21_new",1,1,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T21_new",2,2,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T21_new",3,3,1024,1024,[0,3,4,5,6],100)

    # gen_dataNew("T22_new",0,0,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T22_new",1,1,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T22_new",2,2,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T22_new",3,3,1024,1024,[0,3,4,5,6,7],100)

    # gen_dataNew("T23_new",0,0,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T23_new",1,1,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T23_new",2,2,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T23_new",3,3,1024,1024,[0,3,4,5,6,7,8],100)

    # gen_dataNew("T24_new",0,0,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T24_new",1,1,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T24_new",2,2,1024,1024,[0,1,2,3,4,5],100)
    # gen_dataNew("T24_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T30_new",0,0,1024,1024,[0,3,4],100)
    # gen_dataNew("T30_new",1,1,1024,1024,[0,1,5,6],100)
    # gen_dataNew("T30_new",2,2,1024,1024,[0,2,7,8],100)
    # gen_dataNew("T30_new",3,3,1024,1024,[0,3,4,5,6,7,8],100)

    # gen_dataNew("T31_new",0,0,1024,1024,[0,3,4],100)
    # gen_dataNew("T31_new",1,1,1024,1024,[0,1,5,6],100)
    # gen_dataNew("T31_new",2,2,1024,1024,[0,2,7,8],100)
    # gen_dataNew("T31_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T32_new",0,0,1024,1024,[0,3,4],100)
    # gen_dataNew("T32_new",1,1,1024,1024,[0,1,3,5,6],100)
    # gen_dataNew("T32_new",2,2,1024,1024,[0,2,3,7,8],100)
    # gen_dataNew("T32_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T33_new",0,0,1024,1024,[0,3,4],100)
    # gen_dataNew("T33_new",1,1,1024,1024,[0,1,3,4,5,6],100)
    # gen_dataNew("T33_new",2,2,1024,1024,[0,2,3,4,7,8],100)
    # gen_dataNew("T33_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T34_new",0,0,1024,1024,[0,3,4,5],100)
    # gen_dataNew("T34_new",1,1,1024,1024,[0,1,3,4,5,6],100)
    # gen_dataNew("T34_new",2,2,1024,1024,[0,2,3,4,5,7,8],100)
    # gen_dataNew("T34_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T35_new",0,0,1024,1024,[0,3,4,5],100)
    # gen_dataNew("T35_new",1,1,1024,1024,[0,1,3,4,5,6],100)
    # gen_dataNew("T35_new",2,2,1024,1024,[0,2,3,4,5,6,7,8],100)
    # gen_dataNew("T35_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T36_new",0,0,1024,1024,[0,3,4,5,6,7],100)
    # gen_dataNew("T36_new",1,1,1024,1024,[0,1,3,4,5,6,7],100)
    # gen_dataNew("T36_new",2,2,1024,1024,[0,2,3,4,5,6,7,8],100)
    # gen_dataNew("T36_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T37_new",0,0,1024,1024,[0,3,4,5,6,7,8],100)
    # gen_dataNew("T37_new",1,1,1024,1024,[0,1,3,4,5,6,7,8],100)
    # gen_dataNew("T37_new",2,2,1024,1024,[0,2,3,4,5,6,7,8],100)
    # gen_dataNew("T37_new",3,3,1024,1024,[0,3,4,5,6,7,8,9],100)

    # gen_dataNew("T40_new",0,0,1024,1024,[0,1,4,5,6,7],100)
    # gen_dataNew("T40_new",1,1,1024,1024,[0,2,4,5,6,7],100)
    # gen_dataNew("T40_new",2,2,1024,1024,[0,3,4,5,6,7],100)
    # gen_dataNew("T40_new",3,3,1024,1024,[0,4,5,6,7],100)

    # gen_dataNew("T41_new",0,0,1024,1024,[0,1,4,5,6,7],100)
    # gen_dataNew("T41_new",1,1,1024,1024,[0,2,4,5,6,7],100)
    # gen_dataNew("T41_new",2,2,1024,1024,[0,3,4,5,6,7],100)
    # gen_dataNew("T41_new",3,3,1024,1024,[0,4,5,6,7,8,9],100)

    # gen_dataNew("T42_new",0,0,1024,1024,[0,1,4,5,6,7],100)
    # gen_dataNew("T42_new",1,1,1024,1024,[0,1,2,4,5,6,7],100)
    # gen_dataNew("T42_new",2,2,1024,1024,[0,1,3,4,5,6,7],100)
    # gen_dataNew("T42_new",3,3,1024,1024,[0,4,5,6,7,8,9],100)

    # gen_dataNew("T43_new",0,0,1024,1024,[0,1,2,4,5,6,7],100)
    # gen_dataNew("T43_new",1,1,1024,1024,[0,1,2,4,5,6,7],100)
    # gen_dataNew("T43_new",2,2,1024,1024,[0,1,2,3,4,5,6,7],100)
    # gen_dataNew("T43_new",3,3,1024,1024,[0,4,5,6,7,8,9],100)

    # gen_dataNew("T44_new",0,0,1024,1024,[0,1,2,3,4,5,6,7],100)
    # gen_dataNew("T44_new",1,1,1024,1024,[0,1,2,3,4,5,6,7],100)
    # gen_dataNew("T44_new",2,2,1024,1024,[0,1,2,3,4,5,6,7],100)
    # gen_dataNew("T44_new",3,3,1024,1024,[0,4,5,6,7,8,9],100)

    
    
    


    


