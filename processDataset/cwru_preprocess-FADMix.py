#用于自己的实验(FADMix)，命名方式为T{1-4}-Mix
#每个clinet的每个域都存一个文件
#该预处理方法为4个客户端012为源域，3为目标域；
#源域0 包含work condition 012的类别0-9的0-66样本
#源域1 包含work condition 012类别0-9的66-132样本
#源域2 包含work condition 012类别0-9的132-198样本
#目标域3 包含work condition 3类别0-9的0-200样本
#每个样本包含2个标签，一个类别标签，一个域标签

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
    gen_data_source_random("T2-2-Mix",0,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[0, 109], [0, 80], [0, 136], [0, 179], [0, 60], [0, 54], [0, 131], [0, 76], [0, 72], [0, 125]])
    gen_data_source_random("T2-2-Mix",1,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[109, 183], [80, 180], [136, 198], [179, 193], [60, 66], [54, 181], [131, 153], [76, 81], [72, 75], [125, 159]])
    gen_data_source_random("T2-2-Mix",2,[0,1,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[183, 200], [180, 200], [198, 200], [193, 200], [66, 200], [181, 200], [153, 200], [81, 200], [75, 200], [159, 200]])
    gen_data_target("T2-2-Mix",3,2,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T3-0-Mix",0,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T3-0-Mix",1,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T3-0-Mix",2,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_target("T3-0-Mix",3,1,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T3-1-Mix",0,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[0,100])
    # gen_data_source("T3-1-Mix",1,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[100,150])
    # gen_data_source("T3-1-Mix",2,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[150,200])
    # gen_data_target("T3-1-Mix",3,1,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    gen_data_source_random("T3-2-Mix",0,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[0, 109], [0, 80], [0, 136], [0, 179], [0, 60], [0, 54], [0, 131], [0, 76], [0, 72], [0, 125]])
    gen_data_source_random("T3-2-Mix",1,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[109, 183], [80, 180], [136, 198], [179, 193], [60, 66], [54, 181], [131, 153], [76, 81], [72, 75], [125, 159]])
    gen_data_source_random("T3-2-Mix",2,[0,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[183, 200], [180, 200], [198, 200], [193, 200], [66, 200], [181, 200], [153, 200], [81, 200], [75, 200], [159, 200]])
    gen_data_target("T3-2-Mix",3,1,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T4-0-Mix",0,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T4-0-Mix",1,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_source("T4-0-Mix",2,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],66)
    # gen_data_target("T4-0-Mix",3,0,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    # gen_data_source("T4-1-Mix",0,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[0,100])
    # gen_data_source("T4-1-Mix",1,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[100,150])
    # gen_data_source("T4-1-Mix",2,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[150,200])
    # gen_data_target("T4-1-Mix",3,0,512,256,[0,1,2,3,4,5,6,7,8,9],200)
    gen_data_source_random("T4-2-Mix",0,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[0, 109], [0, 80], [0, 136], [0, 179], [0, 60], [0, 54], [0, 131], [0, 76], [0, 72], [0, 125]])
    gen_data_source_random("T4-2-Mix",1,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[109, 183], [80, 180], [136, 198], [179, 193], [60, 66], [54, 181], [131, 153], [76, 81], [72, 75], [125, 159]])
    gen_data_source_random("T4-2-Mix",2,[1,2,3],512,256,[0,1,2,3,4,5,6,7,8,9],[[183, 200], [180, 200], [198, 200], [193, 200], [66, 200], [181, 200], [153, 200], [81, 200], [75, 200], [159, 200]])
    gen_data_target("T4-2-Mix",3,0,512,256,[0,1,2,3,4,5,6,7,8,9],200)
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

    
    
    


    


