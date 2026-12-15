#该预处理方法为4个客户端012为源域，3为目标域；
#源域0 包含work condition 012的类别[0,3,4]的0-50样本
#源域1 包含work condition 012类别[0,1,5,6]的50-100样本
#源域2 包含work condition 012类别[0,2,7,8]的100-150样本
#目标域3 包含work condition 0123类别[0,3,4,5,6,7,8]的150-200样本
    # gen_data_source("Mix2",0,512,256,[0,3,4],50)
    # gen_data_source("Mix2",1,512,256,[0,1,5,6],50)
    # gen_data_source("Mix2",2,512,256,[0,2,7,8],50)
    # gen_data_target("Mix2",3,512,256,[0,3,4,5,6,7,8],50)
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

def gen_dataNew(task_name,work_condition,source_id,window_size,step,classes,train_num):
    hp_samples_train = []
    hp_labels_train = []
    path = f"/path/to/FedDiRF/CWRU_Data/{work_condition}HP/"
    for file in os.listdir(path):
        name = file.split('.')[0].split('_')[-1]
        if name == "97" or name =="98" or name=="99":
            name = 'X0'+name+'_DE_time'
        else:
            name = 'X'+name+'_DE_time'
        data = io.loadmat(path+file)[name].flatten()
        samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()
        print("samples.shape",samples.shape)
        if 'normal' in file:
            if 0 in classes:
                hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                #hp_samples_train.append(samples)
                for sample in samples[:train_num]:
                    #fft_y=np.abs(fft(sample))
                    hp_samples_train.append(sample)
        elif 'B007' in file:
            if 1 in classes:
                hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif 'B014' in file:
            if 2 in classes:
                hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif 'B021' in file:
            if 3 in classes:
                hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif 'IR007' in file:
            if 4 in classes:
                hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif 'IR014' in file:
            if 5 in classes:
                hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif 'IR021' in file:
            if 6 in classes:
                hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif "OR007" in file:
            if 7 in classes:
                hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif 'OR014' in file:
            if 8 in classes:
                hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)
        elif "OR021" in file:
            if 9 in classes:
                hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                for sample in samples[:train_num]:
                    hp_samples_train.append(sample)

    if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")

    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)


def gen_data_source(task_name,source_id,window_size,step,classes,train_num):
    hp_samples_train = []
    hp_labels_train = []
    paths=[]
    for i in range(3):
        print("i的值为",i)
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{i}HP/")
    #print("path",path)
    for i in range(3):
        path=paths[i]
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[source_id*train_num:(source_id+1)*train_num]
            #print("samples shape",samples.shape)
            if 'normal' in file:
                if 0 in classes:
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                if 1 in classes:
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                if 2 in classes:
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                if 3 in classes:
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                if 4 in classes:
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                if 5 in classes:
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                if 6 in classes:
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                if 7 in classes:
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                if 8 in classes:
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                if 9 in classes:
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])

    if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    print("hp_samples_train shape",len(hp_samples_train))
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)

def gen_data_target(task_name,source_id,window_size,step,classes,train_num):
    hp_samples_train = []
    hp_labels_train = []
    paths=[]
    for i in range(4):
        print("i的值为",i)
        paths.append(f"/path/to/FedDiRF/CWRU_Data/{i}HP/")
    #print("path",path)
    for i in range(4):
        path=paths[i]
        for file in os.listdir(path):
            name = file.split('.')[0].split('_')[-1]
            if name == "97" or name =="98" or name=="99":
                name = 'X0'+name+'_DE_time'
            else:
                name = 'X'+name+'_DE_time'
            data = io.loadmat(path+file)[name].flatten()
            samples = torch.FloatTensor(data).unfold(0,window_size,step).numpy()[source_id*train_num:(source_id+1)*train_num]
            #print("samples shape",samples.shape)
            if 'normal' in file:
                if 0 in classes:
                    hp_labels_train.extend(np.array([0 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B007' in file:
                if 1 in classes:
                    hp_labels_train.extend(np.array([1 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B014' in file:
                if 2 in classes:
                    hp_labels_train.extend(np.array([2 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'B021' in file:
                if 3 in classes:
                    hp_labels_train.extend(np.array([3 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR007' in file:
                if 4 in classes:
                    hp_labels_train.extend(np.array([4 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR014' in file:
                if 5 in classes:
                    hp_labels_train.extend(np.array([5 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'IR021' in file:
                if 6 in classes:
                    hp_labels_train.extend(np.array([6 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR007" in file:
                if 7 in classes:
                    hp_labels_train.extend(np.array([7 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif 'OR014' in file:
                if 8 in classes:
                    hp_labels_train.extend(np.array([8 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])
            elif "OR021" in file:
                if 9 in classes:
                    hp_labels_train.extend(np.array([9 for _ in range(train_num)]))
                    for sample in samples[:train_num]:
                        fft_y=np.abs(fft(sample))
                        hp_samples_train.append(fft_y[:int(fft_y.shape[0]/2)])

    if not os.path.exists(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/"):
        os.makedirs(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/")
    print("hp_samples_train shape",len(hp_samples_train))
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_features_train.npy",hp_samples_train)
    np.save(f"/path/to/FedDiRF/CWRU/{task_name}/{source_id}/data_labels_train.npy",hp_labels_train)

if __name__ == "__main__":
    #task_name,source_id,window_size,step,classes,train_num
    gen_data_source("Mix3",0,512,256,[0,3,4],50)
    gen_data_source("Mix3",1,512,256,[0,1,5,6],50)
    gen_data_source("Mix3",2,512,256,[0,2,7,8],50)
    gen_data_target("Mix3",3,512,256,[0,3,4,5,6,7,8],50)

    # gen_dataNew("T30_new",0,0,1024,1024,[0,3,4],100)
    # gen_dataNew("T30_new",1,1,1024,1024,[0,1,5,6],100)
    # gen_dataNew("T30_new",2,2,1024,1024,[0,2,7,8],100)
    # gen_dataNew("T30_new",3,3,1024,1024,[0,3,4,5,6,7,8],100)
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

    
    
    


    


