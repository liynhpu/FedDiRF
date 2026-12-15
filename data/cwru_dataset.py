import os
from sklearn.utils import shuffle
import torch
import numpy as np

from torchvision import datasets, transforms
import torch.utils.data as data
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter
from sklearn.model_selection import train_test_split

class BearingDataset1DSource(data.Dataset):

    def __init__(self, data,targets, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        #self.root_dir = root
        self.transform = transform
        self.data = data
        self.targets = targets
        # self.data = np.load(os.path.join(self.root_dir, 'data_features.npy')).astype(np.float32)
        # self.targets = np.load(os.path.join(self.root_dir, 'data_labels.npy')).astype(np.uint8)

        # if "3HP" in self.root_dir:
        #     self.data = np.load(self.root_dir.replace('/_',"/data_features_")+".npy").astype(np.float32)
        #     self.targets = np.load(self.root_dir.replace('/_',"/data_labels_")+".npy").astype(np.float32)
        # else:
        
        # print('data shape {}'.format(self.data.shape))
        # print('load data from {} into shape {}'.format(os.path.join(self.root_dir, 'data_features_train.npy'), self.data.shape))
        # print('load targets from {} into shape {}'.format(os.path.join(self.root_dir, 'data_labels_train.npy'), self.targets.shape))
        classes = np.unique(self.targets)
        classes.sort()
        self.classes = classes
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, target = self.data[idx], int(self.targets[idx])

        if self.transform is not None:
            img = self.transform(img)

        return img, target

class BearingDataset1D(data.Dataset):

    def __init__(self, root, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.root_dir = root
        self.transform = transform

        # self.data = np.load(os.path.join(self.root_dir, 'data_features.npy')).astype(np.float32)
        # self.targets = np.load(os.path.join(self.root_dir, 'data_labels.npy')).astype(np.uint8)

        # if "3HP" in self.root_dir:
        #     self.data = np.load(self.root_dir.replace('/_',"/data_features_")+".npy").astype(np.float32)
        #     self.targets = np.load(self.root_dir.replace('/_',"/data_labels_")+".npy").astype(np.float32)
        # else:
        self.data = np.load(os.path.join(self.root_dir, 'data_features_train.npy')).astype(np.float32)
        self.targets = np.load(os.path.join(self.root_dir, 'data_labels_train.npy')).astype(np.uint8)
        # print('data shape {}'.format(self.data.shape))
        self.data = self.data[:, np.newaxis, :]
        # self.data = self.data.transpose((0,3,1,2))
        # print('load data from {} into shape {}'.format(os.path.join(self.root_dir, 'data_features_train.npy'), self.data.shape))
        # print('load targets from {} into shape {}'.format(os.path.join(self.root_dir, 'data_labels_train.npy'), self.targets.shape))

        classes = np.unique(self.targets)
        classes.sort()
        self.classes = classes

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, target = self.data[idx], int(self.targets[idx])

        if self.transform is not None:
            img = self.transform(img)

        return img, target

def get_raw_1d_source(rootdir, batch_size):
    data = np.load(os.path.join(rootdir, 'data_features_train.npy')).astype(np.float32)
    targets = np.load(os.path.join(rootdir, 'data_labels_train.npy')).astype(np.uint8)
    data = data[:, np.newaxis, :]
    x_train,x_test,y_train,y_test=train_test_split(data,targets,test_size=0,random_state=0)
    # print(x_train.shape,y_train.shape,x_test.shape,y_test.shape)
    bearing_dataset_train = BearingDataset1DSource(x_train,y_train,
                                   transform=None)
    bearing_dataset_test = BearingDataset1DSource(x_test,y_test,
                                   transform=None)

    freq_train = Counter(bearing_dataset_train.targets)
    class_weight_train = {x : 1.0 / freq_train[x] for x in freq_train}

    source_weights_train = [class_weight_train[x] for x in bearing_dataset_train.targets]
    sampler_train = WeightedRandomSampler(source_weights_train, len(bearing_dataset_train.targets))

    freq_test = Counter(bearing_dataset_test.targets)
    class_weight_test = {x : 1.0 / freq_test[x] for x in freq_test}

    source_weights_test = [class_weight_test[x] for x in bearing_dataset_test.targets]
    sampler_test = WeightedRandomSampler(source_weights_test, len(bearing_dataset_test.targets))
    bearing_data_loader_train = torch.utils.data.DataLoader(
        dataset=bearing_dataset_train,
        batch_size=batch_size,
        sampler = sampler_train,
        drop_last=True)
    bearing_data_loader_test = torch.utils.data.DataLoader(
        dataset=bearing_dataset_test,
        batch_size=batch_size,
        sampler = sampler_test,
        drop_last=True)

    return bearing_data_loader_train, bearing_data_loader_test

def get_raw_1d_source_meta(rootdir, batch_size):
    data_support = np.load(os.path.join(rootdir, 'data_features_train_support.npy')).astype(np.float32)
    targets_support = np.load(os.path.join(rootdir, 'data_labels_train_support.npy')).astype(np.uint8)
    data_query = np.load(os.path.join(rootdir, 'data_features_train_query.npy')).astype(np.float32)
    targets_query = np.load(os.path.join(rootdir, 'data_labels_train_query.npy')).astype(np.uint8)
    data_support = data_support[:, np.newaxis, :]
    x_train_support,x_test_support,y_train_support,y_test_support=train_test_split(data_support,targets_support,test_size=0.1,random_state=0)
    # print(x_train.shape,y_train.shape,x_test.shape,y_test.shape)
    bearing_dataset_train_support = BearingDataset1DSource(x_train_support,y_train_support,
                                   transform=None)
    bearing_dataset_test_support = BearingDataset1DSource(x_test_support,y_test_support,
                                   transform=None)

    freq_train_support = Counter(bearing_dataset_train_support.targets)
    class_weight_train_support = {x : 1.0 / freq_train_support[x] for x in freq_train_support}

    source_weights_train_support = [class_weight_train_support[x] for x in bearing_dataset_train_support.targets]
    sampler_train_support = WeightedRandomSampler(source_weights_train_support, len(bearing_dataset_train_support.targets))

    freq_test_support = Counter(bearing_dataset_test_support.targets)
    class_weight_test_support = {x : 1.0 / freq_test_support[x] for x in freq_test_support}

    source_weights_test_support = [class_weight_test_support[x] for x in bearing_dataset_test_support.targets]
    sampler_test_support = WeightedRandomSampler(source_weights_test_support, len(bearing_dataset_test_support.targets))
    bearing_data_loader_train_support = torch.utils.data.DataLoader(
        dataset=bearing_dataset_train_support,
        batch_size=batch_size,
        sampler = sampler_train_support,
        drop_last=True)
    bearing_data_loader_test_support = torch.utils.data.DataLoader(
        dataset=bearing_dataset_test_support,
        batch_size=batch_size,
        sampler = sampler_test_support,
        drop_last=True)
    
    #以下为query
    data_query = data_query[:, np.newaxis, :]
    x_train_query,x_test_query,y_train_query,y_test_query=train_test_split(data_query,targets_query,test_size=0.1,random_state=0)
    # print(x_train.shape,y_train.shape,x_test.shape,y_test.shape)
    bearing_dataset_train_query = BearingDataset1DSource(x_train_query,y_train_query,
                                   transform=None)
    bearing_dataset_test_query = BearingDataset1DSource(x_test_query,y_test_query,
                                   transform=None)

    freq_train_query = Counter(bearing_dataset_train_query.targets)
    class_weight_train_query = {x : 1.0 / freq_train_query[x] for x in freq_train_query}

    source_weights_train_query = [class_weight_train_query[x] for x in bearing_dataset_train_query.targets]
    sampler_train_query = WeightedRandomSampler(source_weights_train_query, len(bearing_dataset_train_query.targets))

    freq_test_query = Counter(bearing_dataset_test_query.targets)
    class_weight_test_query = {x : 1.0 / freq_test_query[x] for x in freq_test_query}

    source_weights_test_query = [class_weight_test_query[x] for x in bearing_dataset_test_query.targets]
    sampler_test_query = WeightedRandomSampler(source_weights_test_query, len(bearing_dataset_test_query.targets))
    bearing_data_loader_train_query = torch.utils.data.DataLoader(
        dataset=bearing_dataset_train_query,
        batch_size=batch_size,
        sampler = sampler_train_query,
        drop_last=True)
    bearing_data_loader_test_query = torch.utils.data.DataLoader(
        dataset=bearing_dataset_test_query,
        batch_size=batch_size,
        sampler = sampler_test_query,
        drop_last=True)

    return bearing_data_loader_train_support, bearing_data_loader_train_query

def get_raw_1d_target(rootdir, batch_size):

    bearing_dataset = BearingDataset1D(root=rootdir,
                                   transform=None)
    bearing_data_loader = torch.utils.data.DataLoader(
        dataset=bearing_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True)

    return bearing_data_loader, bearing_dataset.classes