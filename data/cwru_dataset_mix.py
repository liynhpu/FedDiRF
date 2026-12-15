import os
from sklearn.utils import shuffle
import torch
import numpy as np

from torchvision import datasets, transforms
import torch.utils.data as data
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter
from sklearn.model_selection import train_test_split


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
        self.data = np.load(os.path.join(self.root_dir, 'data_features_train.npy')).astype(np.float32)
        self.targets = np.load(os.path.join(self.root_dir, 'data_labels_train.npy')).astype(np.uint8)
        self.domains = np.load(os.path.join(self.root_dir, 'data_domains_train.npy')).astype(np.uint8)
        self.data = self.data[:, np.newaxis, :]
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, target, domain = self.data[idx], int(self.targets[idx]),int(self.domains[idx])

        if self.transform is not None:
            img = self.transform(img)

        return img, target,domain


def get_raw_1d_mix_target(rootdir, batch_size):
    bearing_dataset = BearingDataset1D(root=rootdir,
                                   transform=None)
    bearing_data_loader = torch.utils.data.DataLoader(
        dataset=bearing_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True)

    return bearing_data_loader


class BearingDataset1DSource(data.Dataset):

    def __init__(self, root, domain, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.root_dir = root
        self.transform = transform
        self.domain=domain
        self.data = np.load(os.path.join(self.root_dir, 'data_features_train_'+str(self.domain)+'.npy')).astype(np.float32)
        self.targets = np.load(os.path.join(self.root_dir, 'data_labels_train_'+str(self.domain)+'.npy')).astype(np.uint8)
        self.domains = np.load(os.path.join(self.root_dir, 'data_domains_train_'+str(self.domain)+'.npy')).astype(np.uint8)
        # print(self.data)
        if len(self.data) != 0:
            self.data = self.data[:, np.newaxis, :]
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, target, domain = self.data[idx], int(self.targets[idx]),int(self.domains[idx])

        if self.transform is not None:
            img = self.transform(img)

        return img, target,domain

def get_raw_1d_mix_source(rootdir, batch_size):
    bearing_data_loader=[]
    for i in range(3):
        bearing_dataset = BearingDataset1DSource(root=rootdir,domain=i,
                                   transform=None)
        if (len(bearing_dataset.data)!=0):
            bearing_data_loader.append(torch.utils.data.DataLoader(
                dataset=bearing_dataset,
                batch_size=batch_size,
                shuffle=True,
                drop_last=True))
        else:
            bearing_data_loader.append(0)

    return bearing_data_loader
