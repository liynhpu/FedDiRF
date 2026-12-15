import os
from sklearn.utils import shuffle
import torch
import numpy as np

from torchvision import datasets, transforms
import torch.utils.data as data
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter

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
        print('data shape {}'.format(self.data.shape))
        self.data = self.data[:, np.newaxis, :]
        # self.data = self.data.transpose((0,3,1,2))
        print('load data from {} into shape {}'.format(os.path.join(self.root_dir, 'data_features_train.npy'), self.data.shape))
        print('load targets from {} into shape {}'.format(os.path.join(self.root_dir, 'data_labels_train.npy'), self.targets.shape))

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

    bearing_dataset = BearingDataset1D(root=rootdir,
                                   transform=None)
    classes = bearing_dataset.targets
    freq = Counter(classes)
    class_weight = {x : 1.0 / freq[x] for x in freq}

    source_weights = [class_weight[x] for x in bearing_dataset.targets]
    sampler = WeightedRandomSampler(source_weights, len(bearing_dataset.targets))
    bearing_data_loader = torch.utils.data.DataLoader(
        dataset=bearing_dataset,
        batch_size=batch_size,
        sampler = sampler,
        drop_last=True)

    return bearing_data_loader, bearing_dataset.classes

def get_raw_1d_target(rootdir, batch_size):

    bearing_dataset = BearingDataset1D(root=rootdir,
                                   transform=None)
    bearing_data_loader = torch.utils.data.DataLoader(
        dataset=bearing_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True)

    return bearing_data_loader, bearing_dataset.classes

def get_source_and_target(rootdir1,rootdir2,rootdir3,rootdir4,batch_size):
    bearing_dataset1 = BearingDataset1D(root=rootdir1,
                                   transform=None)
    bearing_dataset2 = BearingDataset1D(root=rootdir2,
                                   transform=None)
    bearing_dataset3 = BearingDataset1D(root=rootdir3,
                                   transform=None)
    bearing_dataset4 = BearingDataset1D(root=rootdir4,
                                   transform=None)

    classes1 = bearing_dataset1.targets

    classes2 = bearing_dataset2.targets

    classes3 = bearing_dataset3.targets
    classes = []
    classes.extend(classes1)
    classes.extend(classes2)
    classes.extend(classes3)
    freq = Counter(classes)

    class_weight = {x : 1.0 / freq[x] for x in freq}

    source_weights1 = [class_weight[x] for x in bearing_dataset1.targets]
    source_weights2 = [class_weight[x] for x in bearing_dataset2.targets]
    source_weights3 = [class_weight[x] for x in bearing_dataset3.targets]

    sampler1 = WeightedRandomSampler(source_weights1, len(bearing_dataset1.targets))
    sampler2 = WeightedRandomSampler(source_weights2, len(bearing_dataset2.targets))
    sampler3 = WeightedRandomSampler(source_weights3, len(bearing_dataset3.targets))

    bearing_data_loader1 = torch.utils.data.DataLoader(
        dataset=bearing_dataset1,
        batch_size=batch_size,
        sampler = sampler1,
        drop_last=True)
    bearing_data_loader2 = torch.utils.data.DataLoader(
        dataset=bearing_dataset2,
        batch_size=batch_size,
        sampler = sampler2,
        drop_last=True)
    bearing_data_loader3 = torch.utils.data.DataLoader(
        dataset=bearing_dataset3,
        batch_size=batch_size,
        sampler = sampler3,
        drop_last=True)
    bearing_data_loader4 = torch.utils.data.DataLoader(
        dataset=bearing_dataset4,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True)
    return bearing_data_loader1,bearing_data_loader2,bearing_data_loader3,bearing_data_loader4