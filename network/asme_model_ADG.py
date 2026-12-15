import numpy as np
import torch
from torch import nn
from torch.autograd import grad
from torch import optim
import torch.nn.functional as F
from torch.autograd import Variable
from easydl import *

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32*252,128),
            )
    def forward(self,x):
        out = self.encoder(x)
        return out

class CLS(nn.Module):
    def __init__(self,n_classes):
        super(CLS,self).__init__()
        self.classifier = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1984,128),
            nn.ReLU(),
            nn.Linear(128,n_classes)
            )
    def forward(self,x):
        f_s = self.classifier(x.unsqueeze(1))
        y_s = nn.Softmax()(f_s)
        return y_s

    
class AdversarialNetwork(nn.Module):
    """Discriminator model for source domain."""

    def __init__(self):
        super(AdversarialNetwork, self).__init__()
        self.main = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3968,256),
            nn.ReLU(),
            nn.Linear(256,1),
            nn.Sigmoid()
            )
        self.grl = GradientReverseModule(lambda step: aToBSheduler(step, 0.0, 1.0, gamma=10, max_iter=2000))

    def forward(self,x):
        x_ = self.grl(x.unsqueeze(1))
        y = self.main(x_)
        return y

class Discriminator(nn.Module):
    def __init__(self, hidden_size, num_labels, rp_size=1024):
        super(Discriminator,self).__init__()
        self.features_pro = nn.Sequential(
            nn.Linear(rp_size, 1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 1),
            nn.Sigmoid(),
        )
        self.optimizer = None
        self.projection = nn.Linear(hidden_size+num_labels, rp_size, bias=False)
        with torch.no_grad():
            self.projection.weight.div_(torch.norm(self.projection.weight, keepdim=True))

    def forward(self, y, z):
        feature = z.view(z.size(0), -1)
        feature = torch.cat([feature, y], dim=1)
        feature = self.projection(feature)
        logit = self.features_pro(feature)
        return logit

class GeneDistrNet(nn.Module):
    def __init__(self, num_labels, input_size, hidden_size=4096):
        super(GeneDistrNet,self).__init__()
        self.num_labels = num_labels
        self.input_size = input_size
        self.latent_size = 4096
        self.genedistri = nn.Sequential(
            nn.Linear(input_size + self.num_labels, self.latent_size),
            nn.LeakyReLU(),
            nn.Linear(self.latent_size, hidden_size),
            nn.ReLU(),
        )
        self.initial_params()

    def initial_params(self):
        for layer in self.modules():
            if isinstance(layer,torch.nn.Linear):
                init.xavier_uniform_(layer.weight, 0.5)

    def forward(self, x, y):
        x = torch.cat([x, y], dim=1)
        x = self.genedistri(x)
        return x