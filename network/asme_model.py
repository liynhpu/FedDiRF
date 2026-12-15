import numpy as np
import torch
from torch import nn
from torch.autograd import grad
from torch import optim
import torch.nn.functional as F
from torch.autograd import Variable
from easydl import *
from torch.nn import init
from torch.nn.parameter import Parameter
Parameter.fast = None
#以下为TII结构的稍微改动
class EncoderKAT(nn.Module):
    def __init__(self):
        super(EncoderKAT, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=64, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=16, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=5, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(64*23, 256),
        )
    def forward(self,x):
        #print("x shape",x.shape)
        out = self.feature_extractor(x)
        # #print(x.view(-1).shape[0])
        # #print(kkk)
        return out

class CLSKAT(nn.Module):
    def __init__(self,n_classes):
        super(CLSKAT,self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(256, n_classes),
            nn.Softmax(dim=1)
        )
    def forward(self,x):
        x = x.view(x.size(0), -1)
        y_s = self.classifier(x)
        return y_s

class CLSPACS(nn.Module):
    def __init__(self,n_classes):
        super(CLSPACS,self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(512, n_classes),
            nn.Softmax(dim=1)
        )
    def forward(self,x):
        y_s = self.classifier(x)
        return y_s

class CLSSRPACS(nn.Module):
    def __init__(self,n_classes):
        super(CLSSRPACS,self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(256, n_classes),
            nn.Softmax(dim=1)
        )
    def forward(self,x):
        y_s = self.classifier(x)
        return y_s

class MamlKAT(nn.Module):
    def __init__(self,n_classes):
        super(MamlKAT, self).__init__()
        self.classifier = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=64, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(16),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=16, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=5, stride=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(64*23, 256),
            nn.Linear(256, n_classes),
            nn.Softmax(dim=1)
        )
    def forward(self,x):
        #print("x shape",x.shape)
        out = self.classifier(x)
        return out

class CLSSRKAT(nn.Module):
    def __init__(self,n_classes):
        super(CLSSRKAT,self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(128, n_classes),
            nn.Softmax(dim=1)
        )
    def forward(self,x):
        x = x.view(x.size(0), -1)
        # print(x.shape)
        # print(kkk)
        y_s = self.classifier(x)
        return y_s
#以下为TII和瑛瑛的结合
# class EncoderKAT(nn.Module):
#     def __init__(self):
#         super(EncoderKAT, self).__init__()
#         self.feature_extractor = nn.Sequential(
#             nn.Conv1d(in_channels=1, out_channels=16, kernel_size=64, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(16),
#             nn.MaxPool1d(kernel_size=2, stride=2),
            
#             nn.Conv1d(in_channels=16, out_channels=32, kernel_size=16, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(32),
#             nn.MaxPool1d(kernel_size=2, stride=2),
            
#             nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(64),
#             nn.MaxPool1d(kernel_size=2, stride=2),
            
#             nn.Conv1d(in_channels=64, out_channels=64, kernel_size=5, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(64),
#             nn.MaxPool1d(kernel_size=2, stride=2),

#             nn.Flatten(),
#             nn.Linear(64*23,256),
#         )
#     def forward(self,x):
#         #print("x shape",x.shape)
#         out = self.feature_extractor(x)
#         # #print(x.view(-1).shape[0])
#         # #print(kkk)
#         return out

# class CLSKAT(nn.Module):
#     def __init__(self,n_classes):
#         super(CLSKAT,self).__init__()
#         self.c1 = nn.Sequential(
#             nn.Conv1d(1, 32, kernel_size=3),
#             nn.ReLU(),
#             nn.Conv1d(32, 16, kernel_size=3),
#             nn.ReLU(),
#             nn.Flatten(),
#             )
#         self.conv_feature = 4032
#         self.c2 = nn.Sequential(
#             nn.Linear(self.conv_feature,256),
#             nn.ReLU(),
#             nn.Linear(256,n_classes)
#             )
   
#     def forward(self,x):
#         y_s = self.c1(x.unsqueeze(1))
#         y_s = self.c2(y_s)
#         y_s = nn.Softmax()(y_s)
#         return y_s
#以下TII结构
# class EncoderKAT(nn.Module):
#     def __init__(self):
#         super(EncoderKAT, self).__init__()
#         self.feature_extractor = nn.Sequential(
#             nn.Conv1d(in_channels=1, out_channels=16, kernel_size=64, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(16),
#             nn.MaxPool1d(kernel_size=2, stride=2),
            
#             nn.Conv1d(in_channels=16, out_channels=32, kernel_size=16, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(32),
#             nn.MaxPool1d(kernel_size=2, stride=2),
            
#             nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(64),
#             nn.MaxPool1d(kernel_size=2, stride=2),
            
#             nn.Conv1d(in_channels=64, out_channels=64, kernel_size=5, stride=1),
#             nn.ReLU(),
#             nn.BatchNorm1d(64),
#             nn.MaxPool1d(kernel_size=2, stride=2),
#         )
#     def forward(self,x):
#         #print("x shape",x.shape)
#         out = self.feature_extractor(x)
#         # #print(x.view(-1).shape[0])
#         # #print(kkk)
#         return out

# class CLSKAT(nn.Module):
#     def __init__(self,n_classes):
#         super(CLSKAT,self).__init__()
#         self._to_linear = 1472
#         self.classifier = nn.Sequential(
#             nn.Linear(self._to_linear, 256),
#             nn.ReLU(),
#             nn.Linear(256, n_classes),
#             nn.Softmax(dim=1)
#         )
#     def forward(self,x):
#         x = x.view(x.size(0), -1)
#         ##print("x shape",x.shape)
#         y_s = self.classifier(x)
#         return y_s
# #胡明超模型结构
# class EncoderKAT(nn.Module):
#     def __init__(self):
#         super(EncoderKAT, self).__init__()
#         self.layer = nn.Sequential(
#             # Conv1D_1 in_dim *1024 -> 16 * 1024
#             nn.Conv1d(in_channels=1,
#                       out_channels=16,
#                       kernel_size=9,
#                       stride=1,
#                       padding=4),
#             nn.ReLU(),
#             # 16 * 1024 -> 16 * 512
#             nn.MaxPool1d(kernel_size=2),
#             # 16 * 512 -> 32 * 512
#             nn.Conv1d(in_channels=16,
#                       out_channels=32,
#                       kernel_size=5,
#                       stride=1,
#                       padding=2),
#             nn.ReLU(),
#             # 32 * 512 -> 32 * 256
#             nn.MaxPool1d(kernel_size=2),
#             # 32 * 256 -> 64 * 256
#             nn.Conv1d(in_channels=32,
#                       out_channels=64,
#                       kernel_size=5,
#                       stride=1,
#                       padding=2),
#             nn.ReLU(),
#             # 64 * 256 -> 64 * 64
#             nn.MaxPool1d(kernel_size=4),
#             # 64 * 64 -> 64 * 64 , 混淆层
#             nn.Conv1d(in_channels=64,
#                       out_channels=64,
#                       kernel_size=5,
#                       stride=1,
#                       padding=2),
#             nn.ReLU(),
#             # 64 * 64 -> 64 * 16
#             nn.MaxPool1d(kernel_size=4),
#             nn.Tanh(),
#         )
#     def forward(self,x):
#         ##print("x shape",x.shape)
#         out = self.layer(x)
#         return out

# #胡明超模型结构
# class CLSKAT(nn.Module):
#     def __init__(self,n_classes):
#         super(CLSKAT,self).__init__()
#         self.conv_feature = 64 * 8
#         self.classifier = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(in_features=self.conv_feature, out_features=512),
#             nn.ReLU(),
#             nn.Dropout(),
#             nn.Linear(in_features=512, out_features=n_classes),
#             )
#         self.softmax = nn.Softmax(dim=1)
#     def forward(self,x):
#         # print("ys",x.shape)
#         # print(kkk)
#         y_s = self.classifier(x)
#         y_s = self.softmax(y_s)
#         return y_s

def sim_conv_layer(input_channel,output_channel,kernel_size=1,padding =0,use_activation = True):
    if use_activation :
        res = nn.Sequential(
                nn.Conv1d(input_channel, output_channel, kernel_size,padding= padding, bias=False),
                nn.Tanh())
    else:
        res = nn.Conv1d(input_channel, output_channel, kernel_size,padding= padding, bias=False)
    return res


class AutoEncoder(nn.Module):

    def __init__(self,inchannel,hidden_layers,latent_chan):
        super().__init__()
        layer_block = sim_conv_layer
        self.latent_size = latent_chan
        if latent_chan > 0:
            self.encode_convs = []
            self.decode_convs = []
            for i in range(len(hidden_layers)):
                h = hidden_layers[i]
                ecv = layer_block(inchannel,h,)
                dcv = layer_block(h,inchannel,use_activation = i != 0)
                inchannel = h
                self.encode_convs.append(ecv)
                self.decode_convs.append(dcv)
            self.encode_convs = nn.ModuleList(self.encode_convs)
            self.decode_convs.reverse()
            self.decode_convs = nn.ModuleList(self.decode_convs)
            self.latent_conv = layer_block(inchannel,latent_chan)
            self.latent_deconv = layer_block(latent_chan,inchannel,use_activation = (len(hidden_layers) > 0))
        else:
            self.center = nn.Parameter(torch.rand([inchannel,1,1]),True)

    def forward(self,x):
        if self.latent_size > 0:
            output = x.unsqueeze(1)
            #output = x
            for cv in self.encode_convs:
                output = cv(output)
            latent = self.latent_conv(output)
            output = self.latent_deconv(latent)
            for cv in self.decode_convs:
                output = cv(output)
            return output,latent
        else:
            return self.center,self.center

class CSSRClassifier(nn.Module):
    def __init__(self,inchannels,num_class):
        super().__init__()
        ae_hidden = []
        ae_latent = 32
        self.class_aes = []
        for i in range(num_class):
            ae = AutoEncoder(inchannels,ae_hidden,ae_latent)
            self.class_aes.append(ae)
        self.class_aes = nn.ModuleList(self.class_aes)
        # self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.useL1 = True

        #self.reduction = -1 if config['model'] == 'pcssr' else 1
        self.reduction = -1
        #self.reduction *= config['gamma']
        #公式6的参数
        self.reduction *=0.1


    def ae_error(self,rc,x):
        if self.useL1:
            # return torch.sum(torch.abs(rc-x) * self.reduction,dim=1,keepdim=True)
            return torch.norm(rc - x,p = 1,dim = 1,keepdim=True) * self.reduction
        else:
            return torch.norm(rc - x,p = 2,dim = 1,keepdim=True) ** 2 * self.reduction

    clip_len = 100

    def forward(self,x):
        cls_ers = []
        for i in range(len(self.class_aes)):
            rc,lt = self.class_aes[i](x)
            cls_er = self.ae_error(rc,x)
            if CSSRClassifier.clip_len > 0:
                cls_er = torch.clamp(cls_er,-CSSRClassifier.clip_len,CSSRClassifier.clip_len)
            cls_ers.append(cls_er)
        logits = torch.cat(cls_ers,dim=1)
        return logits
class Linear_fw(nn.Linear):
    def __init__(self, in_features, out_features):
        super(Linear_fw, self).__init__(in_features, out_features)

    def forward(self, x):
        if self.weight.fast is not None and self.bias.fast is not None:
            out = F.linear(x, self.weight.fast,
                           self.bias.fast)
        else:
            out = super(Linear_fw, self).forward(x)
        return out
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
class ClsARPL(nn.Module):
    def __init__(self,n_classes):
        super(ClsARPL,self).__init__()
        self.classifier = nn.Linear(128,n_classes)
    def forward(self,x):
        f_s = self.classifier(x)
        y_s = nn.Softmax()(f_s)
        return y_s
class EncoderSSR(nn.Module):
    def __init__(self):
        super(EncoderSSR, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=3),
            nn.ReLU(),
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
class CLSOpen(nn.Module):
    def __init__(self,n_classes):
        super(CLSOpen,self).__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1984,128),
            nn.ReLU()
            )
        self.classifier=Linear_fw(128,n_classes)
        self.b_classifier=Linear_fw(128,n_classes*2)
        nn.init.xavier_uniform_(self.classifier.weight, .1)
        nn.init.constant_(self.classifier.bias, 0.)
        nn.init.xavier_uniform_(self.b_classifier.weight, .1)
        nn.init.constant_(self.b_classifier.bias, 0.)
    # def forward(self,x):
    #     f_s = self.net(x.unsqueeze(1))
    #     f_s = self.classifier(f_s)
    #     y_s = nn.Softmax()(f_s)
    #     return y_s
    # def b_forward(self, x):
    #     f_s = self.net(x.unsqueeze(1))
    #     y_s = self.b_classifier(f_s)
    #     return y_s
    def forward(self, x):
        f_s = self.net(x.unsqueeze(1))
        y_s_1 = self.classifier(f_s)
        y_s_1 = nn.Softmax()(f_s)
        y_s_2 = self.b_classifier(f_s)
        return y_s_1, y_s_2

class CLSSR(nn.Module):
    def __init__(self,n_classes):
        super(CLSSR,self).__init__()
        self.classifier = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(960,128),
            nn.ReLU(),
            nn.Linear(128,n_classes)
            )
    def forward(self,x):
        ##print("x.shape",x.shape)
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

class DisARPL(nn.Module):
    def __init__(self, hidden_size, rp_size=1024):
        super(DisARPL,self).__init__()
        self.features_pro = nn.Sequential(
            nn.Linear(hidden_size, rp_size, bias=False),
            nn.Linear(rp_size, 1024),
            nn.LeakyReLU(),
            nn.Linear(1024, 1),
            nn.Sigmoid(),
        )
    def forward(self, z):
        feature = z.view(z.size(0), -1)
        logit = self.features_pro(feature)
        return logit

class GeneARPL(nn.Module):

    def __init__(self, input_size, hidden_size=128):
        super(GeneARPL, self).__init__()
        self.input_size = input_size
        self.latent_size = 1024
        self.genedistri = nn.Sequential(
            nn.Linear(input_size, self.latent_size),
            nn.LeakyReLU(),
            nn.Linear(self.latent_size, hidden_size),
            nn.ReLU(),
        )
        self.initial_params()

    def initial_params(self):
        for layer in self.modules():
            if isinstance(layer, torch.nn.Linear):
                init.xavier_uniform_(layer.weight, 0.5)

    def forward(self, x):
        x = self.genedistri(x)
        return x

class GeneDistrNet(nn.Module):

    def __init__(self, num_labels, input_size, hidden_size=128):
        super(GeneDistrNet, self).__init__()
        self.num_labels = num_labels
        self.input_size = input_size
        self.latent_size = 1024
        self.genedistri = nn.Sequential(
            nn.Linear(input_size + self.num_labels, self.latent_size),
            nn.LeakyReLU(),
            nn.Linear(self.latent_size, hidden_size),
            nn.ReLU(),
        )
        self.initial_params()

    def initial_params(self):
        for layer in self.modules():
            if isinstance(layer, torch.nn.Linear):
                init.xavier_uniform_(layer.weight, 0.5)

    def forward(self, x, y):
        x = torch.cat([x, y], dim=1)
        x = self.genedistri(x)
        return x

class FeatureFADGN(nn.Module):
    def __init__(self):
        super(FeatureFADGN, self).__init__()
        self.feature = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 64, kernel_size=15,stride=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=15,stride=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=15,stride=2),
            nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Flatten(),
            nn.Linear(768,1024),
            nn.ReLU(),
            nn.Linear(1024,512),
            nn.ReLU(),
            )
    def forward(self,x):
        out = self.feature(x)
        return out

class ClassifierFADGN(nn.Module):
    def __init__(self,n_classes):
        super(ClassifierFADGN,self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(512,n_classes),
            nn.Softmax(),
            )
    def forward(self,x):
        y_s = self.classifier(x)
        return y_s
