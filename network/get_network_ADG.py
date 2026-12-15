from network.asme_model import Encoder,CLS,AdversarialNetwork
from torch import optim
from tensorboardX import SummaryWriter
import torch.backends.cudnn as cudnn
from easydl import *


def GetNetwork(args, num_classes, pretrained=True, **kwargs):
    #model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLS(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier

def GetNetworkADG(args, num_classes, pretrained=True, **kwargs):
    #model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLS(num_classes).cuda()).train(pretrained)
    generator=nn.DataParallel(GeneDistrNet(num_labels=num_classes,input_size=args.gen_input_size).cuda()).train(pretrained)
    discriminator=nn.DataParallel(Discriminator().cuda()).train(pretrained)
    return feature_extractor, classifier,generator,discriminator