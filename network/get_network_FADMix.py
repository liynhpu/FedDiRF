from network.asme_model import *
from torch import optim
from tensorboardX import SummaryWriter
import torch.backends.cudnn as cudnn
from easydl import *
from network import ResNet

#0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域特征提取器 5 领域分类器
def GetNetworkFADMix(args, pretrained=True, **kwargs):
    #model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    #域012的标签分类器
    cls_domain0 = nn.DataParallel(CLS(args.num_classes).cuda()).train(pretrained)
    cls_domain1 = nn.DataParallel(CLS(args.num_classes).cuda()).train(pretrained)
    cls_domain2 = nn.DataParallel(CLS(args.num_classes).cuda()).train(pretrained)
    generator=nn.DataParallel(GeneDistrNet(num_labels=args.num_classes,input_size=args.gen_input_size).cuda()).train(pretrained)
    discriminator=nn.DataParallel(Discriminator(128,args.num_classes).cuda()).train(pretrained)
    #领域特征提取器和领域分类器
    domain_fe = nn.DataParallel(Encoder().cuda()).train(pretrained)
    domain_cls = nn.DataParallel(CLS(args.num_domains).cuda()).train(pretrained)
    return [feature_extractor,[cls_domain0,cls_domain1,cls_domain2],generator,discriminator,domain_fe,domain_cls]

#0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域特征提取器 5 领域分类器
def GetNetworkFADMixKAT(args, pretrained=True, **kwargs):
    #model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    #域012的标签分类器
    cls_domain0 = nn.DataParallel(CLSKAT(args.num_classes).cuda()).train(pretrained)
    cls_domain1 = nn.DataParallel(CLSKAT(args.num_classes).cuda()).train(pretrained)
    cls_domain2 = nn.DataParallel(CLSKAT(args.num_classes).cuda()).train(pretrained)
    generator=nn.DataParallel(GeneDistrNet(num_labels=args.num_classes,input_size=args.gen_input_size,hidden_size=args.gen_input_size).cuda()).train(pretrained)
    discriminator=nn.DataParallel(Discriminator(256,args.num_classes).cuda()).train(pretrained)
    #领域特征提取器和领域分类器
    domain_fe = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    domain_cls = nn.DataParallel(CLSKAT(args.num_domains).cuda()).train(pretrained)
    return [feature_extractor,[cls_domain0,cls_domain1,cls_domain2],generator,discriminator,domain_fe,domain_cls]

def GetNetworkFADMixPACS(args, pretrained=True, **kwargs):
    #model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = ResNet.resnet18(pretrained=pretrained, num_classes=args.num_classes, **kwargs).cuda()
    #域012的标签分类器
    cls_domain0 = nn.DataParallel(CLSPACS(args.num_classes).cuda()).train(pretrained)
    cls_domain1 = nn.DataParallel(CLSPACS(args.num_classes).cuda()).train(pretrained)
    cls_domain2 = nn.DataParallel(CLSPACS(args.num_classes).cuda()).train(pretrained)
    generator=nn.DataParallel(GeneDistrNet(num_labels=args.num_classes,input_size=args.gen_input_size,hidden_size=args.gen_input_size).cuda()).train(pretrained)
    discriminator=nn.DataParallel(Discriminator(args.gen_input_size,args.num_classes).cuda()).train(pretrained)
    #领域特征提取器和领域分类器
    domain_fe = ResNet.resnet18(pretrained=pretrained, num_classes=args.num_classes, **kwargs).cuda()
    domain_cls = nn.DataParallel(CLSPACS(args.num_domains).cuda()).train(pretrained)
    return [feature_extractor,[cls_domain0,cls_domain1,cls_domain2],generator,discriminator,domain_fe,domain_cls]
