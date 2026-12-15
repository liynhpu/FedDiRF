from network.asme_model import *
from torch import optim
from tensorboardX import SummaryWriter
import torch.backends.cudnn as cudnn
from easydl import *
from loss.ARPLoss import ARPLoss
from network import ResNet


def GetNetwork(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLS(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier


def GetNetworkKAT(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSKAT(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier


def GetNetworkPACS(args, num_classes, pretrained=True, **kwargs):
    feature_extractor = ResNet.resnet18(
        pretrained=pretrained, num_classes=num_classes, **kwargs
    ).cuda()
    # feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSPACS(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier


def GetNetworkMamlKAT(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    # feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    classifier = nn.DataParallel(MamlKAT(num_classes).cuda()).train(pretrained)
    return classifier


def GetNetworkSR(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSSR(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier


def GetNetworkSRKAT(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSSRKAT(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier


def GetNetworkSRPACS(args, num_classes, pretrained=True, **kwargs):
    feature_extractor = ResNet.resnet18(
        pretrained=pretrained, num_classes=num_classes, **kwargs
    ).cuda()
    # feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSSRPACS(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier


def GetNetworkSRVLCS(args, num_classes, pretrained=True, **kwargs):
    feature_extractor = ResNet.resnet18(
        pretrained=pretrained, num_classes=num_classes, **kwargs
    ).cuda()
    classifier = nn.DataParallel(CLSSR(num_classes).cuda()).train(pretrained)
    return feature_extractor, classifier


def GetNetworkADG(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLS(num_classes).cuda()).train(pretrained)
    generator = nn.DataParallel(
        GeneDistrNet(num_labels=num_classes, input_size=args.gen_input_size).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(Discriminator(128, num_classes).cuda()).train(
        pretrained
    )
    return [feature_extractor, classifier, generator, discriminator]


def GetNetworkFADGN(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLS(num_classes).cuda()).train(pretrained)
    generator = nn.DataParallel(
        GeneDistrNet(num_labels=num_classes, input_size=args.gen_input_size).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(Discriminator(128, num_classes).cuda()).train(
        pretrained
    )
    return [feature_extractor, classifier, generator, discriminator]


def GetNetworkFADGNKAT(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSKAT(num_classes).cuda()).train(pretrained)
    generator = nn.DataParallel(
        GeneDistrNet(
            num_labels=args.num_classes,
            input_size=args.gen_input_size,
            hidden_size=args.gen_input_size,
        ).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(Discriminator(256, num_classes).cuda()).train(
        pretrained
    )
    return [feature_extractor, classifier, generator, discriminator]


def GetNetworkFADGNPACS(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = ResNet.resnet18(
        pretrained=pretrained, num_classes=num_classes, **kwargs
    ).cuda()
    # feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSPACS(num_classes).cuda()).train(pretrained)
    generator = nn.DataParallel(
        GeneDistrNet(
            num_labels=args.num_classes,
            input_size=args.gen_input_size,
            hidden_size=args.gen_input_size,
        ).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(
        Discriminator(args.gen_input_size, num_classes).cuda()
    ).train(pretrained)
    return [feature_extractor, classifier, generator, discriminator]


def GetNetworkFADGCS(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(FeatureFADGN().cuda()).train(pretrained)
    classifier = nn.DataParallel(ClassifierFADGN(num_classes).cuda()).train(pretrained)
    generator = nn.DataParallel(
        GeneDistrNet(
            num_labels=num_classes,
            input_size=args.gen_input_size,
            hidden_size=args.fea_out_size,
        ).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(
        Discriminator(hidden_size=args.fea_out_size, num_labels=num_classes).cuda()
    ).train(pretrained)
    return [feature_extractor, classifier, generator, discriminator]


def GetNetworkFARPL(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(ARPLoss().cuda()).train(pretrained)
    generator = nn.DataParallel(
        GeneDistrNet(num_labels=num_classes, input_size=args.gen_input_size).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(Discriminator(128, num_classes).cuda()).train(
        pretrained
    )
    # generatorOP=nn.DataParallel(GeneARPL(input_size=args.gen_input_size).cuda()).train(pretrained)
    # discriminatorOP=nn.DataParallel(DisARPL(128).cuda()).train(pretrained)
    return [feature_extractor, classifier, generator, discriminator]


def GetNetworkFADSSR(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CSSRClassifier(1, num_classes).cuda()).train(
        pretrained
    )
    generator = nn.DataParallel(
        GeneDistrNet(num_labels=num_classes, input_size=args.gen_input_size).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(Discriminator(128, num_classes).cuda()).train(
        pretrained
    )
    return [feature_extractor, classifier, generator, discriminator]


def GetNetworkFADGNOP(args, num_classes, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    classifier = nn.DataParallel(CLSOpen(num_classes).cuda()).train(pretrained)
    generator = nn.DataParallel(
        GeneDistrNet(num_labels=num_classes, input_size=args.gen_input_size).cuda()
    ).train(pretrained)
    discriminator = nn.DataParallel(Discriminator(128, num_classes).cuda()).train(
        pretrained
    )
    return [feature_extractor, classifier, generator, discriminator]


# 0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域特征提取器 5 领域分类器
def GetNetworkDGFDKAT(args, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(EncoderKAT().cuda()).train(pretrained)
    # 域012的标签分类器
    cls_domain0 = nn.DataParallel(CLSKAT(args.num_classes).cuda()).train(pretrained)
    cls_domain1 = nn.DataParallel(CLSKAT(args.num_classes).cuda()).train(pretrained)
    cls_domain2 = nn.DataParallel(CLSKAT(args.num_classes).cuda()).train(pretrained)
    return [feature_extractor, [cls_domain0, cls_domain1, cls_domain2]]


# 0 特征提取器；1是数组，一个域一个标签分类器；2 生成器；3 判别器；4 领域特征提取器 5 领域分类器
def GetNetworkDGFD(args, pretrained=True, **kwargs):
    # model = ResNet.resnet18(pretrained=pretrained, num_classes=num_classes, **kwargs)
    feature_extractor = nn.DataParallel(Encoder().cuda()).train(pretrained)
    # 域012的标签分类器
    cls_domain0 = nn.DataParallel(CLS(args.num_classes).cuda()).train(pretrained)
    cls_domain1 = nn.DataParallel(CLS(args.num_classes).cuda()).train(pretrained)
    cls_domain2 = nn.DataParallel(CLS(args.num_classes).cuda()).train(pretrained)
    return [feature_extractor, [cls_domain0, cls_domain1, cls_domain2]]
