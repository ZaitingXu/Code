import torch
from torch import nn
from torchsummary import summary


class BasicConv2d(nn.Module):
    """基本Conv+BN+ReLU模块的实现"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, use_bn):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels= in_channels,out_channels=out_channels,kernel_size=kernel_size,stride=stride,padding='same'),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            nn.ReLU()
        )
    def forward(self, x):
        return self.conv(x)

class Inception(nn.Module):
    """Inception模块的实现"""
    def __init__(self, in_channels, c1, c2, c3, c4): # c2和c3是第二和第三branch的卷积核个数构成的元组。
        super().__init__()
        self.branch1 = BasicConv2d(in_channels=in_channels,out_channels=c1, kernel_size=1, stride=1, use_bn=False)
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels=in_channels, out_channels=c2[0], kernel_size=1, stride=1, use_bn=False),
            BasicConv2d(in_channels=c2[0], out_channels=c2[1], kernel_size=3, stride=1, use_bn=False),
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, c3[0], 1, 1, False),
            BasicConv2d(c3[0], c3[1], 5, 1, False)
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3, 1, padding=1),
            BasicConv2d(in_channels, c4,1,1, False)
        )
    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        # 在通道位数拼接
        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, dim=1)

class GoogLeNet(nn.Module):
    """GoogLeNet模型的构建"""
    def __init__(self, Inception):
        super().__init__()

        # 特征提取
        self.b1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(64,64, 1, 1, 0),
            nn.ReLU(),
            nn.Conv2d(64, 192,3,1,1),
            nn.ReLU(),
            nn.MaxPool2d(3,2,1)
        )
        self.b3 = nn.Sequential(
            Inception(192, 64, (96, 128), (16, 32), 32),
            Inception(256, 128, (128, 192), (32, 96), 64),
            nn.MaxPool2d(3, 2 ,1)
        )
        self.b4 = nn.Sequential(
            Inception(480, 192, (96, 208), (16, 48), 64),
            Inception(512, 160, (112, 224), (24, 64), 64),
            Inception(512, 128, (128, 256), (24, 64), 64),
            Inception(512, 112, (128,288), (32, 64), 64),
            Inception(528, 256, (160, 320), (32, 128), 128),
            nn.MaxPool2d(3, 2 ,1)
        )
        self.b5 = nn.Sequential(
            Inception(832, 256, (160, 320), (32, 128), 128),
            Inception(832, 384, (192, 384), (48, 128), 128),
            nn.AdaptiveAvgPool2d((1,1)), # (N, C, 1, 1) = (N, 1024, 1, 1)
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),  # (N, C) = (N, 1024)
            nn.Linear(in_features=1024, out_features=2),
        )

        # 参数初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        x = self.classifier(x)
        return x

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GoogLeNet(Inception).to(device)
    print(summary(model, input_size=(3, 224, 224)))





