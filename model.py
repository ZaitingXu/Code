"""
GoogLeNet模型实现
基于Google在2014年ImageNet竞赛中提出的深度卷积神经网络架构
使用Inception模块实现高效的特征提取
"""

import torch
from torch import nn
from torchsummary import summary
from typing import Tuple, Optional


class BasicConv2d(nn.Module):
    """
    基本卷积模块：Conv2d + BatchNorm + ReLU
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步长
        use_bn: 是否使用BatchNorm
    """
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int, 
        stride: int, 
        use_bn: bool
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding='same'
            ),
            nn.BatchNorm2d(out_channels) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.conv(x)


class Inception(nn.Module):
    """
    Inception模块实现
    使用多尺度卷积并行提取特征，提高网络表达能力
    
    Args:
        in_channels: 输入通道数
        c1: 第一个分支的输出通道数
        c2: 第二个分支的通道数元组 (1x1卷积输出, 3x3卷积输出)
        c3: 第三个分支的通道数元组 (1x1卷积输出, 5x5卷积输出)
        c4: 第四个分支的输出通道数
    """
    def __init__(
        self, 
        in_channels: int, 
        c1: int, 
        c2: Tuple[int, int], 
        c3: Tuple[int, int], 
        c4: int
    ):
        super().__init__()
        # 分支1: 1x1卷积
        self.branch1 = BasicConv2d(
            in_channels=in_channels,
            out_channels=c1,
            kernel_size=1,
            stride=1,
            use_bn=False
        )
        
        # 分支2: 1x1卷积 -> 3x3卷积
        self.branch2 = nn.Sequential(
            BasicConv2d(
                in_channels=in_channels,
                out_channels=c2[0],
                kernel_size=1,
                stride=1,
                use_bn=False
            ),
            BasicConv2d(
                in_channels=c2[0],
                out_channels=c2[1],
                kernel_size=3,
                stride=1,
                use_bn=False
            ),
        )
        
        # 分支3: 1x1卷积 -> 5x5卷积
        self.branch3 = nn.Sequential(
            BasicConv2d(
                in_channels=in_channels,
                out_channels=c3[0],
                kernel_size=1,
                stride=1,
                use_bn=False
            ),
            BasicConv2d(
                in_channels=c3[0],
                out_channels=c3[1],
                kernel_size=5,
                stride=1,
                use_bn=False
            )
        )
        
        # 分支4: MaxPool -> 1x1卷积
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(
                in_channels=in_channels,
                out_channels=c4,
                kernel_size=1,
                stride=1,
                use_bn=False
            )
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：将四个分支的输出在通道维度拼接"""
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        
        # 在通道维度拼接
        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, dim=1)


class GoogLeNet(nn.Module):
    """
    GoogLeNet模型实现
    用于图像分类任务，支持自定义类别数
    
    Args:
        num_classes: 分类类别数，默认为2（二分类）
        dropout: Dropout比率，默认为0.0（不使用dropout）
    """
    def __init__(
        self, 
        num_classes: int = 2,
        dropout: float = 0.0
    ):
        super().__init__()
        
        # 特征提取层
        # Block 1: 初始卷积和池化
        self.b1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Block 2: 降维和特征提取
        self.b2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Block 3: Inception模块组
        self.b3 = nn.Sequential(
            Inception(192, 64, (96, 128), (16, 32), 32),
            Inception(256, 128, (128, 192), (32, 96), 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Block 4: 更多Inception模块
        self.b4 = nn.Sequential(
            Inception(480, 192, (96, 208), (16, 48), 64),
            Inception(512, 160, (112, 224), (24, 64), 64),
            Inception(512, 128, (128, 256), (24, 64), 64),
            Inception(512, 112, (128, 288), (32, 64), 64),
            Inception(528, 256, (160, 320), (32, 128), 128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Block 5: 最终Inception模块和全局池化
        self.b5 = nn.Sequential(
            Inception(832, 256, (160, 320), (32, 128), 128),
            Inception(832, 384, (192, 384), (48, 128), 128),
            nn.AdaptiveAvgPool2d((1, 1))  # 输出形状: (N, C, 1, 1) = (N, 1024, 1, 1)
        )
        
        # 分类器
        classifier_layers = [
            nn.Flatten(),  # 输出形状: (N, C) = (N, 1024)
        ]
        
        if dropout > 0:
            classifier_layers.append(nn.Dropout(p=dropout))
        
        classifier_layers.append(
            nn.Linear(in_features=1024, out_features=num_classes)
        )
        
        self.classifier = nn.Sequential(*classifier_layers)
        
        # 参数初始化
        self._initialize_weights()
    
    def _initialize_weights(self) -> None:
        """初始化模型权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, 
                    mode='fan_out', 
                    nonlinearity='relu'
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (N, 3, H, W)
        
        Returns:
            输出张量，形状为 (N, num_classes)
        """
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        x = self.classifier(x)
        return x
    
    def get_model_info(self) -> dict:
        """
        获取模型信息
        
        Returns:
            包含模型参数的字典
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2)  # 假设float32，4字节/参数
        }


if __name__ == '__main__':
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 创建模型
    model = GoogLeNet(num_classes=2, dropout=0.0).to(device)
    
    # 打印模型信息
    print('\n模型结构:')
    print(summary(model, input_size=(3, 224, 224)))
    
    # 打印模型统计信息
    print('\n模型统计信息:')
    info = model.get_model_info()
    for key, value in info.items():
        print(f'{key}: {value:,.2f}' if isinstance(value, float) else f'{key}: {value:,}')





