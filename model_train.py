import copy
import time
import pandas as pd
import torch
from torchvision.datasets import ImageFolder
from torch import nn
from torch.utils import data
from torch.utils.data import DataLoader
from torchvision import transforms
from model import GoogLeNet, Inception
import matplotlib.pyplot as plt

def train_val_data_process():
    # 定义数据集的路径
    ROOT_PATH = r'data\train'

    # 定义数据集处理方法变量
    normalize = transforms.Normalize(mean=[0.162, 0.151, 0.138], std=[0.241, 0.228, 0.219])
    train_transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), normalize])

    # 加载数据集
    train_data = ImageFolder(ROOT_PATH, transform=train_transform)

    # print(train_data.class_to_idx)
    train_data, val_data = data.random_split(train_data, [round(0.8 * len(train_data)), round(0.2 * len(train_data))])

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=64, shuffle=True, num_workers=0)

    return train_loader, val_loader

def train_model_process(model, train_loader, val_loader, num_epochs):
    # 设定训练所用到的设备，有GPU用GPU没有GPU用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 使用Adam优化器，学习率为0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # 损失函数为交叉函数
    criterion = nn.CrossEntropyLoss() # torch.nn.CrossEntropy自带了softmax函数
    # 将模型放入到训练设备中
    model = model.to(device)
    # 复制当前模型的参数
    best_model_wts = copy.deepcopy(model.state_dict())

    # 初始化参数
    # 最高准确度
    best_acc = 0.0
    # 训练集损失列表
    train_loss_all = []
    # 验证集损失列表
    val_loss_all = []
    # 训练集准确度列表
    trian_acc_all = []
    # 验证集准确度列表
    val_acc_all = []
    # 当前时间
    since = time.time()

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs-1}')
        print('-' * 10)

        # 初始化参数
        # 训练集损失函数
        train_loss = 0.0
        # 训练集准确个数
        train_corrects = 0
        # 测试集损失函数
        val_loss = 0.0
        # 验证集准确个数
        val_corrects = 0
        # 训练集的样本数量
        train_num = 0
        # 验证集的样本数量
        val_num = 0
        for step, (imgs, labels) in enumerate(train_loader):
            # 将特征和标签都放到训练设备中
            imgs, labels = imgs.to(device), labels.to(device)
            # 设置模型为训练模式
            model.train()

            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测。
            output = model(imgs)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output, dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output, labels) # 这里自动对batch_size进行了平均

            # 将梯度初始化为0
            optimizer.zero_grad()
            # 反向传播计算
            loss.backward()
            # 根据网络反向传播的梯度信息来更新网络的参数，以起到降低loss函数计算值的作用
            optimizer.step()

            # 对损失进行累加
            train_loss += loss.item() * imgs.size(0) # 该训练数据batch的总loss
            # 如果预测正确，则准确个数加1
            train_corrects += torch.sum(pre_lab == labels).item()
            # 当前用于训练的样本数量
            train_num += imgs.size(0)

        for step, (imgs, labels) in enumerate(val_loader):
            # 将特征和标签都放到验证设备中
            imgs, labels = imgs.to(device), labels.to(device)
            # 设置模型为评估模式
            model.eval()
            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测。
            output = model(imgs)

            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output, dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output, labels)  # 这里自动对验证数据的batch_size进行了平均

            # 对损失进行累加
            val_loss += loss.item() * imgs.size(0)  # 该batch的总loss
            # 如果预测正确，则验证准确个数加1
            val_corrects += torch.sum(pre_lab == labels).item()
            # 当前用于验证的样本数量
            val_num += imgs.size(0)

        # 计算并保存每一次epoch的loss整体平均值和准确率
        # 计算并保存训练集的loss整体平均值
        train_loss_all.append(train_loss / train_num)
        # 计算并保存训练集的loss整体平均值
        trian_acc_all.append(train_corrects / train_num)

        # 计算并保存验证集的loss整体平均值
        val_loss_all.append(val_loss / val_num)
        # 计算并保存验证集的loss整体平均值
        val_acc_all.append(val_corrects / val_num)

        print(f'第{epoch}轮时，训练Loss:{train_loss:.4f}，训练准确率:{trian_acc_all[-1]:.4f}')
        print(f'第{epoch}轮时，验证Loss:{val_loss:.4f}，验证准确率:{val_acc_all[-1]:.4f}')

        if val_acc_all[-1] > best_acc:
            # 保存当前的最高准确度
            best_acc = val_acc_all[-1]
            # 保存当前模型参数
            best_model_wts = copy.deepcopy(model.state_dict())
        # 计算训练的耗时
        time_use = time.time() - since
        print(f'训练和验证耗时:{time_use//60:.0f}m{time_use%60:.0f}s')

    # 选择最优参数
    # 加载最高准确率下的模型参数到model里
    model.load_state_dict(best_model_wts)
    torch.save(model, './best_model.pth')

    # 也可以每一轮epoch结束，都会保存最优模型的参数，这样不会因为epoch没结束而不保存。方便即时停止！！
    #     torch.save(model.load_state_dict(best_model_wts), './best_model.pth')


    train_process = pd.DataFrame(data={'epoch': range(num_epochs),
                                       'train_loss_all': train_loss_all,
                                       'val_loss_all': val_loss_all,
                                       'train_acc_all': trian_acc_all,
                                       'val_acc_all': val_acc_all})

    return train_process

def matplotlib_acc_loss(train_process):
    plt.figure(figsize=(12,4))
    plt.subplot(1, 2, 1) # 1 行 2 列，位置编号是 1 (第一张图）
    plt.plot(train_process['epoch'], train_process.train_loss_all, 'ro-', label='train loss')
    plt.plot(train_process['epoch'], train_process.val_loss_all, 'bs-', label='val loss')
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('loss')

    plt.subplot(1, 2, 2)  # 1 行 2 列，位置编号是 2 （第二张图）
    plt.plot(train_process['epoch'], train_process.train_acc_all, 'ro-', label='train acc')
    plt.plot(train_process['epoch'], train_process.val_acc_all, 'bs-', label='val acc')
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('acc')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    # 模型实例化
    model = GoogLeNet(Inception)
    train_loader, val_loader = train_val_data_process()
    train_process = train_model_process(model, train_loader, val_loader, num_epochs=30)
    matplotlib_acc_loss(train_process)