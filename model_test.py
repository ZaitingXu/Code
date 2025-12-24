import torch
import torch.utils.data as data
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image

def test_data_process():
    # 定义数据集的路径
    ROOT_PATH = r'data\test'

    # 定义测试集处理方法变量
    normalize = transforms.Normalize(mean=[0.162, 0.151, 0.138], std=[0.241, 0.228, 0.219])
    test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])

    # 加载数据集
    test_data = ImageFolder(ROOT_PATH, transform=test_transform)

    test_loader = data.DataLoader(test_data, batch_size=1, shuffle=True, num_workers=0)
    return test_loader

def test_model_process(model, test_loader):
    # 设定测试所用道德设备，有GPU用GPU没有GPU用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 将模型放到测试设备中
    model = model.to(device)

    # 初始化参数
    test_corrects = 0
    test_num = 0

    # 只进行前向传播计算，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        for imgs, labels in test_loader:
            # 将特征放入到测试设备中
            imgs, labels = imgs.to(device), labels.to(device)
            # 设置模型为验证模式
            model.eval()
            # 前向传播过程，输入为测试数据，输出为对每个样本的预测值
            output = model(imgs)
            # 查找每一行中最大值对应的行标
            pred_labels = torch.argmax(output, dim=1)
            # 如果预测正确，则准确个数加1
            test_corrects += torch.sum((pred_labels == labels)).item()
            # 记录这一批测试样本的个数
            test_num += labels.size(0)
    # 计算准确率
    test_acc =  test_corrects / test_num
    print(f'测试的准确率为：{test_acc}')


if __name__ == '__main__':
    # 加载模型，路径保存了模型+参数
    model = torch.load('./best_model.pth', weights_only=False)

    # 加载测试数据
    test_loader = test_data_process()
    # 加载模型测试的函数，输出准确率
    test_model_process(model, test_loader)


    #------------------------------------------------------------------------------------------------


    # # 每个样本预测和真实标签的精确输出
    # # 设定测试所用道德设备，有GPU用GPU没有GPU用CPU
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = model.to(device)
    #
    # classes = test_loader.dataset.classes
    # print(classes)
    # with torch.no_grad():
    #     for imgs, labels in test_loader:
    #         imgs, labels = imgs.to(device), labels.to(device)
    #
    #         model.eval()
    #         output = model(imgs)
    #         pred_labels = torch.argmax(output, dim=1)
    #         result = pred_labels.item()
    #         label = labels.item()
    #
    #         print(f'预测值:{classes[result]}', '-'* 6, f'真实值:{classes[label]}')


#-------------------------------------------------------------------------------------------


    # 模型的推理与应用
    # image = Image.open('Snipaste_2025-10-23_00-33-25.png')
    #
    # normalize = transforms.Normalize(mean=[0.162, 0.151, 0.138], std=[0.241, 0.228, 0.219])
    # test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    #
    # image = test_transform(image)
    # # print(image.shape)
    # image = image.unsqueeze(0)
    #
    # with torch.no_grad():
    #     model.eval()
    #     image =image.to(device)
    #     output = model(image)
    #     pre_label = torch.argmax(output, dim=1)
    # print('预测标签是:',pre_label.item())
    # classes = ['猫', '狗']
    # print('预测值为:', classes[pre_label.item()])