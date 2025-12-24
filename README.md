# GoogLeNet 猫狗分类项目

## 📋 项目简介

本项目基于 GoogLeNet 深度学习架构实现了一个猫狗图像分类系统。GoogLeNet 是 Google 在 2014 年 ImageNet 竞赛中提出的深度卷积神经网络，通过 Inception 模块实现了高效的特征提取。本项目使用 PyTorch 框架实现了完整的 GoogLeNet 模型，并在猫狗分类数据集上进行了训练和测试。

### 主要特性

- ✅ 完整的 GoogLeNet 架构实现（包含 Inception 模块）
- ✅ 支持 GPU 加速训练
- ✅ 自动数据划分（训练集/验证集/测试集）
- ✅ 数据集标准化处理
- ✅ 模型训练与验证流程
- ✅ 训练过程可视化
- ✅ 模型保存与加载
- ✅ 测试准确率评估

## 📁 项目结构

```
GoogLeNet-1/
├── model.py                 # GoogLeNet 模型定义
├── model_train.py           # 模型训练脚本
├── model_test.py            # 模型测试脚本
├── data_partitioning.py     # 数据集划分脚本
├── mean_std.py              # 数据集均值和标准差计算
├── best_model.pth           # 训练好的最佳模型
├── data/                    # 数据集目录
│   ├── train/               # 训练集
│   │   ├── cat/             # 猫类图片
│   │   └── dog/             # 狗类图片
│   └── test/                # 测试集
│       ├── cat/             # 猫类图片
│       └── dog/             # 狗类图片
├── data_cat_dog/            # 原始数据集
│   ├── cat/                 # 猫类图片（4990张）
│   └── dog/                 # 狗类图片（4999张）
└── README.md                # 项目文档
```

## 🔧 环境要求

### 必需依赖

- **Python**: 3.7+
- **PyTorch**: 1.8.0+
- **torchvision**: 0.9.0+
- **NumPy**: 1.19.0+
- **Pandas**: 1.2.0+
- **Matplotlib**: 3.3.0+
- **Pillow**: 8.0.0+

### 安装步骤

1. 克隆或下载本项目到本地

2. 安装 Python 依赖包：

```bash
pip install torch torchvision
pip install numpy pandas matplotlib pillow
pip install torchsummary  # 用于模型结构可视化
```

3. 验证安装：

```bash
python -c "import torch; print(torch.__version__)"
python -c "import torchvision; print(torchvision.__version__)"
```

## 📊 数据集准备

### 数据集结构

本项目使用的数据集包含：
- **训练集**: 约 8,991 张图片（猫: 4,491 张，狗: 4,500 张）
- **测试集**: 约 998 张图片（猫: 499 张，狗: 499 张）

### 数据划分

1. 将原始数据集放置在 `data_cat_dog/` 目录下，按照类别分文件夹存放：
   ```
   data_cat_dog/
   ├── cat/
   └── dog/
   ```

2. 运行数据划分脚本：

```bash
python data_partitioning.py
```

该脚本会：
- 自动创建 `data/train/` 和 `data/test/` 目录
- 按照 9:1 的比例划分训练集和测试集
- 保持类别文件夹结构

### 计算数据集统计信息

在训练前，需要计算数据集的均值和标准差用于数据标准化：

```bash
python mean_std.py
```

输出示例：
```
Mean: [0.162, 0.151, 0.138]
Variance: [0.241, 0.228, 0.219]
```

这些值会在训练和测试时用于数据归一化。

## 🚀 使用方法

### 1. 模型训练

运行训练脚本：

```bash
python model_train.py
```

**训练参数说明**：
- **学习率**: 0.001
- **优化器**: Adam
- **损失函数**: CrossEntropyLoss
- **批次大小**: 64
- **训练轮数**: 30 epochs
- **输入图像尺寸**: 224×224
- **训练/验证集划分**: 80% / 20%

**训练过程**：
- 每个 epoch 会显示训练集和验证集的损失值及准确率
- 自动保存验证集上表现最好的模型到 `best_model.pth`
- 训练结束后会显示损失和准确率曲线图

**输出示例**：
```
Epoch 0/29
----------
第0轮时，训练Loss:0.6234，训练准确率:0.6789
第0轮时，验证Loss:0.5123，验证准确率:0.7456
训练和验证耗时:5m23s
...
```

### 2. 模型测试

使用训练好的模型在测试集上评估：

```bash
python model_test.py
```

**测试过程**：
- 加载 `best_model.pth` 模型
- 在测试集上计算准确率
- 输出测试准确率结果

**输出示例**：
```
测试的准确率为：0.8587
```

### 3. 模型结构查看

查看 GoogLeNet 模型的详细结构：

```bash
python model.py
```

该脚本会输出模型的层结构、参数数量等信息。

## 🏗️ 模型架构

### GoogLeNet 网络结构

本项目实现的 GoogLeNet 包含以下主要组件：

#### 1. BasicConv2d 模块
- 基本卷积单元：Conv2d + BatchNorm + ReLU
- 支持可选的批归一化

#### 2. Inception 模块
GoogLeNet 的核心模块，包含 4 个并行分支：
- **分支1**: 1×1 卷积
- **分支2**: 1×1 卷积 → 3×3 卷积
- **分支3**: 1×1 卷积 → 5×5 卷积
- **分支4**: 3×3 最大池化 → 1×1 卷积

所有分支的输出在通道维度上拼接。

#### 3. 网络主体结构

```
输入 (3, 224, 224)
  ↓
Block 1: Conv(7×7) → ReLU → MaxPool
  ↓
Block 2: Conv(1×1) → Conv(3×3) → MaxPool
  ↓
Block 3: Inception × 2 → MaxPool
  ↓
Block 4: Inception × 5 → MaxPool
  ↓
Block 5: Inception × 2 → AdaptiveAvgPool
  ↓
分类器: Flatten → Linear(1024 → 2)
  ↓
输出 (2)  # [猫, 狗]
```

### 模型参数

- **总参数量**: 约 6.8M
- **输入尺寸**: 224×224×3
- **输出类别**: 2（猫/狗）

## 📈 训练结果

### 性能指标

- **测试集准确率**: 85.87%
- **训练轮数**: 30 epochs
- **最佳模型**: 保存在 `best_model.pth`

### 训练曲线

训练过程会生成损失和准确率曲线图，包括：
- 训练集损失 vs 验证集损失
- 训练集准确率 vs 验证集准确率

可以通过观察曲线判断模型是否过拟合：
- 如果训练准确率持续上升但验证准确率停滞，可能存在过拟合
- 建议使用数据增强、正则化等技术改善

## 🔍 代码说明

### model.py

定义了完整的 GoogLeNet 模型：
- `BasicConv2d`: 基础卷积模块
- `Inception`: Inception 模块
- `GoogLeNet`: 完整的网络架构

### model_train.py

训练流程包括：
- 数据加载与预处理
- 模型训练循环
- 验证集评估
- 最佳模型保存
- 训练曲线绘制

### model_test.py

测试流程包括：
- 测试集数据加载
- 模型推理
- 准确率计算

### data_partitioning.py

数据集划分工具：
- 自动创建目录结构
- 随机划分训练/测试集
- 保持类别平衡

### mean_std.py

数据集统计信息计算：
- 计算 RGB 三通道均值
- 计算 RGB 三通道标准差
- 用于数据标准化

## 🛠️ 自定义配置

### 修改训练参数

在 `model_train.py` 中可以修改：

```python
# 学习率
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 批次大小
train_loader = DataLoader(train_data, batch_size=64, ...)

# 训练轮数
train_process = train_model_process(..., num_epochs=30)
```

### 修改数据增强

在 `model_train.py` 的 `train_val_data_process()` 函数中可以添加数据增强：

```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),  # 随机水平翻转
    transforms.RandomRotation(15),       # 随机旋转
    transforms.ToTensor(),
    normalize
])
```

## 📝 注意事项

1. **GPU 支持**: 如果系统有 NVIDIA GPU 且安装了 CUDA，训练会自动使用 GPU 加速
2. **内存要求**: 建议至少 8GB RAM，使用 GPU 时建议至少 4GB 显存
3. **数据路径**: 确保数据路径正确，Windows 系统注意路径分隔符
4. **模型保存**: 训练过程中会自动保存最佳模型，可以随时中断训练
5. **过拟合**: 如果出现过拟合，可以：
   - 增加数据增强
   - 使用 Dropout
   - 减少训练轮数
   - 使用学习率衰减

## 🐛 常见问题

### Q1: 训练时出现内存不足错误
**A**: 减小 `batch_size` 或使用更小的图像尺寸

### Q2: 测试准确率远低于训练准确率
**A**: 可能存在过拟合，建议增加数据增强或使用正则化

### Q3: 训练速度很慢
**A**: 检查是否使用了 GPU，确保 CUDA 正确安装

### Q4: 数据加载错误
**A**: 检查数据路径是否正确，确保 `data/train/` 和 `data/test/` 目录存在

## 📚 参考资料

- [Going Deeper with Convolutions (GoogLeNet 论文)](https://arxiv.org/abs/1409.4842)
- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)
- [torchvision 文档](https://pytorch.org/vision/stable/index.html)

## 📄 许可证

本项目仅供学习和研究使用。

## 👤 作者

- 项目创建者: ZaitingXu
- GitHub: [ZaitingXu/Code](https://github.com/ZaitingXu/Code)

## 🔄 更新日志

### v1.0.0 (2025-10-23)
- ✅ 实现完整的 GoogLeNet 模型
- ✅ 完成训练和测试流程
- ✅ 达到 85.87% 测试准确率
- ✅ 添加数据划分和统计工具

---

**提示**: 如果觉得这个项目有用，欢迎给个 ⭐ Star！

