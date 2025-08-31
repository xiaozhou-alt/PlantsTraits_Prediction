# **植物性状预测项目**

---

## 📋目录

- 🌟[项目介绍](#项目介绍)
- 📊[数据集说明](#数据集说明)
- 📁[文件夹结构](#文件夹结构)
- 🧠[模型架构实现](#模型架构实现)
- 🚀[快速开始](#快速开始)
- 📈[结果展示](#结果展示)

## 项目介绍

本项目是一个基于深度学习的植物性状预测系统，使用多模态数据（植物图像和环境特征）来预测植物的多种性状。该系统结合了计算机视觉和机器学习技术，能够从植物图像和环境数据中提取特征，并准确预测包括叶片特性、生长状态等在内的多个植物性状指标

==本项目源于：[PlantTraits2024 - FGVC11(Kaggle)]([PlantTraits2024 - FGVC11 | Kaggle](https://www.kaggle.com/competitions/planttraits2024))==

## 数据集说明

本项目使用 PlantTraits2024 数据集，包含以下内容：

### 数据文件

- `train.csv` - 训练集标签和辅助特征数据
- `test.csv` - 测试集辅助特征数据
- `train_images/` - 训练集植物图像
- `test_images/` - 测试集植物图像

### 目标变量

模型预测以下6个植物性状：

- `X4_mean` - 性状1
- `X11_mean` - 性状2
- `X18_mean` - 性状3
- `X26_mean` - 性状4
- `X50_mean` - 性状5
- `X3112_mean` - 性状6

### 辅助特征

模型使用以下环境特征作为辅助输入：

- `WORLDCLIM_BIO1_annual_mean_temperature` - 年平均温度
- `WORLDCLIM_BIO12_annual_precipitation` - 年降水量
- `WORLDCLIM_BIO13.BIO14_delta_precipitation_of_wettest_and_dryest_month` - 最湿月与最干月降水量差
- `WORLDCLIM_BIO15_precipitation_seasonality` - 降水季节性
- `WORLDCLIM_BIO4_temperature_seasonality` - 温度季节性
- `WORLDCLIM_BIO7_temperature_annual_range` - 温度年较差



## 文件夹结构

```makefile
PlantsTraits_Prediction/
├── README.md
├── requirements.txt
├── train.py
├── data/
    ├── README-data.md         # 数据说明文档，描述数据来源和结构
    ├── test_images 
    ├── train_images
    ├── sample_submission.csv  # 提交样例文件
    ├── target_name_meta.tsv   # 预测目标名称
    ├── test.csv               # 测试集辅助特征数据
    └── train.csv              # 训练集标签和辅助特征数据
├── log/
└── output/
    ├── model/                 # 模型保存目录
    └── pic/                   # 图片输出目录
```



## 模型架构实现

本项目采用多模态深度学习架构，结合了图像特征和环境特征进行预测：

### 1. 图像特征提取分支

- 使用EfficientNetB7作为主干网络，该网络在ImageNet上预训练
- 冻结前150层以减少可训练参数数量，同时保留预训练的特征提取能力
- 在EfficientNetB7后添加全局平均池化层
- 后续添加Dropout(0.4)层防止过拟合
- 使用512维全连接层和ReLU激活函数
- 再次添加Dropout(0.3)层进一步正则化

### 2. 环境特征处理分支

- 输入层接收6维环境特征
- 使用128维全连接层和ReLU激活函数
- 添加Dropout(0.3)层
- 使用64维全连接层和ReLU激活函数
- 再次添加Dropout(0.2)层
- 最后使用32维全连接层和ReLU激活函数

### 3. 特征融合与输出

- 将图像特征(512维)和环境特征(32维)进行拼接
- 使用256维全连接层和ReLU激活函数处理融合特征
- 添加Dropout(0.4)层
- 使用128维全连接层和ReLU激活函数
- 再次添加Dropout(0.3)层
- 使用64维全连接层和ReLU激活函数
- 最终输出层使用线性激活函数，输出6个目标性状的预测值

### 4. 训练配置

- 使用Adam优化器，学习率设置为0.0005
- 损失函数使用均方误差(MSE)
- 评估指标使用平均绝对误差(MAE)
- 使用学习率衰减策略(ReduceLROnPlateau)
- 使用早停机制(EarlyStopping)防止过拟合
- 使用模型检查点保存最佳模型

### 5. 数据预处理

- 图像预处理：调整大小为300×300，归一化到[0,1]范围
- 环境特征：使用标准化(StandardScaler)处理
- 目标变量：同样使用标准化处理，预测后逆变换回原始尺度



## 快速开始

### 环境要求

```
- Python 3.7+
- TensorFlow 2.x
- OpenCV
- Pandas, NumPy, Matplotlib, Scikit-learn
- tqdm
```

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行代码

1.更改数据集路径

2.开始训练

```bash
python train.py
```

### 参数调整

主要可调整参数包括：

- `IMG_SIZE`: 图像输入尺寸
- `BATCH_SIZE`: 训练批量大小
- `EPOCHS`: 训练轮数
- `TARGET_COLS`: 目标变量列名
- `AUX_FEATURE_COLS`: 辅助特征列名



## 结果展示

### 训练过程可视化

### 性能评估

模型在训练过程中的loss、MAE、lr记录如下：

![](./output/pic/history.png)

模型在验证集上计算每个目标变量的 $R²$ 分数：

![](./output/pic/result.png)

在验证集上随机选取样本进行评估：

![](./output/pic/sample.png)