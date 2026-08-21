# CIFAR-10 CNN Classification

一个基于 PyTorch 的 CIFAR-10 图像分类项目。

本项目从一个基础 CNN 模型出发，逐步研究不同的正则化、数据增强、归一化、学习率调度器和优化器对模型训练及泛化能力的影响，同时实现了简单的实验自动化与结果汇总。

---

## 1. 项目简介

CIFAR-10 是一个包含 10 个类别的彩色图像数据集，每张图像大小为 `32 × 32`，包含 3 个颜色通道。

本项目使用 CNN 完成 CIFAR-10 图像分类，并围绕以下问题进行实验：

* CNN 如何完成图像分类？
* 为什么模型会出现过拟合？
* 如何通过正则化和数据增强改善泛化能力？
* Early Stopping 如何避免模型过度训练？
* BatchNorm 为什么能够改善训练过程？
* 学习率调度器有什么作用？
* SGD 和 Adam 有什么区别？
* 如何自动化运行多个实验并汇总实验结果？

---

## 2. 项目结构

```text
cifar10/
├── config.py
├── dataset.py
├── model.py
├── train.py
├── evaluate.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── results/
│   ├── experiment_summary.csv
│   ├── baseline/
│   ├── data_augmentation/
│   ├── weight_decay/
│   ├── dropout/
│   ├── batch_norm/
│   ├── SGD+steplr/
│   ├── Adam/
│   └── Adam+steplr/
│
├── checkpoints/
│   └── ...
│
└── dataset/
    └── ...
```

其中：

* `config.py`：保存训练和实验配置
* `dataset.py`：数据集加载、标准化和 Data Augmentation
* `model.py`：CNN 模型定义
* `train.py`：模型训练、Early Stopping 和最佳模型保存
* `evaluate.py`：模型 Loss 和 Accuracy 评估
* `main.py`：实验自动化、结果记录和可视化
* `results/`：保存实验结果、训练曲线和汇总表
* `checkpoints/`：保存训练过程中表现最好的模型
* `dataset/`：CIFAR-10 数据集

---

## 3. 模型结构

本项目使用一个简单的 CNN：

```text
Input
  │
  ▼
Conv2d(3 → 32)
  │
  ▼
ReLU
  │
  ▼
MaxPool
  │
  ▼
Conv2d(32 → 64)
  │
  ▼
ReLU
  │
  ▼
MaxPool
  │
  ▼
Conv2d(64 → 128)
  │
  ▼
ReLU
  │
  ▼
MaxPool
  │
  ▼
Flatten
  │
  ▼
Linear
  │
  ▼
10 classes
```

模型支持通过配置选择：

* BatchNorm
* Dropout

---

## 4. 数据预处理

基础数据处理：

```text
ToTensor
    ↓
Normalize
```

其中 `mean` 和 `std` 根据训练集计算得到。

在 Data Augmentation 实验中，加入：

```text
RandomHorizontalFlip
        ↓
RandomCrop
        ↓
ToTensor
        ↓
Normalize
```

测试集始终只进行：

```text
ToTensor
    ↓
Normalize
```

不使用随机数据增强。

---

## 5. 实验内容

本项目依次研究了以下训练策略：

### 5.1 Baseline

使用基础 CNN，不加入额外正则化方法。

作为其他实验的比较基准。

---

### 5.2 Weight Decay

通过在优化器中加入 L2 正则化：

```text
weight_decay = 1e-4
```

限制模型参数过度增大，从而尝试缓解过拟合。

---

### 5.3 Data Augmentation

使用：

* Random Horizontal Flip
* Random Crop

通过对训练图像进行随机变换，使模型在训练过程中看到不同的图像变体。

其核心思想是：

> 不让模型简单记住训练样本的具体像素模式，而是促使模型学习不同样本之间更加稳定、具有共享性的特征。

---

### 5.4 Dropout

在全连接层之前加入 Dropout：

```text
dropout = 0.5
```

训练过程中随机关闭部分神经元，减少模型对特定神经元或特征的过度依赖，从而缓解过拟合。

---

### 5.5 BatchNorm

在卷积层之后加入 BatchNorm：

```text
Conv
 ↓
BatchNorm
 ↓
ReLU
```

BatchNorm 对中间特征进行标准化，并通过可学习的缩放参数和偏移参数保留模型的表达能力。

它能够改善网络内部特征分布的变化，使优化过程更加稳定。

---

### 5.6 Early Stopping

训练过程中持续监控测试集 Loss。

如果连续若干轮没有获得更好的 Loss，则提前终止训练：

```text
patience = 3
```

同时保存测试集 Loss 最低时对应的模型参数。

---

### 5.7 Learning Rate Scheduler

使用 `StepLR`：

```text
step_size = 5
gamma = 0.5
```

即每经过 5 个 epoch：

```text
learning_rate ← learning_rate × 0.5
```

使训练后期能够使用更小的学习率进行参数优化。

---

### 5.8 Optimizer Comparison

比较：

* SGD
* Adam

并进一步比较：

* SGD + StepLR
* Adam + StepLR

---

## 6. 实验自动化

本项目没有针对每一个实验手动修改代码，而是使用统一的实验配置：

```python
EXPERIMENT_CONFIG = {
    "baseline": {
        ...
    },

    "data_augmentation": {
        ...
    },

    "weight_decay": {
        ...
    }
}
```

程序自动完成：

```text
实验配置
    ↓
创建 Dataset
    ↓
创建 Model
    ↓
创建 Optimizer
    ↓
创建 Scheduler
    ↓
训练
    ↓
Early Stopping
    ↓
保存最佳模型
    ↓
记录训练过程
    ↓
生成 Loss / Accuracy 曲线
    ↓
汇总实验结果
```

最终自动生成：

```text
results/experiment_summary.csv
```

从而可以直接比较不同实验设置的表现。

---

## 7. 最终实验结果

实验评价指标主要使用测试集 Accuracy，同时记录测试集 Loss。

| Experiment        | Optimizer | Learning Rate | Test Loss |   Accuracy | Accuracy Improvement |
| ----------------- | --------- | ------------: | --------: | ---------: | -------------------: |
| Data Augmentation | SGD       |         0.010 |    0.6182 | **79.29%** |           **+4.47%** |
| BatchNorm         | SGD       |         0.010 |    0.7469 |     75.93% |               +1.11% |
| SGD + StepLR      | SGD       |         0.010 |    0.7307 |     75.45% |               +0.63% |
| Dropout           | SGD       |         0.010 |    0.7412 |     75.06% |               +0.24% |
| Baseline          | SGD       |         0.010 |    0.7418 |     74.82% |                    — |
| Weight Decay      | SGD       |         0.010 |    0.7445 |     74.58% |               -0.24% |
| Adam + StepLR     | Adam      |         0.001 |    0.7553 |     74.39% |               -0.43% |
| Adam              | Adam      |         0.001 |    0.7872 |     72.77% |               -2.05% |

> 注：不同实验存在随机性，因此单次实验结果不应被视为绝对结论。这里主要用于理解不同训练策略在当前模型和实验设置下的相对表现。

---

## 8. 实验分析

### 8.1 Data Augmentation 效果最明显

在本项目中，Data Augmentation 对测试集表现的提升最明显。

相比 Baseline：

```text
Accuracy:
74.82% → 79.29%

提升：
+4.47%
```

这说明对于当前 CIFAR-10 CNN 模型而言，数据增强比单纯增加参数约束更加有效。

其主要原因可以理解为：

训练数据经过随机翻转、裁剪后，每个原始样本可以产生大量不同的变体。

模型因此更难通过记忆训练集中的具体像素模式来获得较低的训练 Loss，而需要学习更加稳定的视觉特征。

因此模型的泛化能力得到提升。

---

### 8.2 Weight Decay 效果有限

在当前实验设置下，Weight Decay 并没有明显提高测试集 Accuracy。

这并不意味着 Weight Decay 没有作用，而可能说明：

* 当前模型规模有限
* 当前数据集和训练设置下过拟合程度并不完全适合通过 Weight Decay 解决
* `weight_decay = 1e-4` 可能不是最合适的超参数

因此不能简单得出“Weight Decay 无效”的结论。

---

### 8.3 Dropout 效果有限

Dropout 在当前模型上的提升也比较有限。

这可能与 Data Augmentation 类似：

当前模型本身并不是非常复杂，而 Dropout 又进一步限制了模型的表达能力。

因此在这种情况下，Dropout 的正则化效果可能没有明显收益。

---

### 8.4 BatchNorm 有一定帮助

BatchNorm 的 Accuracy 相比 Baseline 有一定提升。

BatchNorm 的主要作用并不是简单地“防止过拟合”，而是改善中间特征的分布，从而使优化过程更加稳定。

不过当前 CNN 的结构相对简单，因此 BatchNorm 的收益并没有特别明显。

---

### 8.5 StepLR 有一定帮助

加入 StepLR 后，SGD 的表现相比 Baseline 略有提高。

这说明训练过程中：

```text
前期：
较大学习率
↓
快速寻找较好的参数区域

后期：
较小学习率
↓
进行更加精细的优化
```

可能有助于模型在训练后期进一步收敛。

---

### 8.6 Adam 在当前实验中没有超过 SGD

在当前实验设置下：

```text
SGD:
74.82%

Adam:
72.77%
```

而：

```text
SGD + StepLR:
75.45%

Adam + StepLR:
74.39%
```

因此在本次实验中 SGD 的表现优于 Adam。

但这并不能说明 SGD 在所有任务中都优于 Adam。

Adam 和 SGD 的优化机制不同，最终表现还会受到：

* Learning Rate
* Weight Decay
* Scheduler
* Batch Size
* 模型结构
* 数据集
* 训练轮数

等因素影响。

因此更合理的结论是：

> 在当前 CIFAR-10 数据集、CNN 结构和超参数设置下，SGD 的测试集表现优于 Adam。

---

## 9. 项目中学习到的核心知识

通过这个项目，主要掌握了：

### CNN

* 卷积层
* Pooling
* Flatten
* 全连接层
* CNN 的基本结构

### 模型训练

* Forward
* Loss
* Backward
* Optimizer
* Epoch
* Batch
* Learning Rate

### 泛化与过拟合

* Train Loss
* Test Loss
* Accuracy
* Overfitting
* Underfitting
* Generalization

### 正则化与训练策略

* Weight Decay
* Data Augmentation
* Dropout
* BatchNorm
* Early Stopping
* Learning Rate Scheduler

### 优化器

* SGD
* Adam

### 实验工程

* Configuration-driven experiments
* 自动训练多个实验
* 自动保存最佳模型
* 自动记录训练历史
* 自动生成实验结果 CSV
* 自动绘制训练曲线
* 自动比较实验结果

---

## 10. 如何运行

安装依赖：

```bash
pip install -r requirements.txt
```

运行：

```bash
python main.py
```

程序会自动：

1. 下载 CIFAR-10 数据集
2. 根据配置创建实验
3. 训练模型
4. 执行 Early Stopping
5. 保存最佳模型
6. 保存训练历史
7. 绘制 Loss 和 Accuracy 曲线
8. 生成实验汇总表

---

## 11. 项目总结

这个项目最重要的收获并不只是训练出了一个 CIFAR-10 分类模型，而是建立了一套完整的机器学习实验流程：

```text
提出问题
   ↓
建立 Baseline
   ↓
提出改进方法
   ↓
设计对照实验
   ↓
自动运行实验
   ↓
记录实验结果
   ↓
比较不同方法
   ↓
分析原因
   ↓
形成结论
```

其中，Data Augmentation 在本项目中取得了最明显的提升。

更重要的是，本项目建立的实验自动化框架可以迁移到之后的 NLP、Embedding、RNN、Transformer 等项目中。

因此，这个项目可以作为后续机器学习与深度学习项目的第一个完整实验范例。
