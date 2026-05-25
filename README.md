# Flower Detection - 花卉识别系统

基于 PyTorch 和 Flask 的深度学习花卉图像分类系统，支持多种模型架构（ResNet34、ResNet50、EfficientNet-B0）。

## 项目概述

该项目实现了对五种常见花卉的自动识别分类：
- **daisy** (雏菊)
- **dandelion** (蒲公英)
- **roses** (玫瑰)
- **sunflowers** (向日葵)
- **tulips** (郁金香)

## 模型性能

| 指标 | 数值 |
|------|------|
| 准确率 | 95.88% |
| F1 Score (Macro) | 95.74% |
| 验证准确率 | 97.85% |
| 训练轮数 | 67 epochs |
| 测试样本数 | 364 |

### 各类别性能

| 花卉类别 | Precision | Recall | F1-Score |
|----------|-----------|--------|----------|
| daisy | 95.38% | 98.41% | 96.88% |
| dandelion | 100% | 100% | 100% |
| roses | 95.08% | 90.63% | 92.80% |
| sunflowers | 100% | 94.20% | 97.01% |
| tulips | 89.29% | 94.94% | 92.01% |

## 项目结构

```
huahua/
├── backend/
│   └── app.py              # Flask Web API 服务
├── frontend/
│   └── index.html          # 前端交互页面
├── models/
│   └── flower_model.pth     # 训练好的模型权重
├── outputs/
│   ├── evaluation_metrics.json  # 评估指标
│   └── evaluation_report.yaml   # 评估报告
├── train1.py               # 主要训练脚本
├── train2.py               # 备用训练脚本
├── continue_train.py       # 断点续训脚本
├── high_accuracy_train.py  # 高精度训练配置(最主要训练脚本)
├── model.py                # 模型定义
├── data_loader.py          # 数据加载与预处理
├── evaluate.py              # 模型评估脚本
├── config.json             # 配置文件
└── requirements.txt        # Python 依赖
```

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA (可选，用于 GPU 加速)

## 安装

```bash
pip install -r requirements.txt
```

## 配置

编辑 `config.json` 修改训练参数：

```json
{
  "project_name": "flower-detection",
  "flower_classes": ["daisy", "dandelion", "roses", "sunflowers", "tulips"],
  "image_size": 224,
  "batch_size": 32,
  "num_epochs": 20,
  "learning_rate": 0.001,
  "train_split": 0.8,
  "val_split": 0.1,
  "test_split": 0.1,
  "model_save_path": "models/flower_model.pth",
  "data_dir": "flower_dataset"
}
```

## 数据集准备

将花卉图片按以下结构组织：

```
flower_dataset/
├── train/
│   ├── daisy/
│   ├── dandelion/
│   ├── roses/
│   ├── sunflowers/
│   └── tulips/
├── val/
│   ├── daisy/
│   ├── dandelion/
│   ├── roses/
│   ├── sunflowers/
│   └── tulips/
└── test/
    ├── daisy/
    ├── dandelion/
    ├── roses/
    ├── sunflowers/
    └── tulips/
```

## 训练模型

### 标准训练
```bash
python train1.py
```

### 高精度训练
```bash
python high_accuracy_train.py
```

### 断点续训
```bash
python continue_train.py
```

### 支持的模型

- `resnet34` (默认)
- `resnet50`
- `efficientnet_b0`

可通过修改 `model.py` 中的 `create_model()` 函数选择模型架构。

## 评估模型

```bash
python evaluate.py
```

## 启动 Web 服务

```bash
cd backend
python app.py
```

服务启动后可访问：
- Web 界面：http://localhost:5000
- 健康检查：http://localhost:5000/api/health
- 图片分类 API：http://localhost:5000/api/predict

## API 使用

### 健康检查
```bash
curl http://localhost:5000/api/health
```

### 图片分类
```bash
curl -X POST -F "file=@your_image.jpg" http://localhost:5000/api/predict
```

## 技术特性

- **数据增强**：随机裁剪、水平翻转、垂直翻转、旋转、颜色抖动、随机擦除
- **正则化**：Dropout、Label Smoothing、MixUp
- **优化器**：AdamW + OneCycleLR / CosineAnnealingWarmRestarts
- **多 GPU 支持**：DataParallel 并行训练
- **断点续训**：支持从上次保存的检查点继续训练

## 技术栈

- **深度学习框架**：PyTorch
- **Web 框架**：Flask
- **数据处理**：Pillow, NumPy, scikit-learn
- **可视化**：Matplotlib
