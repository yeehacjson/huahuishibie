import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import numpy as np
from tqdm import tqdm
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

def check_gpu():
    print("=" * 60)
    print(" GPU检测 ")
    print("=" * 60)
    print(f"PyTorch版本: {torch.__version__}")

    if torch.cuda.is_available():
        print(f"CUDA可用: True")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    else:
        print("CUDA可用: False，使用CPU")
        device = torch.device("cpu")

    print("=" * 60)
    print(f"使用设备: {device}\n")
    return device

def get_data_loaders(data_dir, batch_size=32, num_workers=4):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=val_transform)

    classes = train_dataset.classes
    print(f"数据集: 训练集={len(train_dataset)}, 验证集={len(val_dataset)}, 测试集={len(test_dataset)}")
    print(f"类别: {classes}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    return train_loader, val_loader, test_loader, classes

def create_model(num_classes, device, model_path=None):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model = model.to(device)

    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载现有模型: {model_path}")
        print(f"模型验证准确率: {checkpoint.get('val_acc', 'N/A')}")
    return model

def mixup_data(x, y, alpha=2.0):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_epoch(model, loader, criterion, optimizer, scheduler, device, use_mixup=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="训练中")
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)

        if use_mixup and np.random.rand() < 0.3:
            images, labels_a, labels_b, lam = mixup_data(images, labels)
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.1f}%'})

    return running_loss / len(loader), 100. * correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="验证中"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(loader), 100. * correct / total

def train_model(epochs=80, lr=0.0001, batch_size=32):
    device = check_gpu()

    data_dir = "C:/Users/23113/Desktop/huahua/flower_dataset"
    train_loader, val_loader, test_loader, classes = get_data_loaders(data_dir, batch_size=batch_size)

    model_path = "models/flower_model.pth"
    model = create_model(len(classes), device, model_path)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=lr*0.01)

    best_val_acc = 0.0
    start_epoch = 0

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        best_val_acc = checkpoint.get('val_acc', 0)
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"从第 {start_epoch} 个epoch继续训练...")

    print(f"\n开始训练...")
    print(f"  总Epochs: {epochs} (从 {start_epoch} 开始)")
    print(f"  学习率: {lr}")
    print(f"  MixUp: 30%概率, alpha=2.0")
    print(f"  Label Smoothing: 0.05")
    print(f"  学习率调度: CosineAnnealingWarmRestarts")
    print("=" * 60)

    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 40)

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scheduler, device, use_mixup=True)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(f"训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'classes': classes,
                'val_acc': val_acc,
                'epoch': epoch
            }, model_path)
            print(f"✅ 模型已保存 - 验证准确率: {val_acc:.2f}%")

        if (epoch + 1) % 10 == 0:
            print(f"\n📊 当前最佳准确率: {best_val_acc:.2f}%")

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"\n🎯 最终最佳验证准确率: {best_val_acc:.2f}%")
    print(f"📁 模型已保存到: {model_path}")

    return best_val_acc

if __name__ == "__main__":
    train_model(epochs=80, lr=0.0001, batch_size=32)