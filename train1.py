import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts
import torchvision.models as models
import json
import time
from data_loader import prepare_dataset
from model import create_model

def check_gpu():
    print("\n" + "="*60)
    print("GPU检测")
    print("="*60)
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
    print("="*60)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = torch.distributions.beta.Beta(alpha, alpha).sample()
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def train_model(epochs=20, lr=0.001):
    print("="*60)
    print("优化训练 - 真实花卉数据集")
    print("="*60)

    train_loader, val_loader, test_loader, classes = prepare_dataset()

    device = check_gpu()
    print(f"\n使用设备: {device}")

    if torch.cuda.is_available():
        print("启用CUDA优化...")
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.enabled = True

    model = create_model(num_classes=len(classes))
    model = model.to(device)

    if torch.cuda.device_count() > 1:
        print(f"\n使用多GPU并行: {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = OneCycleLR(optimizer, max_lr=lr*10, epochs=epochs, steps_per_epoch=len(train_loader))

    print("\n开始训练...")
    print("="*60)

    best_val_acc = 0.0
    best_model_state = None
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        start_time = time.time()

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            use_mixup = torch.rand(1).item() < 0.5
            if use_mixup:
                images, labels_a, labels_b, lam = mixup_data(images, labels)
                outputs = model(images)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if (batch_idx + 1) % 10 == 0:
                print(f"\rEpoch [{epoch+1}/{epochs}] Batch [{batch_idx+1}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f}", end='')

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total
        elapsed = time.time() - start_time

        print(f"\nEpoch [{epoch+1}/{epochs}] "
              f"Train Loss: {epoch_loss:.4f} Train Acc: {epoch_acc:.2f}% "
              f"Val Acc: {val_acc:.2f}% Time: {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"  -> New best model! Val Acc: {val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    print("\n" + "="*60)
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print("="*60)

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    os.makedirs('models', exist_ok=True)
    model_path = 'models/flower_model.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': classes,
        'accuracy': best_val_acc
    }, model_path)
    print(f"\n模型已保存到: {model_path}")

    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

    test_acc = 100 * test_correct / test_total
    print(f"测试集准确率: {test_acc:.2f}%")

    return model, classes

if __name__ == "__main__":
    train_model(epochs=20, lr=0.001)