import os
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import json

def get_config():
    with open('config.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def prepare_dataset():
    config = get_config()

    print("="*60)
    print("正在加载真实花卉数据集...")
    print("="*60)

    data_dir = 'C:/Users/23113/Desktop/huahua/flower_dataset'
    flower_classes = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

    transform_train = transforms.Compose([
        transforms.Resize((config['image_size'] + 32, config['image_size'] + 32)),
        transforms.RandomCrop(config['image_size']),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(45),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.25))
    ])

    transform_val = transforms.Compose([
        transforms.Resize((config['image_size'], config['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    train_dataset = torchvision.datasets.ImageFolder(root=train_dir, transform=transform_train)
    val_dataset = torchvision.datasets.ImageFolder(root=val_dir, transform=transform_val)
    test_dataset = torchvision.datasets.ImageFolder(root=test_dir, transform=transform_val)

    batch_size = config['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    print("\n" + "="*60)
    print("数据集统计")
    print("="*60)
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")
    print(f"类别数: {len(flower_classes)}")
    print(f"花卉类别: {flower_classes}")
    print("="*60)

    return train_loader, val_loader, test_loader, flower_classes

def get_test_loader():
    config = get_config()
    data_dir = 'C:/Users/23113/Desktop/huahua/flower_dataset'
    test_dir = os.path.join(data_dir, 'test')

    transform_val = transforms.Compose([
        transforms.Resize((config['image_size'], config['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = torchvision.datasets.ImageFolder(root=test_dir, transform=transform_val)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0, pin_memory=False)

    return test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = prepare_dataset()
    print("\n数据加载成功!")
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}, Labels shape: {labels.shape}")
        break