import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
import json
import yaml
import os
from PIL import Image
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from datetime import datetime

def get_test_loader(data_dir, batch_size=32):
    test_dir = os.path.join(data_dir, "test")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    return test_loader, test_dataset.classes

def load_model(model_path, num_classes=5):
    from torchvision import models
    from torch import nn

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    classes = checkpoint.get('classes', ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips'])

    return model, classes

def evaluate_model():
    print("=" * 60)
    print(" 花卉识别模型评估 ")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    model_path = "models/flower_model.pth"
    if not os.path.exists(model_path):
        print(f"错误: 模型文件 {model_path} 不存在!")
        print("请先运行 python high_accuracy_train.py 训练模型")
        return None

    print("\n正在加载模型...")
    model, classes = load_model(model_path)
    model = model.to(device)
    model.eval()
    print(f"模型类别: {classes}")

    checkpoint = torch.load(model_path, map_location='cpu')
    val_acc = checkpoint.get('val_acc', 'N/A')
    train_epoch = checkpoint.get('epoch', 'N/A')

    data_dir = "C:/Users/23113/Desktop/huahua/flower_dataset"
    print("\n正在加载测试数据集...")
    test_loader, dataset_classes = get_test_loader(data_dir)
    print(f"测试集样本数: {len(test_loader.dataset)}")

    print("\n正在评估模型...")

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(all_labels, all_preds, average=None)

    print("\n" + "=" * 50)
    print(" 模型评估结果 ")
    print("=" * 50)
    print(f"准确率 (Accuracy): {accuracy*100:.2f}%")
    print(f"F1分数 (Macro): {f1.mean()*100:.2f}%")
    print("=" * 50)

    print("\n分类报告:")
    print(classification_report(all_labels, all_preds, target_names=classes))

    os.makedirs('outputs', exist_ok=True)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.title(f'混淆矩阵 (准确率: {accuracy*100:.2f}%)')
    plt.tight_layout()
    plt.savefig('outputs/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n混淆矩阵已保存到 outputs/confusion_matrix.png")

    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    plt.figure(figsize=(12, 6))
    bars = plt.bar(classes, per_class_acc * 100, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    plt.xlabel('花卉类别')
    plt.ylabel('准确率 (%)')
    plt.title('各类别分类准确率')
    plt.ylim(0, 100)
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{acc*100:.1f}%', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('outputs/per_class_accuracy.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("各类别准确率图已保存到 outputs/per_class_accuracy.png")

    per_class_metrics = {}
    for i, cls in enumerate(classes):
        per_class_metrics[cls] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1-score': float(f1[i]),
            'support': int(support[i]),
            'accuracy': float(per_class_acc[i])
        }

    top_confidences = []
    for i in range(len(all_probs)):
        top_prob = np.max(all_probs[i])
        top_confidence = {
            'sample_index': int(i),
            'true_class': classes[all_labels[i]],
            'predicted_class': classes[all_preds[i]],
            'confidence': float(top_prob),
            'is_correct': bool(all_preds[i] == all_labels[i])
        }
        top_confidences.append(top_confidence)

    top_confidences.sort(key=lambda x: x['confidence'], reverse=True)
    correct_predictions = [c for c in top_confidences if c['is_correct']]
    wrong_predictions = [c for c in top_confidences if not c['is_correct']]

    avg_confidence_correct = np.mean([c['confidence'] for c in correct_predictions]) if correct_predictions else 0
    avg_confidence_wrong = np.mean([c['confidence'] for c in wrong_predictions]) if wrong_predictions else 0

    metrics = {
        'evaluation_info': {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_path': model_path,
            'dataset_path': data_dir,
            'device': str(device),
            'train_epoch': train_epoch,
            'validation_accuracy': val_acc
        },
        'overall_metrics': {
            'accuracy': float(accuracy),
            'accuracy_percent': float(accuracy * 100),
            'f1_macro': float(f1.mean()),
            'f1_macro_percent': float(f1.mean() * 100),
            'total_samples': int(len(all_labels)),
            'correct_predictions': int(np.sum(all_preds == all_labels)),
            'wrong_predictions': int(np.sum(all_preds != all_labels))
        },
        'per_class_metrics': per_class_metrics,
        'confidence_analysis': {
            'average_confidence_correct': float(avg_confidence_correct),
            'average_confidence_correct_percent': float(avg_confidence_correct * 100),
            'average_confidence_wrong': float(avg_confidence_wrong),
            'average_confidence_wrong_percent': float(avg_confidence_wrong * 100),
            'confidence_gap': float(avg_confidence_correct - avg_confidence_wrong),
            'total_correct_samples': int(len(correct_predictions)),
            'total_wrong_samples': int(len(wrong_predictions))
        },
        'confusion_matrix': cm.tolist(),
        'classes': classes
    }

    with open('outputs/evaluation_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("评估指标已保存到 outputs/evaluation_metrics.json")

    yaml_metrics = {
        'evaluation_report': {
            'title': '花卉识别模型评估报告',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'model_info': {
                'path': model_path,
                'train_epoch': train_epoch,
                'validation_accuracy': val_acc,
                'architecture': 'EfficientNet-B0'
            },
            'dataset_info': {
                'path': data_dir,
                'test_samples': int(len(test_loader.dataset)),
                'num_classes': len(classes),
                'classes': classes
            },
            'overall_metrics': {
                'test_accuracy': f"{accuracy*100:.2f}%",
                'f1_score_macro': f"{f1.mean()*100:.2f}%",
                'correct_predictions': int(np.sum(all_preds == all_labels)),
                'total_predictions': int(len(all_labels)),
                'error_rate': f"{(1-accuracy)*100:.2f}%"
            },
            'per_class_performance': [
                {
                    'class': cls,
                    'precision': f"{precision[i]*100:.2f}%",
                    'recall': f"{recall[i]*100:.2f}%",
                    'f1_score': f"{f1[i]*100:.2f}%",
                    'accuracy': f"{per_class_acc[i]*100:.2f}%",
                    'support': int(support[i])
                }
                for i, cls in enumerate(classes)
            ],
            'confidence_analysis': {
                'avg_confidence_correct': f"{avg_confidence_correct*100:.2f}%",
                'avg_confidence_wrong': f"{avg_confidence_wrong*100:.2f}%",
                'confidence_gap': f"{(avg_confidence_correct-avg_confidence_wrong)*100:.2f}%",
                'correct_samples': int(len(correct_predictions)),
                'wrong_samples': int(len(wrong_predictions))
            },
            'confusion_matrix': {
                'matrix': cm.tolist(),
                'labels': classes
            }
        }
    }

    with open('outputs/evaluation_report.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(yaml_metrics, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    print("YAML评估报告已保存到 outputs/evaluation_report.yaml")

    print("\n" + "=" * 50)
    print(" 详细评估结果 ")
    print("=" * 50)
    print(f"\n模型信息:")
    print(f"  训练Epoch: {train_epoch}")
    print(f"  验证准确率: {val_acc}")

    print(f"\n整体指标:")
    print(f"  测试准确率: {accuracy*100:.2f}%")
    print(f"  F1分数(Macro): {f1.mean()*100:.2f}%")

    print(f"\n各类别指标:")
    for i, cls in enumerate(classes):
        print(f"  {cls}:")
        print(f"    Precision: {precision[i]*100:.2f}%")
        print(f"    Recall: {recall[i]*100:.2f}%")
        print(f"    F1: {f1[i]*100:.2f}%")
        print(f"    Accuracy: {per_class_acc[i]*100:.2f}%")

    print(f"\n置信度分析:")
    print(f"  正确预测平均置信度: {avg_confidence_correct*100:.2f}%")
    print(f"  错误预测平均置信度: {avg_confidence_wrong*100:.2f}%")
    print(f"  置信度差距: {(avg_confidence_correct-avg_confidence_wrong)*100:.2f}%")

    return metrics

def predict_image(image_path, model=None, classes=None):
    if model is None or classes is None:
        model, classes = load_model("models/flower_model.pth")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    predicted_class = classes[predicted.item()]
    confidence_score = confidence.item()

    return {
        'class': predicted_class,
        'confidence': confidence_score,
        'all_probabilities': {cls: prob for cls, prob in zip(classes, probs[0].cpu().numpy())}
    }

if __name__ == "__main__":
    metrics = evaluate_model()
    if metrics:
        print("\n评估完成!")