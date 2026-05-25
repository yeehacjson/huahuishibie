import os
import torch
import torch.nn as nn
import torchvision.models as models
import json

def create_model(num_classes=5, model_name='resnet34'):
    return get_model(num_classes, model_name)

def get_model(num_classes=5, model_name='resnet34'):
    if model_name == 'efficientnet_b0':
        return create_efficientnet_model(num_classes)
    elif model_name == 'resnet50':
        return create_resnet50_model(num_classes)
    else:
        return create_resnet34_model(num_classes)

def create_efficientnet_model(num_classes):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(num_features, 512),
        nn.BatchNorm1d(512),
        nn.SiLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.SiLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )
    return model

def create_resnet50_model(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(num_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )
    return model

def create_resnet34_model(num_classes):
    model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(0.3),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(256),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )
    return model

class FlowerClassifier(nn.Module):
    def __init__(self, num_classes=5, model_name='resnet34'):
        super(FlowerClassifier, self).__init__()
        if model_name == 'efficientnet_b0':
            self.model = create_efficientnet_model(num_classes)
        elif model_name == 'resnet50':
            self.model = create_resnet50_model(num_classes)
        else:
            self.model = create_resnet34_model(num_classes)

    def forward(self, x):
        return self.model(x)

def save_model(model, path='models/flower_model.pth', model_name='resnet34'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_name': model_name,
        'num_classes': 5,
        'classes': ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulip']
    }, path)
    print(f"模型已保存到 {path}")

def load_model(path='models/flower_model.pth'):
    checkpoint = torch.load(path, map_location='cpu')

    model_name = checkpoint.get('model_name', 'resnet34')
    num_classes = checkpoint.get('num_classes', 5)

    if model_name == 'efficientnet_b0':
        model = create_efficientnet_model(num_classes)
    elif model_name == 'resnet50':
        model = create_resnet50_model(num_classes)
    else:
        model = create_resnet34_model(num_classes)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, checkpoint['classes']

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(1)
        log_preds = torch.log_softmax(pred, dim=1)
        loss = -log_preds.sum(dim=1).mean()
        nll = torch.nn.functional.nll_loss(log_preds, target)
        return self.smoothing * (loss / n_classes) + (1 - self.smoothing) * nll

class MixUp:
    def __init__(self, alpha=0.2):
        self.alpha = alpha

    def __call__(self, x, y):
        if self.alpha > 0:
            lam = torch.distributions.beta.Beta(self.alpha, self.alpha).sample()
        else:
            lam = 1

        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)

        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

if __name__ == "__main__":
    model = get_model(num_classes=5, model_name='resnet34')
    print(f"模型架构: ResNet34")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")