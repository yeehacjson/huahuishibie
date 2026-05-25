import os
import sys
import json
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import io
from werkzeug.utils import secure_filename
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
frontend_path = os.path.join(BASE_DIR, 'frontend')
index_html_path = os.path.join(frontend_path, 'index.html')
model_path = os.path.join(BASE_DIR, 'models', 'flower_model.pth')

print(f"Base directory: {BASE_DIR}")
print(f"Frontend path: {frontend_path}")
print(f"Index HTML path: {index_html_path}")
print(f"Model path: {model_path}")
print(f"Frontend exists: {os.path.exists(frontend_path)}")
print(f"Index HTML exists: {os.path.exists(index_html_path)}")
print(f"Model exists: {os.path.exists(model_path)}")

app = Flask(__name__)
CORS(app)

app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

TEMPERATURE = 0.5

model = None
classes = None
device = None

def load_the_model():
    global model, classes, device
    print("正在加载模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    if not os.path.exists(model_path):
        print(f"警告: 模型文件 {model_path} 不存在!")
        return False

    try:
        checkpoint = torch.load(model_path, map_location=device)
        model_state_dict = checkpoint['model_state_dict']
        classes = checkpoint.get('classes', ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips'])

        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))

        model.load_state_dict(model_state_dict)
        model = model.to(device)
        model.eval()

        print(f"模型加载成功! 类别: {classes}")
        print(f"温度参数: {TEMPERATURE}")
        return True
    except Exception as e:
        print(f"模型加载失败: {e}")
        return False

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/debug')
def debug():
    return f"""
    <h1>Debug Info</h1>
    <p>BASE_DIR: {BASE_DIR}</p>
    <p>frontend_path: {frontend_path}</p>
    <p>index_html_path: {index_html_path}</p>
    <p>index_html exists: {os.path.exists(index_html_path)}</p>
    <p>frontend_path exists: {os.path.exists(frontend_path)}</p>
    <p>Files in frontend: {os.listdir(frontend_path) if os.path.exists(frontend_path) else 'N/A'}</p>
    """

@app.route('/')
@app.route('/index')
def serve_frontend():
    try:
        with open(index_html_path, 'r', encoding='utf-8') as f:
            return f.read(), 200, {'Content-Type': 'text/html'}
    except Exception as e:
        print(f"Error serving frontend: {e}")
        return f"Error: {e}", 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device) if device else 'none',
        'classes': classes,
        'temperature': TEMPERATURE
    })

@app.route('/api/classes', methods=['GET'])
def get_classes():
    if model is None:
        return jsonify({'error': '模型未加载'}), 500
    return jsonify({
        'classes': classes,
        'num_classes': len(classes)
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    print(f"API /api/predict 被调用")
    if model is None:
        print("模型未加载")
        return jsonify({'error': '模型未加载'}), 500

    if 'image' not in request.files:
        print("没有上传图片")
        return jsonify({'error': '没有上传图片'}), 400

    file = request.files['image']

    if file.filename == '':
        print("没有选择文件")
        return jsonify({'error': '没有选择文件'}), 400

    if not allowed_file(file.filename):
        print("不支持的文件格式")
        return jsonify({'error': '不支持的文件格式'}), 400

    try:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"文件保存到: {filepath}")

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        image = Image.open(filepath).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        print(f"图片处理完成，tensor shape: {image_tensor.shape}")

        with torch.no_grad():
            outputs = model(image_tensor)
            logits = outputs / TEMPERATURE
            probs = torch.softmax(logits, dim=1)
            confidence, predicted = torch.max(probs, 1)

        predicted_class = classes[predicted.item()]
        confidence_score = min(confidence.item(), 1.0)
        all_probs = {cls: float(prob) for cls, prob in zip(classes, probs[0].cpu().numpy())}

        if os.path.exists(filepath):
            os.remove(filepath)

        print(f"预测结果: {predicted_class}, 置信度: {confidence_score}")
        return jsonify({
            'success': True,
            'prediction': predicted_class,
            'confidence': confidence_score,
            'probabilities': all_probs
        })

    except Exception as e:
        print(f"预测出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    if model is None:
        return jsonify({'error': '模型未加载'}), 500

    if 'images' not in request.files:
        return jsonify({'error': '没有上传图片'}), 400

    files = request.files.getlist('images')

    if len(files) == 0:
        return jsonify({'error': '没有选择文件'}), 400

    results = []

    try:
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)

                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])

                image = Image.open(filepath).convert('RGB')
                image_tensor = transform(image).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(image_tensor)
                    logits = outputs / TEMPERATURE
                    probs = torch.softmax(logits, dim=1)
                    confidence, predicted = torch.max(probs, 1)

                predicted_class = classes[predicted.item()]
                confidence_score = min(confidence.item(), 1.0)

                results.append({
                    'filename': filename,
                    'prediction': predicted_class,
                    'confidence': confidence_score
                })

                if os.path.exists(filepath):
                    os.remove(filepath)

        return jsonify({
            'success': True,
            'results': results
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_the_model()
    print("\n已注册的路由:")
    for rule in app.url_map.iter_rules():
        print(f"  {rule.endpoint}: {rule.rule}")
    app.run(host='0.0.0.0', port=5000, debug=False)