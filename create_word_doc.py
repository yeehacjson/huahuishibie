from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

def set_cell_shading(cell, color):
    shading_elm = OxmlElement('w:shd')
    shading_elm.set(qn('w:fill'), color)
    cell._tc.get_or_add_tcPr().append(shading_elm)

def create_table_with_style(doc, rows, cols, data, header_color="4472C4"):
    table = doc.add_table(rows=rows, cols=cols)
    table.style = 'Table Grid'

    for i, row_data in enumerate(data):
        row = table.rows[i]
        for j, cell_text in enumerate(row_data):
            cell = row.cells[j]
            cell.text = str(cell_text)

            if i == 0:
                set_cell_shading(cell, header_color)
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
                        run.font.size = Pt(11)
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.font.size = Pt(10)
                    if j == 0:
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    else:
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    return table

doc = Document()

title = doc.add_heading('花卉识别系统', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

subtitle = doc.add_paragraph('—— 基于深度学习的花卉图像分类系统项目介绍')
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in subtitle.runs:
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(68, 114, 196)

doc.add_paragraph()

doc.add_heading('一、项目概述', level=1)

doc.add_paragraph(
    '花卉识别系统是一个基于深度学习技术的图像分类项目，能够自动识别五种常见的花卉类型：'
    '雏菊（daisy）、蒲公英（dandelion）、玫瑰（roses）、向日葵（sunflowers）和郁金香（tulips）。'
    '该项目采用 PyTorch 深度学习框架，结合 Flask Web 框架实现了一个完整的端到端花卉识别解决方案，'
    '包括模型训练、评估和 Web 服务部署三大核心功能模块。'
)

doc.add_heading('1.1 项目背景', level=2)
doc.add_paragraph(
    '随着深度学习技术在计算机视觉领域的快速发展，图像分类任务取得了突破性进展。'
    '花卉识别作为图像分类的经典应用场景之一，具有重要的实际应用价值和研究意义。'
    '本项目旨在构建一个高精度、高可靠性的花卉图像分类系统，为植物识别、园艺辅助、'
    '生态监测等领域提供技术支持。'
)

doc.add_heading('1.2 项目目标', level=2)
goals = [
    ['目标编号', '具体目标', '实现指标'],
    ['目标1', '构建高精度的花卉分类模型', '准确率 ≥ 95%'],
    ['目标2', '实现模型的多场景适用性', '支持5种花卉分类'],
    ['目标3', '提供友好的用户交互界面', 'Web端实时预测'],
    ['目标4', '实现完善的模型评估体系', '多维度性能评估'],
]

create_table_with_style(doc, 5, 3, goals)

doc.add_paragraph()
doc.add_heading('1.3 项目性能指标', level=2)

performance = [
    ['评估指标', '数值', '说明'],
    ['测试集准确率', '95.88%', '364张测试图片'],
    ['验证集准确率', '97.85%', '67个训练周期后'],
    ['F1 Score (Macro)', '95.74%', '综合分类性能'],
    ['训练轮数', '67 epochs', '早停机制控制'],
    ['使用设备', 'NVIDIA GPU (CUDA)', 'GPU加速训练'],
]

create_table_with_style(doc, 6, 3, performance)

doc.add_page_break()

doc.add_heading('二、项目架构', level=1)

doc.add_paragraph('项目采用前后端分离的架构设计，整体结构如下：')

doc.add_heading('2.1 目录结构', level=2)

structure = [
    ['目录/文件', '类型', '说明'],
    ['backend/', '目录', 'Flask Web 服务后端'],
    ['backend/app.py', '文件', 'API 接口实现、模型加载、预测服务'],
    ['frontend/', '目录', '前端页面资源'],
    ['frontend/index.html', '文件', 'Web 交互界面'],
    ['models/', '目录', '模型存储目录'],
    ['models/flower_model.pth', '文件', '训练好的模型权重文件'],
    ['outputs/', '目录', '评估输出目录'],
    ['outputs/evaluation_metrics.json', '文件', '评估指标数据(JSON格式)'],
    ['outputs/evaluation_report.yaml', '文件', '评估报告(YAML格式)'],
    ['train1.py', '文件', '主要训练脚本'],
    ['train2.py', '文件', '备用训练脚本'],
    ['continue_train.py', '文件', '断点续训脚本'],
    ['high_accuracy_train.py', '文件', '高精度训练配置'],
    ['model.py', '文件', '模型定义（支持多种架构）'],
    ['data_loader.py', '文件', '数据加载与预处理'],
    ['evaluate.py', '文件', '模型评估脚本'],
    ['config.json', '文件', '项目配置文件'],
    ['requirements.txt', '文件', 'Python 依赖列表'],
]

create_table_with_style(doc, 19, 3, structure)

doc.add_paragraph()
doc.add_heading('2.2 系统架构图', level=2)

doc.add_paragraph(
    '系统采用三层架构设计：\n'
    '• 表示层（Presentation Layer）：前端 HTML/JavaScript 实现用户交互界面\n'
    '• 业务逻辑层（Business Logic Layer）：Flask API 处理请求、调用模型预测\n'
    '• 数据访问层（Data Access Layer）：PyTorch 模型处理图像数据和分类逻辑'
)

doc.add_heading('2.3 技术栈概览', level=2)

tech_stack = [
    ['技术类别', '技术选型', '版本要求'],
    ['深度学习框架', 'PyTorch', '≥ 2.0.0'],
    ['计算机视觉', 'TorchVision', '≥ 0.15.0'],
    ['Web 框架', 'Flask', '≥ 2.3.0'],
    ['跨域支持', 'Flask-CORS', '≥ 4.0.0'],
    ['图像处理', 'Pillow', '≥ 9.0.0'],
    ['数值计算', 'NumPy', '≥ 1.24.0'],
    ['机器学习', 'scikit-learn', '≥ 1.2.0'],
    ['数据可视化', 'Matplotlib', '≥ 3.7.0'],
    ['HTTP 客户端', 'Requests', '≥ 2.28.0'],
]

create_table_with_style(doc, 10, 3, tech_stack)

doc.add_page_break()

doc.add_heading('三、环境搭建', level=1)

doc.add_heading('3.1 系统要求', level=2)

requirements = [
    ['配置项', '最低要求', '推荐配置'],
    ['操作系统', 'Windows 10 / Linux / macOS', 'Windows 10 64位'],
    ['Python 版本', 'Python 3.8+', 'Python 3.10+'],
    ['内存', '8 GB RAM', '16 GB RAM'],
    ['存储空间', '10 GB 可用空间', '20 GB SSD'],
    ['GPU（可选）', 'NVIDIA GPU 4GB', 'NVIDIA RTX 3060 12GB'],
    ['CUDA（可选）', 'CUDA 11.0+', 'CUDA 11.8'],
]

create_table_with_style(doc, 7, 3, requirements)

doc.add_paragraph()
doc.add_heading('3.2 安装步骤', level=2)

doc.add_paragraph('步骤 1：进入项目目录')
doc.add_paragraph('cd c:\\Users\\23113\\Desktop\\huahua', style='Quote')

doc.add_paragraph('步骤 2：创建 Python 虚拟环境（推荐）')
doc.add_paragraph(
    '使用虚拟环境可以隔离项目依赖，避免与其他项目冲突。'
    '执行以下命令创建并激活虚拟环境：'
)
doc.add_paragraph('python -m venv .venv', style='Quote')
doc.add_paragraph('.venv\\Scripts\\activate', style='Quote')

doc.add_paragraph('步骤 3：安装项目依赖')
doc.add_paragraph('pip install -r requirements.txt', style='Quote')

doc.add_paragraph('步骤 4：验证安装')
doc.add_paragraph('python -c "import torch; print(f\'PyTorch version: {torch.__version__}\')"', style='Quote')

doc.add_heading('3.3 依赖说明', level=2)

doc.add_paragraph(
    'requirements.txt 文件包含项目所需的所有 Python 依赖包，具体如下：'
)

deps = [
    ['依赖包', '版本要求', '用途说明'],
    ['torch', '>=2.0.0', 'PyTorch 深度学习框架核心'],
    ['torchvision', '>=0.15.0', '计算机视觉工具库，提供预训练模型和图像转换'],
    ['Pillow', '>=9.0.0', 'Python 图像处理库，用于图像读取和预处理'],
    ['numpy', '>=1.24.0', 'Python 数值计算库，用于数组和矩阵运算'],
    ['matplotlib', '>=3.7.0', 'Python 数据可视化库，用于绘制训练曲线等'],
    ['scikit-learn', '>=1.2.0', '机器学习库，提供评估指标计算'],
    ['flask', '>=2.3.0', '轻量级 Web 框架，用于构建 API 服务'],
    ['flask-cors', '>=4.0.0', 'Flask 跨域资源共享扩展'],
    ['werkzeug', '>=2.3.0', 'WSGI 工具库，Flask 依赖项'],
    ['requests', '>=2.28.0', 'Python HTTP 请求库'],
    ['python-docx', '>=1.0.0', 'Word 文档处理库（本项目文档生成）'],
]

create_table_with_style(doc, 12, 3, deps)

doc.add_page_break()

doc.add_heading('四、数据集准备', level=1)

doc.add_heading('4.1 数据集来源', level=2)
doc.add_paragraph(
    '本项目使用公开的花卉图像数据集，包含 5 种花卉类别的图片。'
    '数据集存储路径：C:/Users/23113/Desktop/huahua/flower_dataset'
)

doc.add_heading('4.2 数据集结构', level=2)
doc.add_paragraph('数据集按照机器学习标准流程划分为训练集、验证集和测试集：')

doc.add_paragraph('flower_dataset/')
doc.add_paragraph('├── train/                    # 训练集（约 80%）', style='Quote')
doc.add_paragraph('│   ├── daisy/               # 雏菊类图片', style='Quote')
doc.add_paragraph('│   ├── dandelion/           # 蒲公英类图片', style='Quote')
doc.add_paragraph('│   ├── roses/               # 玫瑰类图片', style='Quote')
doc.add_paragraph('│   ├── sunflowers/          # 向日葵类图片', style='Quote')
doc.add_paragraph('│   └── tulips/              # 郁金香类图片', style='Quote')
doc.add_paragraph('├── val/                      # 验证集（约 10%）', style='Quote')
doc.add_paragraph('│   ├── daisy/', style='Quote')
doc.add_paragraph('│   ├── dandelion/', style='Quote')
doc.add_paragraph('│   ├── roses/', style='Quote')
doc.add_paragraph('│   ├── sunflowers/', style='Quote')
doc.add_paragraph('│   └── tulips/', style='Quote')
doc.add_paragraph('└── test/                     # 测试集（约 10%）', style='Quote')
doc.add_paragraph('    ├── daisy/', style='Quote')
doc.add_paragraph('    ├── dandelion/', style='Quote')
doc.add_paragraph('    ├── roses/', style='Quote')
doc.add_paragraph('    ├── sunflowers/', style='Quote')
doc.add_paragraph('    └── tulips/', style='Quote')

doc.add_heading('4.3 数据划分配置', level=2)

doc.add_paragraph('在 config.json 中可以修改数据集划分比例：')

split_config = [
    ['配置项', '数值', '说明'],
    ['train_split', '0.8', '80% 用于模型训练'],
    ['val_split', '0.1', '10% 用于超参数调优'],
    ['test_split', '0.1', '10% 用于最终性能评估'],
]

create_table_with_style(doc, 4, 3, split_config)

doc.add_heading('4.4 数据集统计', level=2)

doc.add_paragraph('数据集包含 5 种类别，共计约 3640 张图片：')

dataset_stats = [
    ['花卉类别', '英文名', '类别特点'],
    ['雏菊', 'daisy', '白色花瓣，黄色花心，经典花卉'],
    ['蒲公英', 'dandelion', '黄色花朵，绒球种子'],
    ['玫瑰', 'roses', '红色/粉色，重瓣花朵'],
    ['向日葵', 'sunflowers', '大朵黄色，圆形花盘'],
    ['郁金香', 'tulips', '杯状花朵，多种颜色'],
]

create_table_with_style(doc, 6, 3, dataset_stats)

doc.add_page_break()

doc.add_heading('五、模型设计', level=1)

doc.add_heading('5.1 预训练模型选择', level=2)
doc.add_paragraph(
    '本项目基于 ImageNet 预训练的深度神经网络模型进行迁移学习。'
    '提供了三种模型架构供用户选择，通过修改 model.py 中的参数即可切换：'
)

models_info = [
    ['模型名称', '参数量', '特点', '适用场景'],
    ['ResNet34', '21.8M', '轻量级，速度快', '快速实验、边缘部署'],
    ['ResNet50', '25.6M', '中等规模，精度较高', '平衡精度与速度'],
    ['EfficientNet-B0', '5.3M', '高精度，参数效率高', '高精度需求（默认）'],
]

create_table_with_style(doc, 4, 4, models_info)

doc.add_paragraph()
doc.add_paragraph('默认使用 EfficientNet-B0 模型，可通过修改代码切换：')

doc.add_paragraph("model = create_model(num_classes=5, model_name='efficientnet_b0')  # 默认", style='Quote')
doc.add_paragraph("model = create_model(num_classes=5, model_name='resnet34')  # 切换为 ResNet34", style='Quote')
doc.add_paragraph("model = create_model(num_classes=5, model_name='resnet50')  # 切换为 ResNet50", style='Quote')

doc.add_heading('5.2 模型结构详解（EfficientNet-B0）', level=2)

doc.add_paragraph('原始 EfficientNet-B0 的分类器被替换为自定义分类头：')

doc.add_paragraph('model.classifier = nn.Sequential(', style='Quote')
doc.add_paragraph('    nn.Dropout(p=0.4, inplace=True),      # 40% dropout 防止过拟合', style='Quote')
doc.add_paragraph('    nn.Linear(1280, 512),                  # 全连接层 1280->512', style='Quote')
doc.add_paragraph('    nn.BatchNorm1d(512),                   # 批归一化', style='Quote')
doc.add_paragraph('    nn.SiLU(inplace=True),                # SiLU 激活函数', style='Quote')
doc.add_paragraph('    nn.Dropout(p=0.3),                    # 30% dropout', style='Quote')
doc.add_paragraph('    nn.Linear(512, 256),                 # 全连接层 512->256', style='Quote')
doc.add_paragraph('    nn.BatchNorm1d(256),                   # 批归一化', style='Quote')
doc.add_paragraph('    nn.SiLU(inplace=True),                # SiLU 激活函数', style='Quote')
doc.add_paragraph('    nn.Dropout(p=0.2),                    # 20% dropout', style='Quote')
doc.add_paragraph('    nn.Linear(256, 5)                     # 输出层 256->5（5个类别）', style='Quote')
doc.add_paragraph(')', style='Quote')

doc.add_heading('5.3 模型保存与加载', level=2)

doc.add_paragraph('模型保存格式（torch.save）：')

doc.add_paragraph('torch.save({', style='Quote')
doc.add_paragraph('    \'model_state_dict\': model.state_dict(),', style='Quote')
doc.add_paragraph('    \'model_name\': model_name,', style='Quote')
doc.add_paragraph('    \'num_classes\': 5,', style='Quote')
doc.add_paragraph('    \'classes\': [\'daisy\', \'dandelion\', \'roses\', \'sunflowers\', \'tulips\']', style='Quote')
doc.add_paragraph('}, \'models/flower_model.pth\')', style='Quote')

doc.add_page_break()

doc.add_heading('六、训练流程', level=1)

doc.add_heading('6.1 数据预处理', level=2)

doc.add_paragraph('训练集采用复杂的数据增强策略以提高模型泛化能力：')

doc.add_paragraph('transform_train = transforms.Compose([', style='Quote')
doc.add_paragraph('    transforms.Resize((256, 256)),', style='Quote')
doc.add_paragraph('    transforms.RandomCrop(224),', style='Quote')
doc.add_paragraph('    transforms.RandomHorizontalFlip(p=0.5),    # 50% 概率水平翻转', style='Quote')
doc.add_paragraph('    transforms.RandomVerticalFlip(p=0.3),      # 30% 概率垂直翻转', style='Quote')
doc.add_paragraph('    transforms.RandomRotation(45),              # 随机旋转 ±45°', style='Quote')
doc.add_paragraph('    transforms.ColorJitter(brightness=0.3, contrast=0.3,', style='Quote')
doc.add_paragraph('                         saturation=0.3, hue=0.15),', style='Quote')
doc.add_paragraph('    transforms.RandomAffine(degrees=0, translate=(0.15, 0.15),', style='Quote')
doc.add_paragraph('                         scale=(0.85, 1.15)),', style='Quote')
doc.add_paragraph('    transforms.ToTensor(),', style='Quote')
doc.add_paragraph('    transforms.Normalize(mean=[0.485, 0.456, 0.406],', style='Quote')
doc.add_paragraph('                         std=[0.229, 0.224, 0.225]),', style='Quote')
doc.add_paragraph('    transforms.RandomErasing(p=0.4, scale=(0.02, 0.25))', style='Quote')
doc.add_paragraph('])', style='Quote')

doc.add_paragraph()
doc.add_paragraph('验证/测试集采用确定性预处理（无数据增强）：')

doc.add_paragraph('transform_val = transforms.Compose([', style='Quote')
doc.add_paragraph('    transforms.Resize((224, 224)),', style='Quote')
doc.add_paragraph('    transforms.ToTensor(),', style='Quote')
doc.add_paragraph('    transforms.Normalize(mean=[0.485, 0.456, 0.406],', style='Quote')
doc.add_paragraph('                         std=[0.229, 0.224, 0.225])', style='Quote')
doc.add_paragraph('])', style='Quote')

doc.add_heading('6.2 核心训练策略', level=2)

doc.add_heading('（1）MixUp 数据增强', level=3)
doc.add_paragraph(
    'MixUp 是一种数据增强技术，通过线性插值混合两张图像及其标签，'
    '可以有效减少模型对对抗样本的敏感性，提高泛化能力。'
)

doc.add_paragraph('mixed_x = lam * x + (1 - lam) * x[index]', style='Quote')
doc.add_paragraph('loss = lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)', style='Quote')

doc.add_heading('（2）Label Smoothing', level=3)
doc.add_paragraph(
    'Label Smoothing 将硬标签转换为软标签（添加噪声），'
    '防止模型过度自信，提高泛化性能。'
)
doc.add_paragraph("criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 平滑系数 0.1", style='Quote')

doc.add_heading('（3）学习率调度', level=3)
doc.add_paragraph('OneCycleLR 单周期学习率调度：')
doc.add_paragraph('scheduler = OneCycleLR(optimizer, max_lr=lr*10, epochs=epochs, steps_per_epoch=len(train_loader))', style='Quote')

doc.add_heading('（4）早停策略', level=3)
doc.add_paragraph('当验证集准确率连续 5 个 epoch 没有提升时自动停止训练：')
doc.add_paragraph('patience = 5  # 早停耐心值', style='Quote')

doc.add_heading('（5）优化器配置', level=3)
doc.add_paragraph('optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)', style='Quote')

doc.add_heading('6.3 训练脚本使用', level=2)

train_commands = [
    ['命令', '脚本文件', '适用场景'],
    ['python train1.py', 'train1.py', '标准训练流程'],
    ['python high_accuracy_train.py', 'high_accuracy_train.py', '追求更高精度'],
    ['python continue_train.py', 'continue_train.py', '从检查点恢复训练'],
    ['python train2.py', 'train2.py', '备用训练配置'],
]

create_table_with_style(doc, 5, 3, train_commands)

doc.add_page_break()

doc.add_heading('七、评估与分析', level=1)

doc.add_heading('7.1 评估脚本', level=2)
doc.add_paragraph('运行评估：')
doc.add_paragraph('python evaluate.py', style='Quote')

doc.add_heading('7.2 评估指标详解', level=2)

doc.add_paragraph('（1）总体性能指标：')

overall_metrics = [
    ['指标名称', '数值', '说明'],
    ['Accuracy（准确率）', '95.88%', '正确预测样本数 / 总样本数'],
    ['F1 Score (Macro)', '95.74%', '各类 F1 的宏平均'],
    ['总测试样本数', '364', '测试集样本数量'],
    ['正确预测数', '349', '预测正确的样本数'],
    ['错误预测数', '15', '预测错误的样本数'],
]

create_table_with_style(doc, 6, 3, overall_metrics)

doc.add_paragraph()
doc.add_paragraph('（2）各类别详细指标：')

per_class_metrics = [
    ['花卉类别', 'Precision', 'Recall', 'F1-Score', 'Support'],
    ['daisy (雏菊)', '95.38%', '98.41%', '96.88%', '63'],
    ['dandelion (蒲公英)', '100%', '100%', '100%', '89'],
    ['roses (玫瑰)', '95.08%', '90.63%', '92.80%', '64'],
    ['sunflowers (向日葵)', '100%', '94.20%', '97.01%', '69'],
    ['tulips (郁金香)', '89.29%', '94.94%', '92.01%', '79'],
]

create_table_with_style(doc, 6, 5, per_class_metrics)

doc.add_paragraph()
doc.add_paragraph('指标说明：')
doc.add_paragraph('• Precision（精确率）：预测为该类别的样本中，实际为该类别的比例')
doc.add_paragraph('• Recall（召回率）：实际为该类别的样本中，被正确预测的比例')
doc.add_paragraph('• F1-Score：精确率和召回率的调和平均数')
doc.add_paragraph('• Support：该类别的测试样本数量')

doc.add_heading('7.3 评估可视化', level=2)
doc.add_paragraph('评估脚本会生成以下可视化图表：')
doc.add_paragraph('• 混淆矩阵（Confusion Matrix）：展示各类的预测正确/错误情况')
doc.add_paragraph('• 分类报告（Classification Report）：包含各类别的 Precision/Recall/F1')
doc.add_paragraph('• 评估报告文件：outputs/evaluation_metrics.json 和 evaluation_report.yaml')

doc.add_page_break()

doc.add_heading('八、Web 服务部署', level=1)

doc.add_heading('8.1 启动服务', level=2)

doc.add_paragraph('cd backend', style='Quote')
doc.add_paragraph('python app.py', style='Quote')

doc.add_heading('8.2 服务地址', level=2)

service_urls = [
    ['服务', '地址', '功能'],
    ['Web 界面', 'http://localhost:5000', '交互式图片上传与预测'],
    ['健康检查', 'http://localhost:5000/api/health', '检查服务状态'],
    ['获取类别', 'http://localhost:5000/api/classes', '获取花卉类别列表'],
    ['图片预测', 'http://localhost:5000/api/predict', '单张图片分类预测'],
    ['批量预测', 'http://localhost:5000/api/batch-predict', '批量图片预测'],
]

create_table_with_style(doc, 6, 3, service_urls)

doc.add_heading('8.3 API 使用示例', level=2)

doc.add_paragraph('健康检查：')
doc.add_paragraph('curl http://localhost:5000/api/health', style='Quote')

doc.add_paragraph()
doc.add_paragraph('单张图片预测：')
doc.add_paragraph('curl -X POST -F "image=@flower.jpg" http://localhost:5000/api/predict', style='Quote')

doc.add_paragraph()
doc.add_paragraph('响应示例：')
doc.add_paragraph('{', style='Quote')
doc.add_paragraph('    "success": true,', style='Quote')
doc.add_paragraph('    "prediction": "sunflowers",', style='Quote')
doc.add_paragraph('    "confidence": 0.9876,', style='Quote')
doc.add_paragraph('    "probabilities": {', style='Quote')
doc.add_paragraph('        "daisy": 0.002,', style='Quote')
doc.add_paragraph('        "dandelion": 0.001,', style='Quote')
doc.add_paragraph('        "roses": 0.003,', style='Quote')
doc.add_paragraph('        "sunflowers": 0.987,', style='Quote')
doc.add_paragraph('        "tulips": 0.007', style='Quote')
doc.add_paragraph('    }', style='Quote')
doc.add_paragraph('}', style='Quote')

doc.add_heading('8.4 前端功能', level=2)
doc.add_paragraph('frontend/index.html 提供以下功能：')
doc.add_paragraph('• 图片上传：支持拖拽或点击上传')
doc.add_paragraph('• 实时预测：上传后立即显示预测结果')
doc.add_paragraph('• 置信度展示：显示各花卉类别的概率分布')
doc.add_paragraph('• 预测结果：显示识别出的花卉名称')

doc.add_page_break()

doc.add_heading('九、核心代码解析', level=1)

doc.add_heading('9.1 数据加载模块（data_loader.py）', level=2)

doc.add_paragraph('prepare_dataset() 函数负责加载和划分数据集：')

doc.add_paragraph('def prepare_dataset():', style='Quote')
doc.add_paragraph('    """准备数据集，返回数据加载器和类别列表"""', style='Quote')
doc.add_paragraph('    config = get_config()  # 读取配置文件', style='Quote')
doc.add_paragraph('    data_dir = \'C:/Users/23113/Desktop/huahua/flower_dataset\'', style='Quote')
doc.add_paragraph('    ', style='Quote')
doc.add_paragraph('    # 创建数据转换器', style='Quote')
doc.add_paragraph('    transform_train = transforms.Compose([...])', style='Quote')
doc.add_paragraph('    transform_val = transforms.Compose([...])', style='Quote')
doc.add_paragraph('    ', style='Quote')
doc.add_paragraph('    # 加载 ImageFolder 数据集', style='Quote')
doc.add_paragraph('    train_dataset = torchvision.datasets.ImageFolder(', style='Quote')
doc.add_paragraph('        root=train_dir, transform=transform_train)', style='Quote')
doc.add_paragraph('    ', style='Quote')
doc.add_paragraph('    # 创建 DataLoader', style='Quote')
doc.add_paragraph('    train_loader = DataLoader(', style='Quote')
doc.add_paragraph('        train_dataset, batch_size=32, shuffle=True)', style='Quote')
doc.add_paragraph('    ', style='Quote')
doc.add_paragraph('    return train_loader, val_loader, test_loader, classes', style='Quote')

doc.add_heading('9.2 模型定义模块（model.py）', level=2)

doc.add_paragraph('模型工厂函数 create_model()：')

doc.add_paragraph('def create_model(num_classes=5, model_name=\'resnet34\'):', style='Quote')
doc.add_paragraph('    """创建花卉分类模型"""', style='Quote')
doc.add_paragraph('    if model_name == \'efficientnet_b0\':', style='Quote')
doc.add_paragraph('        return create_efficientnet_model(num_classes)', style='Quote')
doc.add_paragraph('    elif model_name == \'resnet50\':', style='Quote')
doc.add_paragraph('        return create_resnet50_model(num_classes)', style='Quote')
doc.add_paragraph('    else:', style='Quote')
doc.add_paragraph('        return create_resnet34_model(num_classes)', style='Quote')

doc.add_heading('9.3 Web 服务模块（backend/app.py）', level=2)

doc.add_paragraph('模型加载函数：')

doc.add_paragraph('def load_the_model():', style='Quote')
doc.add_paragraph('    """加载训练好的模型到内存"""', style='Quote')
doc.add_paragraph('    device = torch.device(\'cuda\' if torch.cuda.is_available() else \'cpu\')', style='Quote')
doc.add_paragraph('    checkpoint = torch.load(model_path, map_location=device)', style='Quote')
doc.add_paragraph('    model_state_dict = checkpoint[\'model_state_dict\']', style='Quote')
doc.add_paragraph('    classes = checkpoint.get(\'classes\', [...])', style='Quote')
doc.add_paragraph('    ', style='Quote')
doc.add_paragraph('    model = models.efficientnet_b0(weights=None)', style='Quote')
doc.add_paragraph('    model.classifier[1] = nn.Linear(..., len(classes))', style='Quote')
doc.add_paragraph('    model.load_state_dict(model_state_dict)', style='Quote')
doc.add_paragraph('    model.eval()  # 切换到评估模式', style='Quote')
doc.add_paragraph('    return model, classes', style='Quote')

doc.add_paragraph()
doc.add_paragraph('预测 API 端点：')

doc.add_paragraph('@app.route(\'/api/predict\', methods=[\'POST\'])', style='Quote')
doc.add_paragraph('def predict():', style='Quote')
doc.add_paragraph('    """图片预测接口"""', style='Quote')
doc.add_paragraph('    file = request.files[\'image\']', style='Quote')
doc.add_paragraph('    image = Image.open(file).convert(\'RGB\')', style='Quote')
doc.add_paragraph('    image_tensor = transform(image).unsqueeze(0).to(device)', style='Quote')
doc.add_paragraph('    ', style='Quote')
doc.add_paragraph('    with torch.no_grad():', style='Quote')
doc.add_paragraph('        outputs = model(image_tensor)', style='Quote')
doc.add_paragraph('        probs = torch.softmax(outputs / TEMPERATURE, dim=1)', style='Quote')
doc.add_paragraph('        confidence, predicted = torch.max(probs, 1)', style='Quote')
doc.add_paragraph('    ', style='Quote')
doc.add_paragraph('    return jsonify({', style='Quote')
doc.add_paragraph('        \'prediction\': classes[predicted.item()],', style='Quote')
doc.add_paragraph('        \'confidence\': confidence.item(),', style='Quote')
doc.add_paragraph('        \'probabilities\': {...}', style='Quote')
doc.add_paragraph('    })', style='Quote')

doc.add_page_break()

doc.add_heading('十、项目亮点', level=1)

highlights = [
    ['序号', '亮点', '详细说明'],
    ['1', '多种模型架构支持', '支持 ResNet34、ResNet50、EfficientNet-B0 三种预训练模型，可根据需求灵活切换'],
    ['2', '强大的数据增强', '集成 8 种数据增强技术（裁剪、翻转、旋转、颜色抖动、仿射变换、随机擦除等）'],
    ['3', '先进的训练策略', '采用 MixUp、Label Smoothing、Early Stopping 等技术提升模型泛化能力'],
    ['4', '智能学习率调度', '支持 OneCycleLR 和 CosineAnnealingWarmRestarts 两种学习率调度策略'],
    ['5', '多 GPU 并行训练', '通过 DataParallel 支持多 GPU 并行训练，加速模型开发'],
    ['6', '断点续训功能', '支持从检查点恢复训练，避免因意外中断导致前功尽弃'],
    ['7', '完善的评估体系', '提供混淆矩阵、分类报告、准确率、F1 等多维度评估指标'],
    ['8', '友好的 Web 界面', '基于 Flask 和 HTML 实现交互式图片上传与实时预测功能'],
    ['9', 'RESTful API 设计', '提供标准化的 API 接口，便于与其他系统集成'],
    ['10', '配置化管理', '通过 config.json 统一管理项目参数，方便参数调优'],
]

create_table_with_style(doc, 11, 3, highlights)

doc.add_page_break()

doc.add_heading('十一、配置说明', level=1)

doc.add_paragraph('编辑 config.json 文件可以修改项目的各项配置参数：')

doc.add_paragraph('{', style='Quote')
doc.add_paragraph('    "project_name": "flower-detection",', style='Quote')
doc.add_paragraph('    "flower_classes": [', style='Quote')
doc.add_paragraph('        "daisy",', style='Quote')
doc.add_paragraph('        "dandelion",', style='Quote')
doc.add_paragraph('        "roses",', style='Quote')
doc.add_paragraph('        "sunflowers",', style='Quote')
doc.add_paragraph('        "tulips"', style='Quote')
doc.add_paragraph('    ],', style='Quote')
doc.add_paragraph('    "image_size": 224,              # 输入图片尺寸', style='Quote')
doc.add_paragraph('    "batch_size": 32,                # 批处理大小', style='Quote')
doc.add_paragraph('    "num_epochs": 20,                # 最大训练轮数', style='Quote')
doc.add_paragraph('    "learning_rate": 0.001,          # 初始学习率', style='Quote')
doc.add_paragraph('    "train_split": 0.8,              # 训练集比例', style='Quote')
doc.add_paragraph('    "val_split": 0.1,                # 验证集比例', style='Quote')
doc.add_paragraph('    "test_split": 0.1,               # 测试集比例', style='Quote')
doc.add_paragraph('    "model_save_path": "models/flower_model.pth",', style='Quote')
doc.add_paragraph('    "data_dir": "flower_dataset"     # 数据集路径', style='Quote')
doc.add_paragraph('}', style='Quote')

doc.add_heading('配置参数说明', level=2)

config_params = [
    ['参数名称', '默认值', '说明'],
    ['project_name', 'flower-detection', '项目名称'],
    ['flower_classes', '[5个类别]', '花卉类别列表'],
    ['image_size', '224', '模型输入图片尺寸'],
    ['batch_size', '32', '训练时每个 batch 的样本数'],
    ['num_epochs', '20', '最大训练轮数'],
    ['learning_rate', '0.001', 'AdamW 优化器初始学习率'],
    ['train_split', '0.8', '训练集划分比例'],
    ['val_split', '0.1', '验证集划分比例'],
    ['test_split', '0.1', '测试集划分比例'],
    ['model_save_path', 'models/flower_model.pth', '模型保存路径'],
    ['data_dir', 'flower_dataset', '数据集根目录'],
]

create_table_with_style(doc, 12, 3, config_params)

doc.add_page_break()

doc.add_heading('十二、常见问题与解决方案', level=1)

doc.add_heading('Q1: 模型文件不存在怎么办？', level=2)
doc.add_paragraph('A: 需要先运行训练脚本生成模型：')
doc.add_paragraph('python train1.py', style='Quote')

doc.add_heading('Q2: CUDA 不可用怎么训练？', level=2)
doc.add_paragraph('A: 代码会自动检测 GPU 可用性，如无 GPU 会自动切换到 CPU 训练，但训练速度会较慢。')

doc.add_heading('Q3: 如何切换不同的模型架构？', level=2)
doc.add_paragraph('A: 修改 model.py 中的 create_model() 函数调用参数，或修改 train1.py 中的模型创建代码。')

doc.add_heading('Q4: 训练过程中显存不足怎么办？', level=2)
doc.add_paragraph('A: 减小 config.json 中的 batch_size 参数（如从 32 改为 16 或 8）。')

doc.add_heading('Q5: Web 服务启动失败怎么解决？', level=2)
doc.add_paragraph('A: 检查 5000 端口是否被占用，或修改 backend/app.py 中的端口号。')

doc.add_heading('Q6: 如何提高模型准确率？', level=2)
doc.add_paragraph('A: 可以尝试以下方法：')
doc.add_paragraph('• 增加训练轮数（修改 num_epochs）')
doc.add_paragraph('• 调整学习率')
doc.add_paragraph('• 使用更大的模型架构（如 EfficientNet-B0）')
doc.add_paragraph('• 增加数据增强强度')
doc.add_paragraph('• 使用 high_accuracy_train.py 进行高精度训练')

doc.add_page_break()

doc.add_heading('十三、总结与展望', level=1)

doc.add_paragraph(
    '本花卉识别系统是一个完整的深度学习项目，涵盖了从数据准备、模型设计、'
    '训练优化到 Web 服务部署的全流程。项目在测试集上达到了 95.88% 的准确率，'
    '能够有效识别五种常见的花卉类型。'
)

doc.add_paragraph()
doc.add_paragraph('未来可能的扩展方向：')
doc.add_paragraph('1. 增加更多花卉类别，构建更全面的花卉识别系统')
doc.add_paragraph('2. 集成目标检测功能，实现多花卉同时识别')
doc.add_paragraph('3. 部署到移动端，实现手机端实时花卉识别')
doc.add_paragraph('4. 结合知识图谱，提供花卉相关知识介绍')
doc.add_paragraph('5. 开发花卉生长阶段识别功能')

doc.add_paragraph()
doc.add_paragraph()

footer = doc.add_paragraph('—— 项目完 ——')
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in footer.runs:
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(68, 114, 196)

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '花卉识别系统_项目介绍.docx')
doc.save(output_path)
print(f"Word 文档已生成: {output_path}")
