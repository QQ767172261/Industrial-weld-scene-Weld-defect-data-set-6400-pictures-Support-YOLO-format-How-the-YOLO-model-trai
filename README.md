焊缝缺陷数据集 6400张图片 支持YOLO格式
图片清晰，带标注，直接可以用YOLO系列模型训练
适合做焊缝检测、裂纹、孔洞、飞溅、焊接线等目标识别
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/61b45d0223d54ada9e1305fdb06a0a7a.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2c942e72e021469f8c3f0c8429526410.png)


标注：
Crack 裂纹
Porosity 气孔
Spatters 焊渣
Welding line 熔接线

# 焊缝缺陷目标检测数据集 完整说明 + YOLO训练代码
## 一、数据集核心信息表
| 项目 | 详情 |
| ---- | ---- |
| 数据总量 | 6400张 工业焊缝实拍图像 |
| 标注格式 | 标准YOLO .txt 格式，每张图对应同名标签文件 |
| 目标类别 | 4类焊缝缺陷+1类焊接线，共4个检测类别 |
| 适用场景 | 工业焊缝质量检测、缺陷识别、智能制造项目、学业研究实验 |
| 图像特点 | 工业现场实拍，覆盖不同光照、角度、焊缝类型，画面清晰，缺陷特征明确 |
| 数据划分 | 推荐训练集:验证集:测试集 = 8:1:1，可直接使用预设划分 |
| 适配模型 | YOLOv5/YOLOv8/YOLOv11 全系列目标检测模型 |

## 二、数据集类别详情表
| 类别ID | 英文名称 | 中文名称 | 检测目标 |
| ---- | ---- | ---- | ---- |
| 0 | Crack | 裂纹 | 焊缝表面的裂纹、开裂缺陷 |
| 1 | Porosity | 气孔 | 焊缝内部/表面的气孔、空洞缺陷 |
| 2 | Spatters | 焊渣/飞溅 | 焊缝表面的焊渣、焊接飞溅物 |
| 3 | Welding line | 熔接线/焊缝 | 焊缝的熔合线、焊接轨迹 |

## 三、标注格式说明表
| 格式类型 | 规则说明 | 示例 |
| ---- | ---- | ---- |
| YOLO TXT | 每行格式：`类别ID x y w h`，坐标为**归一化值**（0-1之间），顺序为：类别ID、中心点x、中心点y、宽度w、高度h | `0 0.425 0.318 0.224 0.196`（裂纹）<br>`1 0.510 0.422 0.081 0.075`（气孔） |
| VOC XML | （可选兼容）标准PASCAL VOC格式，包含图片尺寸、目标边界框、类别名称 | 见下方格式转换脚本 |

---

## 四、数据集目录结构（标准YOLO格式）
```
weld_defect_dataset/
├── images/
│   ├── train/        # 训练集图片（约5120张）
│   ├── val/          # 验证集图片（约640张）
│   └── test/         # 测试集图片（约640张）
├── labels/
│   ├── train/        # 训练集YOLO标签(.txt)
│   ├── val/          # 验证集YOLO标签(.txt)
│   └── test/         # 测试集YOLO标签(.txt)
└── weld_defect.yaml  # YOLO数据集配置文件
```

---

## 五、数据集配置文件 `weld_defect.yaml`
放在数据集根目录，直接复制使用，适配YOLO全系列训练：
```yaml
# 数据集根路径（根据你的实际文件路径修改）
path: ./weld_defect_dataset
train: images/train
val: images/val
test: images/test

# 类别数量 & 类别名称（和标注ID严格对应）
nc: 4
names:
  0: Crack
  1: Porosity
  2: Spatters
  3: Welding line
```

---

## 六、环境依赖安装
```bash
# 安装YOLO核心库+工业场景辅助依赖
pip install ultralytics opencv-python numpy tqdm lxml
```

---

## 七、配套辅助脚本
### 1. 数据集自动划分脚本（8:1:1拆分）
如果你的数据集还未划分，运行该脚本自动拆分图片+标签到训练/验证/测试集：
```python
import os
import random
import shutil

# 配置参数
img_dir = "./weld_defect_dataset/JPEGImages"  # 你的原图文件夹
label_dir = "./weld_defect_dataset/labels"    # 你的标签文件夹
save_root = "./weld_defect_dataset"
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# 创建标准目录
def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# 生成目录路径
img_train = os.path.join(save_root, "images/train")
img_val = os.path.join(save_root, "images/val")
img_test = os.path.join(save_root, "images/test")
label_train = os.path.join(save_root, "labels/train")
label_val = os.path.join(save_root, "labels/val")
label_test = os.path.join(save_root, "labels/test")

# 创建所有目录
for d in [img_train, img_val, img_test, label_train, label_val, label_test]:
    make_dir(d)

# 获取所有图片文件
img_list = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png", ".jpeg"))]
random.shuffle(img_list)  # 随机打乱
total_num = len(img_list)

# 计算划分数量
train_num = int(total_num * train_ratio)
val_num = int(total_num * val_ratio)

# 拆分数据集
train_set = img_list[:train_num]
val_set = img_list[train_num:train_num + val_num]
test_set = img_list[train_num + val_num:]

# 复制文件函数
def copy_files(file_list, dst_img, dst_label):
    for file in file_list:
        name = os.path.splitext(file)[0]
        # 复制图片
        shutil.copy(os.path.join(img_dir, file), os.path.join(dst_img, file))
        # 复制对应标签
        txt_file = name + ".txt"
        if os.path.exists(os.path.join(label_dir, txt_file)):
            shutil.copy(os.path.join(label_dir, txt_file), os.path.join(dst_label, txt_file))

# 执行复制
copy_files(train_set, img_train, label_train)
copy_files(val_set, img_val, label_val)
copy_files(test_set, img_test, label_test)

print(f"数据集划分完成：")
print(f"训练集：{len(train_set)} 张")
print(f"验证集：{len(val_set)} 张")
print(f"测试集：{len(test_set)} 张")
```

### 2. VOC XML 转 YOLO TXT 格式转换脚本
如果你的标注是VOC格式，运行该脚本一键转为YOLO格式：
```python
import os
import xml.etree.ElementTree as ET

# 类别映射（和yaml文件严格对应）
class_names = ["Crack", "Porosity", "Spatters", "Welding line"]
xml_dir = "./weld_defect_dataset/Annotations"  # VOC标签文件夹
save_txt_dir = "./weld_defect_dataset/labels"  # 输出YOLO标签文件夹

# 创建输出目录
if not os.path.exists(save_txt_dir):
    os.makedirs(save_txt_dir)

# 转换函数
def xml_to_yolo(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    # 获取图片尺寸
    size = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)
    
    # 生成txt文件路径
    txt_name = os.path.basename(xml_file).replace(".xml", ".txt")
    txt_path = os.path.join(save_txt_dir, txt_name)
    
    with open(txt_path, "w", encoding="utf-8") as f:
        # 遍历所有目标
        for obj in root.iter("object"):
            cls_name = obj.find("name").text
            if cls_name not in class_names:
                continue
            cls_id = class_names.index(cls_name)
            # 获取边界框坐标
            bndbox = obj.find("bndbox")
            x1 = float(bndbox.find("xmin").text)
            y1 = float(bndbox.find("ymin").text)
            x2 = float(bndbox.find("xmax").text)
            y2 = float(bndbox.find("ymax").text)
            
            # 转换为YOLO归一化格式
            x_center = (x1 + x2) / 2.0 / img_w
            y_center = (y1 + y2) / 2.0 / img_h
            width = (x2 - x1) / img_w
            height = (y2 - y1) / img_h
            
            # 写入txt
            f.write(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

# 批量转换
for xml_file in os.listdir(xml_dir):
    if xml_file.endswith(".xml"):
        xml_to_yolo(os.path.join(xml_dir, xml_file))
print("VOC转YOLO格式转换完成！")
```

---

## 八、YOLOv8 训练代码（工业焊缝场景优化版）
新建 `train_weld_defect.py`，直接运行即可训练：
```python
from ultralytics import YOLO

def train_weld_defect():
    # 加载预训练模型：
    # yolov8n = 轻量快速 | yolov8s = 平衡精度速度 | yolov8m = 高精度（工业检测推荐）
    model = YOLO("yolov8m.pt")

    # 工业焊缝场景专属训练参数
    results = model.train(
        data="./weld_defect_dataset/weld_defect.yaml",  # 数据集配置文件路径
        epochs=120,          # 训练轮数，工业缺陷建议100-150轮
        imgsz=640,           # 输入尺寸，小缺陷可调高至800
        batch=16,            # 批次大小，显存不足改为8/4
        device=0,            # GPU编号，无GPU改为 device="cpu"
        workers=4,            # 数据加载线程
        patience=20,         # 早停机制：20轮无精度提升则停止，防止过拟合
        pretrained=True,     # 使用COCO预训练权重
        optimizer="Adam",    # 优化器，工业场景Adam收敛更稳定
        lr0=0.001,           # 初始学习率
        lrf=0.01,
        warmup_epochs=5,     # 热身轮数，稳定训练初期
        # 数据增强配置（适配工业焊缝场景）
        mosaic=0.8,          # 马赛克增强，降低比例避免破坏缺陷特征
        mixup=0.1,
        copy_paste=0.0,
        hsv_h=0.015,         # 色相增强，适配不同光照的焊缝图像
        hsv_s=0.7,
        hsv_v=0.4,
        # 保存配置
        project="runs/weld_train",
        name="yolov8_weld_defect",
        exist_ok=True,
        # 缺陷检测专属阈值
        conf=0.25
    )
    print("训练完成！")
    print(f"最优模型保存路径：{results.save_dir / 'weights/best.pt'}")

if __name__ == "__main__":
    train_weld_defect()
```

---

## 九、推理测试代码（训练后使用）
新建 `predict_weld.py`，用于检测图片/视频/摄像头：
```python
from ultralytics import YOLO

# 加载训练好的最优模型
model = YOLO("./runs/weld_train/yolov8_weld_defect/weights/best.pt")

# 1. 单张图片检测
# results = model("test_weld.jpg", save=True, conf=0.3)

# 2. 文件夹批量图片检测
# results = model(source="./test_images", save=True, conf=0.3)

# 3. 视频检测
# results = model("weld_video.mp4", save=True, conf=0.3)

# 4. 实时摄像头检测
results = model(source=0, save=True, conf=0.3)

print("推理完成，结果已保存到 runs/detect 目录")
```

---

## 十、完整使用流程
1. 整理6400张图片和对应标签，放入数据集对应文件夹；
2. 运行 `voc2yolo.py`（如果是VOC格式）生成YOLO标签；
3. 运行 `split_dataset.py` 完成数据集划分；
4. 核对 `weld_defect.yaml` 中的文件路径和类别；
5. 安装依赖包，运行 `train_weld_defect.py` 开始训练；
6. 训练完成后，用 `predict_weld.py` 测试检测效果。

---

## 十一、工业焊缝场景调优建议
1. **小缺陷漏检**：调高 `imgsz=800`，降低训练/推理 `conf=0.2~0.25`，增加 `patience=25`；
2. **背景杂物误检**：降低 `mosaic=0.6`，关闭 `mixup`，减少强数据增强对缺陷特征的破坏；
3. **显存不足**：减小 `batch`，使用 `yolov8n.pt` 轻量模型，关闭不必要的增强；
4. **暗光/反光焊缝效果差**：保留HSV色域增强，增加 `brightness` 相关增强，提升图像鲁棒性；
5. **类别不均衡**：如果某类缺陷样本少，在训练参数中添加 `cls` 权重，增加小样本类别的损失权重。
