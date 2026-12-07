# 使用深度学习框架目标检测算法YOLOv8模型训练汽车车身缺陷检测数据集 基于训练好的车身车漆破损缺陷检测数据集的权重 建立深度学习汽车车身缺陷检测系统，识别保险杠 车门 翼子板挡风玻璃缺陷检测

以下文字及代码仅供参考学习。
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9348bbdc952f4c8db7bd7d39b1c1c63b.png)

汽车车身缺陷检测数据集
### 🚗 汽车车身缺陷检测数据集统计表
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/82b7f5a8ee7f4ff7ad8ff744e9ac3430.png)

#### 数据集总体分布

| 集合       | 图片数量 |
|------------|----------|
| 训练集（Train） | 5,478 张 |
| 验证集（Val）   | 782 张   |
| 测试集（Test）  | 1,565 张 |
| **总计**        | **7,825 张** |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a3aced3b6f8547899d110c99a74244ed.png)

#### 缺陷类别列表及描述

| 序号 | 中文名称                 | 英文类别名                  | 描述说明                   |
|------|--------------------------|-----------------------------|----------------------------|
| 1    | 损坏的后窗               | damaged-rear-window         | 后窗玻璃破损或损坏         |
| 2    | 损坏的后保险杠           | damaged-rear-bumper         | 车辆后部保险杠受损         |
| 3    | 损坏的车门               | damaged-door                | 车门凹陷、破裂或结构损坏   |
| 4    | 后翼子板凹陷             | quaterpanel-dent            | 车身后侧翼子板凹陷         |
| 5    | 损坏的挡泥板             | damaged-fender              | 挡泥板变形或破损           |
| 6    | 损坏的前保险杠           | damaged-front-bumper        | 车辆前部保险杠受损         |
| 7    | 损坏的前挡风玻璃         | damage-front-windscreen     | 前挡风玻璃裂纹或破碎       |
| 8    | 损坏的引擎盖             | damaged-hood                | 引擎盖凹陷、划痕或破损     |
| 9    | 损坏的大灯               | damaged-head-light          | 前大灯破损或不完整         |
| 10   | 损坏的尾灯               | damaged-tail-light          | 尾灯破损、碎裂或脱落       |
| 11   | 踏板损坏                 | Runningboard-Damage         | 车辆踏板部分损坏           |
| 12   | 损坏的车顶               | damaged-roof                | 车顶凹陷、破损或变形       |
| 13   | 损坏的侧窗               | damaged-side-window         | 侧面车窗玻璃损坏或破裂     |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7a6267eb55d144cfbe208ea16d87a87b.png)

#### 数据集划分比例说明

- **总图片数**：7,825 张
- **训练集**：5,478 张（占比约 70%）
- **验证集**：782 张（占比约 10%）
- **测试集**：1,565 张（占比约 20%）

---

使用YOLOv8进行汽车车身缺陷检测，集、划分数据集、创建配置文件、搭建环境、训练模型、进行推理与部署以及性能评估。以下是详细的指南和代码示例：仅供参考学习。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6080b8e588cd4f93a255ad5805220977.png)

### 1. 数据准备与预处理

假设同学你的数据集已经按照以下结构组织：

```
car_damage_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

确保所有图像和标签（YOLO格式）都已正确放置。

### 2. 创建数据集配置文件 (`data.yaml`)

创建一个名为 `data.yaml` 的文件，内容如下：

```yaml
train: ./car_damage_dataset/images/train  # 训练集路径
val: ./car_damage_dataset/images/val      # 验证集路径
test: ./car_damage_dataset/images/test    # 测试集路径（可选）

nc: 13  # 类别数量
names: ['damaged-rear-window', 'damaged-rear-bumper', 'damaged-door', 'quaterpanel-dent', 
        'damaged-fender', 'damaged-front-bumper', 'damage-front-windscreen', 'damaged-hood',
        'damaged-head-light', 'damaged-tail-light', 'Runningboard-Damage', 'damaged-roof', 
        'damaged-side-window']  # 类别名称
```

### 3. 环境搭建

安装必要的库：

```bash
pip install ultralytics opencv-python-headless matplotlib tqdm
```

### 4. 模型训练

使用YOLOv8进行训练：

```python
from ultralytics import YOLO

# 加载YOLOv8模型
model = YOLO('yolov8n.yaml')  # 或者从预训练模型开始：'yolov8n.pt'

# 开始训练
results = model.train(
    data='path/to/data.yaml',  # 数据集配置文件路径
    imgsz=640,                 # 输入图像尺寸
    epochs=100,                # 训练轮数
    batch=16,                  # 批次大小
    name='car_damage_detection',  # 实验名称
    device='0' if torch.cuda.is_available() else 'cpu',  # 使用GPU或CPU
    project='runs/detect'     # 日志保存路径
)
```

### 5. 推理与检测

进行单张图像的推理：

```python
import cv2

# 加载训练好的模型
model = YOLO('runs/detect/car_damage_detection/weights/best.pt')

# 进行检测
results = model('path/to/test_image.jpg')

# 显示结果
for r in results:
    im_array = r.plot()
    cv2.imshow("Detection Result", im_array)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

对于视频流的实时检测：

```python
def detect_video(source=0):  # source可以是摄像头索引或视频路径
    cap = cv2.VideoCapture(source)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model(frame)
        annotated_frame = results[0].plot()
        
        cv2.imshow("Live Detection", annotated_frame)
        if cv2.waitKey(1) == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# 使用摄像头进行实时检测
detect_video()
```

### 6. 性能评估

在验证集上评估模型性能：

```bash
# 在验证集上评估模型性能
metrics = model.val(data='path/to/data.yaml')
print(f"mAP@0.5: {metrics.box.map50}")
print(f"mAP@0.5:0.95: {metrics.box.map}")
```

### 7. 模型导出

将模型导出为适合部署的格式：

```bash
# 导出为ONNX格式
yolo export model=best.pt format=onnx

# 导出为TensorRT（NVIDIA GPU）
yolo export model=best.pt format=engine device=0

# 导出为OpenVINO（Intel设备）
yolo export model=best.pt format=openvino
```

### 8. 完整代码示例

#### 训练脚本：

```python
from ultralytics import YOLO

def main():
    model = YOLO('yolov8n.pt')  # 使用预训练模型
    results = model.train(
        data='path/to/data.yaml',
        imgsz=640,
        epochs=100,
        batch=16,
        name='car_damage_detection',
        device='0' if torch.cuda.is_available() else 'cpu',
        project='runs/detect'
    )

if __name__ == '__main__':
    main()
```

#### 推理脚本：

```python
import cv2
from ultralytics import YOLO

def main():
    model = YOLO('runs/detect/car_damage_detection/weights/best.pt')
    results = model('path/to/test_image.jpg')
    for r in results:
        im_array = r.plot()
        cv2.imshow("Detection Result", im_array)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
```

通过上述步骤，你可以构建一个基于YOLOv8的汽车车身缺陷检测系统，并完成从数据准备到模型训练、推理、性能评估及模型导出的全过程。根据实际需求，可能需要对代码进行适当调整。

以上文字及代码仅供参考学习。
