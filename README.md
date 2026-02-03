# Python Android Demo

在 Android 上使用 python 运行原生 UI + ONNX 推理

## 下载

📦 [APK 下载](https://github.com/HG-ha/ICP-for-Android/releases/latest)

## 项目目的

验证以下技术方案在 Android 平台的可行性：

| 技术点 | 方案 | 状态 |
|--------|------|------|
| Python 运行时 | Chaquopy | ✅ |
| 原生 UI | Toga (BeeWare) | ✅ |
| APK 打包 | Briefcase | ✅ |
| ONNX 推理 | onnxruntime-android (Java API) | ✅ |
| 图像处理 | NumPy (替代 OpenCV) | ✅ |
| 网络请求 | httpx (异步) | ✅ |
| 加密 | PyCryptodome (AES) | ✅ |

## 演示功能

以 **ICP 备案查询** 作为演示用例：
- AI 自动识别验证码（YOLO 检测 + Siamese 匹配）
- 支持网站、APP、小程序、快应用查询

## 项目结构

```
src/app/
├── app.py              # Toga UI 应用
├── icp_service.py      # 业务逻辑
├── onnx_inference.py   # ONNX 推理封装 (Android Java 桥接)
├── image_utils.py      # 纯 NumPy 图像处理
└── resources/models/   # 内置 ONNX 模型
```

## 关键实现

### 1. Android 上调用 ONNX Runtime

```python
# onnx_inference.py
from java import jclass

OrtEnvironment = jclass('ai.onnxruntime.OrtEnvironment')
env = OrtEnvironment.getEnvironment()
session = env.createSession(model_path)
```

### 2. 纯 NumPy 替代 OpenCV

```python
# image_utils.py - 手写实现
def resize_image(img, size):          # cv2.resize
def median_blur(img, ksize):          # cv2.medianBlur  
def connected_components(binary):     # cv2.connectedComponents
def kmeans(data, k):                  # cv2.kmeans
```

### 3. Toga 原生 UI

```python
# app.py
import toga
from toga.style import Pack

class MyApp(toga.App):
    def startup(self):
        self.main_window = toga.MainWindow()
        # Toga 会自动使用 Android 原生控件
```

## 构建

```bash
# 安装 Briefcase
pip install briefcase

# 创建 Android 项目
briefcase create android

# 构建 APK
briefcase build android
```

## 技术栈

- [BeeWare](https://beeware.org/) - Python 原生应用框架
- [Chaquopy](https://chaquo.com/chaquopy/) - Android Python SDK
- [ONNX Runtime](https://onnxruntime.ai/) - 跨平台 AI 推理引擎

## License

MIT
