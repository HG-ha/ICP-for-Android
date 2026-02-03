# -*- coding: utf-8 -*-
"""ICP备案查询服务模块（手机端适配版）。

提供ICP备案查询、验证码识别等功能。
基于 ibig(检测模型) + isma(相似度模型) 实现验证码识别。

适配 Android/iOS 移动端，使用简化的推理流程。
"""

import asyncio
import io
import base64
import time
import numbers
import hashlib
import random
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

# 检测平台
IS_ANDROID = hasattr(sys, 'getandroidapilevel') or 'android' in sys.platform.lower()

# 尝试导入依赖
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    Image = None

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    cv2 = None

# 导入图像处理工具（纯 numpy 实现的 OpenCV 替代）
try:
    from app import image_utils
    HAS_IMAGE_UTILS = True
except ImportError:
    HAS_IMAGE_UTILS = False
    image_utils = None

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False
    httpx = None

# AES 加密支持
try:
    from Crypto.Cipher import AES
    from Crypto.Util.Padding import pad
    HAS_CRYPTO = True
except ImportError:
    try:
        from Cryptodome.Cipher import AES
        from Cryptodome.Util.Padding import pad
        HAS_CRYPTO = True
    except ImportError:
        HAS_CRYPTO = False
        AES = None
        pad = None


def check_dependencies() -> Dict[str, bool]:
    """检查所有依赖是否可用"""
    # cv2 或 image_utils 任一可用即可
    has_image_processing = HAS_CV2 or HAS_IMAGE_UTILS
    return {
        "PIL": HAS_PIL,
        "numpy": HAS_NUMPY,
        "cv2": HAS_CV2,
        "image_utils": HAS_IMAGE_UTILS,
        "image_processing": has_image_processing,
        "httpx": HAS_HTTPX,
        "crypto": HAS_CRYPTO,
        "platform": "Android" if IS_ANDROID else sys.platform,
    }


class SimpleLogger:
    """简单的日志类"""
    
    def __init__(self, name: str = "ICP"):
        self.name = name
        self.logs: List[str] = []
    
    def _log(self, level: str, msg: str):
        log_entry = f"[{level}] {msg}"
        self.logs.append(log_entry)
        print(f"[{self.name}] {log_entry}")
        # 保留最近100条日志
        if len(self.logs) > 100:
            self.logs = self.logs[-100:]
    
    def info(self, msg: str):
        self._log("INFO", msg)
    
    def error(self, msg: str):
        self._log("ERROR", msg)
    
    def debug(self, msg: str):
        self._log("DEBUG", msg)
    
    def warning(self, msg: str):
        self._log("WARN", msg)
    
    def get_logs(self) -> List[str]:
        return self.logs.copy()


logger = SimpleLogger()


def create_onnx_session(model_path: Path):
    """创建 ONNX 推理会话"""
    if IS_ANDROID:
        # Android 使用 Java ONNX Runtime
        try:
            from java import jclass
            OrtEnvironment = jclass('ai.onnxruntime.OrtEnvironment')
            env = OrtEnvironment.getEnvironment()
            session = env.createSession(str(model_path))
            return AndroidOnnxSession(session, env)
        except Exception as e:
            logger.error(f"Android ONNX 初始化失败: {e}")
            raise
    else:
        # 桌面平台使用 onnxruntime
        try:
            import onnxruntime as ort
            return ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        except Exception as e:
            logger.error(f"ONNX Runtime 初始化失败: {e}")
            raise


class AndroidOnnxSession:
    """Android ONNX 会话封装"""
    
    def __init__(self, session, env):
        self.session = session
        self.env = env
        self._input_names = None
        self._output_names = None
    
    def get_inputs(self):
        """获取输入信息（保持模型定义的顺序）"""
        if self._input_names is None:
            self._input_names = []
            # 使用 getInputNames() 获取有序的输入名称
            try:
                input_names = self.session.getInputNames()
                input_info = self.session.getInputInfo()
                for i in range(input_names.size()):
                    name = str(input_names.get(i))
                    info = input_info.get(name) if input_info else None
                    self._input_names.append(InputInfo(name, info))
            except Exception as e:
                # 回退到旧方法
                logger.debug(f"getInputNames失败，回退: {e}")
                input_info = self.session.getInputInfo()
                keys = input_info.keySet().iterator()
                while keys.hasNext():
                    name = keys.next()
                    info = input_info.get(name)
                    self._input_names.append(InputInfo(str(name), info))
        return self._input_names
    
    def get_outputs(self):
        """获取输出信息（保持模型定义的顺序）"""
        if self._output_names is None:
            self._output_names = []
            try:
                output_names = self.session.getOutputNames()
                for i in range(output_names.size()):
                    name = str(output_names.get(i))
                    self._output_names.append(OutputInfo(name))
            except Exception as e:
                # 回退到旧方法
                logger.debug(f"getOutputNames失败，回退: {e}")
                output_info = self.session.getOutputInfo()
                keys = output_info.keySet().iterator()
                while keys.hasNext():
                    name = keys.next()
                    self._output_names.append(OutputInfo(str(name)))
        return self._output_names
    
    def get_providers(self):
        return ['AndroidExecutionProvider']
    
    def run(self, output_names, inputs):
        """运行推理"""
        from java import jclass, jarray, jfloat, jlong
        
        OnnxTensor = jclass('ai.onnxruntime.OnnxTensor')
        HashMap = jclass('java.util.HashMap')
        FloatBuffer = jclass('java.nio.FloatBuffer')
        
        ort_inputs = HashMap()
        
        for name, data in inputs.items():
            # 转换 numpy 数组为 Java 数组
            if HAS_NUMPY and isinstance(data, np.ndarray):
                shape = list(data.shape)
                flat_data = data.flatten().astype(np.float32).tolist()
            else:
                flat_data = list(data.flatten()) if hasattr(data, 'flatten') else list(data)
                shape = [len(flat_data)]
            
            # 使用 jlong 创建原始 long[] 数组
            long_shape = jarray(jlong)(shape)
            
            # 创建 FloatBuffer
            java_floats = jarray(jfloat)(flat_data)
            float_buffer = FloatBuffer.wrap(java_floats)
            
            # 使用 FloatBuffer 版本的 createTensor
            tensor = OnnxTensor.createTensor(self.env, float_buffer, long_shape)
            ort_inputs.put(name, tensor)
        
        # 运行推理
        results = self.session.run(ort_inputs)
        
        # 转换输出 - results 是 OrtSession.Result
        outputs = []
        try:
            num_outputs = results.size()
            
            for i in range(num_outputs):
                tensor = results.get(i)
                # 获取形状信息 - 确保转换为 Python int
                info = tensor.getInfo()
                java_shape = info.getShape()
                shape = [int(s) for s in java_shape]  # 确保是 Python int
                
                # 获取值 - Java 多维数组
                value = tensor.getValue()
                
                if HAS_NUMPY:
                    try:
                        # 直接将 Java 数组转换为 numpy 数组
                        arr = self._java_array_to_numpy(value, shape)
                        outputs.append(arr)
                    except Exception as e:
                        logger.error(f"转换输出 {i} 失败: {e}, shape={shape}")
                        import traceback
                        logger.error(traceback.format_exc())
                        outputs.append(value)
                else:
                    outputs.append(self._java_array_flatten(value))
        except Exception as e:
            logger.error(f"处理结果失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        return outputs
    
    def _java_array_to_numpy(self, java_array, shape):
        """将 Java 多维数组转换为 numpy 数组，保持正确形状"""
        # 递归展平
        flat = self._java_array_flatten(java_array)
        # 创建 numpy 数组并 reshape
        arr = np.array(flat, dtype=np.float32)
        if len(shape) > 1:
            arr = arr.reshape(shape)
        return arr
    
    def _java_array_flatten(self, java_array):
        """递归展平 Java 多维数组"""
        result = []
        try:
            for item in java_array:
                # 检查是否是嵌套数组
                try:
                    iter(item)
                    if not isinstance(item, (str, bytes)):
                        result.extend(self._java_array_flatten(item))
                    else:
                        result.append(float(item))
                except TypeError:
                    result.append(float(item))
        except TypeError:
            result.append(float(java_array))
        return result


class InputInfo:
    """输入信息封装"""
    def __init__(self, name: str, info=None):
        self.name = name
        self._info = info
    
    @property
    def shape(self):
        if self._info:
            try:
                tensor_info = self._info.getInfo()
                return list(tensor_info.getShape())
            except:
                pass
        return [1, 3, 192, 512]  # 默认形状


class OutputInfo:
    """输出信息封装"""
    def __init__(self, name: str):
        self.name = name


class Siamese:
    """相似度对比模型类（isma模型）。"""

    def __init__(self, model_path: Path):
        """初始化相似度模型"""
        self.model_path = model_path
        self.input_shape = [32, 32]
        self.session = create_onnx_session(model_path)
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    @staticmethod
    def _crop(img: 'Image.Image', i: int, j: int, h: int, w: int) -> 'Image.Image':
        return img.crop((j, i, j + w, i + h))

    @staticmethod
    def _preprocess_input(x: 'np.ndarray') -> 'np.ndarray':
        return x / 255.0

    @staticmethod
    def _cvt_color(image: 'Image.Image') -> 'Image.Image':
        if len(np.shape(image)) == 3 and np.shape(image)[2] == 3:
            return image
        return image.convert('RGB')

    @staticmethod
    def _resize(img: 'Image.Image', size, interpolation=None) -> 'Image.Image':
        if interpolation is None:
            interpolation = Image.BILINEAR
        if isinstance(size, int):
            w, h = img.size
            if (w <= h and w == size) or (h <= w and h == size):
                return img
            if w < h:
                ow = size
                oh = int(size * h / w)
                return img.resize((ow, oh), interpolation)
            oh = size
            ow = int(size * w / h)
            return img.resize((ow, oh), interpolation)
        return img.resize(size[::-1], interpolation)

    @classmethod
    def _center_crop(cls, img: 'Image.Image', output_size) -> 'Image.Image':
        if isinstance(output_size, numbers.Number):
            output_size = (int(output_size), int(output_size))
        w, h = img.size
        th, tw = output_size
        i = int(round((h - th) / 2.0))
        j = int(round((w - tw) / 2.0))
        return cls._crop(img, i, j, th, tw)

    @classmethod
    def _letterbox_image(cls, image: 'Image.Image', size) -> 'Image.Image':
        w, h = size
        iw, ih = image.size
        scale = min(w/iw, h/ih)
        nw = int(iw*scale)
        nh = int(ih*scale)

        image = image.resize((nw,nh), Image.BICUBIC)
        new_image = Image.new('RGB', size, (128,128,128))
        new_image.paste(image, ((w-nw)//2, (h-nh)//2))
        return new_image

    def detect_image(self, image_1: 'Image.Image', image_2: 'Image.Image') -> float:
        """检测两张图片的相似度"""
        image_1 = self._cvt_color(image_1)
        image_2 = self._cvt_color(image_2)

        target_size = (self.input_shape[1], self.input_shape[0])
        image_1 = self._letterbox_image(image_1, target_size)
        image_2 = self._letterbox_image(image_2, target_size)

        photo_1 = self._preprocess_input(np.array(image_1, np.float32))
        photo_2 = self._preprocess_input(np.array(image_2, np.float32))

        photo_1 = np.expand_dims(np.transpose(photo_1, (2, 0, 1)), axis=0).astype(np.float32)
        photo_2 = np.expand_dims(np.transpose(photo_2, (2, 0, 1)), axis=0).astype(np.float32)

        # 调试：打印输入名称
        if not hasattr(self, '_logged_inputs'):
            logger.debug(f"Siamese输入名称: {self.input_names}")
            self._logged_inputs = True
        
        # 按名称匹配输入（避免顺序问题）
        inputs = {}
        for i, name in enumerate(self.input_names):
            if i == 0:
                inputs[name] = photo_1
            else:
                inputs[name] = photo_2
        
        outputs = self.session.run(self.output_names, inputs)
        
        # 提取相似度值
        out = outputs[0]
        if hasattr(out, 'flatten'):
            similarity = out.flatten()[0]
        else:
            similarity = float(out)
        
        return float(similarity)


class YOLODetector:
    """YOLO检测模型类（ibig模型）"""

    def __init__(self, model_path: Path):
        self.session = create_onnx_session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_height = input_shape[2] if len(input_shape) > 2 else 192
        self.input_width = input_shape[3] if len(input_shape) > 3 else 512

    def extract_center_dominant_color_kmeans(
        self,
        image_input,
        output_path: Optional[str] = None,
        k: int = 2,
        color_tolerance: int = 30
    ) -> Tuple['np.ndarray', 'np.ndarray', 'np.ndarray']:
        """对候选区域执行K-means颜色提取"""
        if isinstance(image_input, str):
            if HAS_CV2:
                img = cv2.imread(image_input)
            elif HAS_PIL:
                pil_img = Image.open(image_input)
                img = np.array(pil_img.convert("RGB"))[:, :, ::-1].copy()  # RGB to BGR
            else:
                raise ValueError("无法读取图像：需要 cv2 或 PIL")
            if img is None:
                raise ValueError(f"无法读取图像: {image_input}")
        elif isinstance(image_input, np.ndarray):
            img = image_input.copy()
            if img.ndim == 3 and img.shape[-1] == 4:
                img = img[..., :3]
        else:
            raise ValueError("image_input 必须是图片路径(str)或cv2图像数组(numpy.ndarray)")

        height, width = img.shape[:2]

        # 提取中心1/3区域
        center_x, center_y = width // 2, height // 2
        region_width, region_height = width // 3, height // 3

        x1 = center_x - region_width // 2
        y1 = center_y - region_height // 2
        x2 = center_x + region_width // 2
        y2 = center_y + region_height // 2

        center_region = img[y1:y2, x1:x2]
        if center_region.size == 0:
            raise ValueError("中心区域为空")

        center_pixels = center_region.reshape(-1, 3).astype(np.float32)

        if center_pixels.shape[0] < k:
            k = max(1, center_pixels.shape[0])

        # K-means 聚类
        if HAS_CV2:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            _, labels, centers = cv2.kmeans(center_pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        elif HAS_IMAGE_UTILS:
            _, labels, centers = image_utils.kmeans(center_pixels, k, max_iters=20)
        else:
            # 简化实现：使用随机中心
            centers = center_pixels[np.random.choice(center_pixels.shape[0], k, replace=False)]
            labels = np.zeros((center_pixels.shape[0], 1), dtype=np.int32)

        unique_labels, counts = np.unique(labels, return_counts=True)
        dominant_cluster_idx = unique_labels[np.argmax(counts)]
        dominant_color = centers[dominant_cluster_idx].astype(int)
        
        img_float = img.astype(np.float32)
        color_diff = np.sqrt(np.sum((img_float - dominant_color) ** 2, axis=2))
        mask = color_diff <= color_tolerance

        # 形态学操作和连通域分析
        if HAS_CV2:
            kernel = np.ones((1, 1), np.uint8)
            mask_clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)
            mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel, iterations=1)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_clean, connectivity=8)
            min_area = 20
            final_mask = np.zeros_like(mask_clean)
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    final_mask[labels == i] = 1
            mask = final_mask.astype(bool)
        elif HAS_IMAGE_UTILS:
            mask_clean = image_utils.morphology_open(mask.astype(np.uint8), (1, 1))
            mask_clean = image_utils.morphology_close(mask_clean, (1, 1))
            num_labels, labels, stats = image_utils.connected_components(mask_clean)
            min_area = 20
            final_mask = np.zeros_like(mask_clean)
            for i in range(1, num_labels):
                if len(stats) > i and stats[i, -1] >= min_area:
                    final_mask[labels == i] = 1
            mask = final_mask.astype(bool)
        else:
            # 简化处理：直接使用原始 mask
            mask = mask.astype(bool)

        if img.shape[2] == 4:
            background_color = (255, 143, 0, 255)
            foreground_color = (255, 255, 255, 255)
        else:
            background_color = (255, 143, 0)
            foreground_color = (255, 255, 255)

        result = np.full_like(img, background_color)
        result[mask] = foreground_color

        unique_colors = np.unique(result.reshape(-1, result.shape[-1]), axis=0)
        non_background_colors = []
        for color in unique_colors:
            if not np.array_equal(color, np.array(background_color)):
                non_background_colors.append(color)

        if len(non_background_colors) >= 2:
            if img.shape[2] == 4:
                new_foreground_color = (255, 255, 255, 255)
                new_background_color = (255, 143, 0, 255)
            else:
                new_foreground_color = (255, 255, 255)
                new_background_color = (255, 143, 0)

            result = np.full_like(img, new_background_color)
            result[mask] = new_foreground_color

        # 中值滤波
        if HAS_CV2:
            result = cv2.medianBlur(result, 1)
        elif HAS_IMAGE_UTILS:
            result = image_utils.median_blur(result, 1)
        # 否则跳过滤波

        if output_path:
            if HAS_CV2:
                cv2.imwrite(output_path, result)
            elif HAS_PIL:
                # BGR to RGB 再保存
                pil_img = Image.fromarray(result[:, :, ::-1])
                pil_img.save(output_path)

        return result, dominant_color, mask

    def predict(self, source: 'np.ndarray', boxes_only: bool = False) -> Tuple[bool, Any]:
        """执行YOLO预测"""
        confidence_thres = 0.3  # 降低阈值以检测更多候选框
        iou_thres = 0.3

        img_height, img_width = source.shape[:2]

        # 使用 cv2 或 image_utils
        if HAS_CV2:
            input_image = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
            res_image = cv2.resize(input_image, (512, 192))
        elif HAS_IMAGE_UTILS:
            input_image = image_utils.bgr_to_rgb(source)
            res_image = image_utils.resize_image(input_image, (512, 192))
        else:
            # 简化处理：直接使用 numpy
            input_image = source[:, :, ::-1].copy()  # BGR to RGB
            res_image = input_image  # 跳过 resize，可能影响精度

        input_image = res_image.astype(np.float32) / 255.0
        input_image = np.transpose(input_image, (2, 0, 1))
        input_image = np.expand_dims(input_image, axis=0)

        outputs = self.session.run([self.output_name], {self.input_name: input_image})

        output = np.transpose(np.squeeze(outputs[0]))
        rows = output.shape[0]
        boxes: List[List[int]] = []
        scores: List[float] = []

        x_factor = img_width / 512
        y_factor = img_height / 192

        for i in range(rows):
            classes_scores = output[i][4:]
            max_score = np.amax(classes_scores)
            if (max_score >= confidence_thres) and (output[i][2] > 0) and (output[i][3] > 0):
                x, y, w, h = output[i][0], output[i][1], output[i][2], output[i][3]
                left = int((x - w / 2) * x_factor)
                top = int((y - h / 2) * y_factor)
                width = int(w * x_factor)
                height = int(h * y_factor)

                boxes.append([left, top, width, height])
                scores.append(max_score)

        if len(boxes) == 0:
            return (False, "未检测到目标")

        # NMS 处理
        if HAS_CV2:
            indices = cv2.dnn.NMSBoxes(boxes, scores, confidence_thres, iou_thres)
            if len(indices) == 0:
                return (False, "NMS后无有效检测结果")
            indices = indices.flatten().tolist()
        elif HAS_IMAGE_UTILS:
            indices = image_utils.nms_boxes(boxes, scores, confidence_thres, iou_thres)
            if len(indices) == 0:
                return (False, "NMS后无有效检测结果")
        else:
            # 无 NMS 支持，返回所有框
            indices = list(range(len(boxes)))

        new_boxes = [boxes[i] for i in indices]
        if len(new_boxes) < 4:
            logger.info(f"目标检测失败：检测到的框数量不足4个，实际数量为{len(new_boxes)}")
            return (False, "目标检测失败")

        if boxes_only:
            return True, new_boxes

        cls_xy: List[Dict[str, Any]] = []
        for box in new_boxes:
            left, top, width, height = box
            right = left + width
            bottom = top + height
            try:
                box_mid_xy = [(left + width / 2) + 2,(top + height / 2)]
            except:
                box_mid_xy = [left + width / 2,top + height / 2]
            img = source[top:bottom, left:right]
            
            try:
                # 使用去噪处理（与PC版本一致）- 这对相似度对比至关重要
                result, dominant_color, mask = self.extract_center_dominant_color_kmeans(
                    img,
                    k=8,
                    color_tolerance=40
                )

                # 确保result和source的通道数一致
                if result.shape[2] != source.shape[2]:
                    if result.shape[2] == 3 and source.shape[2] == 4:
                        if HAS_CV2:
                            result = cv2.cvtColor(result, cv2.COLOR_BGR2BGRA)
                        elif HAS_IMAGE_UTILS:
                            result = image_utils.bgr_to_bgra(result)
                        else:
                            h, w = result.shape[:2]
                            result_4ch = np.zeros((h, w, 4), dtype=result.dtype)
                            result_4ch[:, :, :3] = result
                            result_4ch[:, :, 3] = 255
                            result = result_4ch
                    elif result.shape[2] == 4 and source.shape[2] == 3:
                        if HAS_CV2:
                            result = cv2.cvtColor(result, cv2.COLOR_BGRA2BGR)
                        elif HAS_IMAGE_UTILS:
                            result = image_utils.bgra_to_bgr(result)
                        else:
                            result = result[:, :, :3].copy()

                # ★ 重要：与PC版保持一致，直接使用BGR格式传给PIL
                # PC版没有做BGR转RGB，模型可能是用BGR训练的
                data = {
                    "box_mid_xy": box_mid_xy,
                    "img": Image.fromarray(result)
                }
            except Exception as exc:
                logger.debug(f"候选区域去噪失败，使用原图: {exc}")
                # 回退到原图 - 同样保持BGR格式
                data = {
                    "box_mid_xy": box_mid_xy,
                    "img": Image.fromarray(img)
                }
            cls_xy.append(data)

        return True, cls_xy


class ICPService:
    """ICP备案查询服务类（手机端版本）"""
    
    # ICP查询API配置
    HOME = "https://beian.miit.gov.cn/"
    AUTH_URL = "https://hlwicpfwc.miit.gov.cn/icpproject_query/api/auth"
    GET_CAPTCHA = "https://hlwicpfwc.miit.gov.cn/icpproject_query/api/image/getCheckImagePoint"
    CHECK_CAPTCHA = "https://hlwicpfwc.miit.gov.cn/icpproject_query/api/image/checkImage"
    QUERY_URL = "https://hlwicpfwc.miit.gov.cn/icpproject_query/api/icpAbbreviateInfo/queryByCondition"
    
    # 模型下载地址
    MODEL_URLS = {
        "ibig": "https://github.com/HG-ha/ICP_Query/raw/main/model_data/ibig.onnx",
        "isma": "https://github.com/HG-ha/ICP_Query/raw/main/model_data/isma.onnx",
    }
    
    # 查询类型映射
    QUERY_TYPES = {
        "web": {"pageNum": "", "pageSize": "", "unitName": "", "serviceType": 1},
        "app": {"pageNum": "", "pageSize": "", "unitName": "", "serviceType": 6},
        "mapp": {"pageNum": "", "pageSize": "", "unitName": "", "serviceType": 7},
        "kapp": {"pageNum": "", "pageSize": "", "unitName": "", "serviceType": 8},
    }

    SMALL_SLICE_FOUR_INDEX = [
        [{'x': 163, 'y': 9}, {'x': 193, 'y': 41}],
        [{'x': 198, 'y': 9}, {'x': 225, 'y': 41}],
        [{'x': 230, 'y': 9}, {'x': 259, 'y': 41}],
        [{'x': 263, 'y': 9}, {'x': 294, 'y': 41}]
    ]
    
    def __init__(self, models_dir: Optional[Path] = None):
        """初始化ICP服务"""
        self.detector: Optional[YOLODetector] = None
        self.siamese: Optional[Siamese] = None
        self.token = ""
        self.token_expire = 0
        self.session = None
        
        if models_dir is not None:
            self.models_dir = models_dir
        else:
            # 优先使用内置资源目录
            self.models_dir = self._get_bundled_models_dir()
            if self.models_dir is None:
                # 回退到默认目录
                if IS_ANDROID:
                    # 使用简单的默认路径，避免访问 Java 类
                    self.models_dir = Path("/data/data/org.example.app/files/models/icp")
                else:
                    self.models_dir = Path.home() / ".icp_models"
        
        logger.info(f"ICP服务初始化，模型目录: {self.models_dir}")
    
    def _get_bundled_models_dir(self) -> Optional[Path]:
        """获取内置模型目录"""
        try:
            # 方法1: 相对于当前模块（适用于所有平台）
            try:
                current_file = Path(__file__).resolve()
                resources_dir = current_file.parent / "resources" / "models"
                logger.info(f"检查模块目录: {resources_dir}")
                if resources_dir.exists():
                    ibig = resources_dir / "ibig.onnx"
                    isma = resources_dir / "isma.onnx"
                    if ibig.exists() and isma.exists():
                        logger.info(f"找到内置模型: {resources_dir}")
                        return resources_dir
                    else:
                        logger.info(f"模块目录存在但模型不完整: ibig={ibig.exists()}, isma={isma.exists()}")
            except Exception as e:
                logger.debug(f"检查模块目录失败: {e}")
            
            # 方法2: Android 特定路径
            if IS_ANDROID:
                # 尝试多个可能的路径
                possible_base_paths = []
                
                # 尝试获取 files 目录
                try:
                    from java import jclass
                    app = jclass('org.beeware.android.MainActivity').singletonThis
                    files_dir = Path(str(app.getFilesDir().getAbsolutePath()))
                    possible_base_paths.append(files_dir)
                    possible_base_paths.append(files_dir.parent)
                except Exception as e:
                    logger.debug(f"获取Android files目录失败: {e}")
                
                # 添加常见的 Android 路径
                possible_base_paths.extend([
                    Path("/data/data/org.example.app/files"),
                    Path("/data/user/0/org.example.app/files"),
                ])
                
                # 检查所有可能的路径组合
                for base in possible_base_paths:
                    possible_subdirs = [
                        "chaquopy/AssetFinder/app/resources/models",
                        "app_chaquopy/AssetFinder/app/resources/models",
                        "app/resources/models",
                        "resources/models",
                    ]
                    for subdir in possible_subdirs:
                        p = base / subdir
                        if p.exists() and (p / "ibig.onnx").exists():
                            logger.info(f"找到Android模型: {p}")
                            return p
            
            logger.warning("未找到内置模型目录")
            return None
        except Exception as e:
            logger.error(f"查找内置模型目录失败: {e}")
            return None
    
    def get_model_paths(self) -> Tuple[Path, Path]:
        """获取模型文件路径"""
        return (
            self.models_dir / "ibig.onnx",
            self.models_dir / "isma.onnx"
        )
    
    def check_models_exist(self) -> Dict[str, bool]:
        """检查模型文件是否存在"""
        ibig_path, isma_path = self.get_model_paths()
        return {
            "ibig": ibig_path.exists(),
            "isma": isma_path.exists(),
            "all": ibig_path.exists() and isma_path.exists(),
            "ibig_path": str(ibig_path),
            "isma_path": str(isma_path),
        }
    
    async def download_models(
        self,
        progress_callback: Optional[callable] = None
    ) -> Tuple[bool, str]:
        """下载ICP验证码识别模型"""
        if not HAS_HTTPX:
            return False, "httpx 未安装"
        
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            
            ibig_path, isma_path = self.get_model_paths()
            
            files_to_download = []
            if not ibig_path.exists():
                files_to_download.append(('检测模型(ibig)', self.MODEL_URLS["ibig"], ibig_path))
            if not isma_path.exists():
                files_to_download.append(('相似度模型(isma)', self.MODEL_URLS["isma"], isma_path))
            
            if not files_to_download:
                return True, "模型已存在"
            
            total_files = len(files_to_download)
            
            async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
                for idx, (file_name, url, path) in enumerate(files_to_download, 1):
                    if progress_callback:
                        progress_callback(
                            (idx - 1) / total_files,
                            f"正在下载{file_name}... ({idx}/{total_files})"
                        )
                    
                    async with client.stream("GET", url) as response:
                        response.raise_for_status()
                        
                        total_size = int(response.headers.get("content-length", 0))
                        downloaded = 0
                        
                        with open(path, "wb") as f:
                            async for chunk in response.aiter_bytes(chunk_size=8192):
                                f.write(chunk)
                                downloaded += len(chunk)
                                
                                if total_size > 0 and progress_callback:
                                    file_progress = downloaded / total_size
                                    overall_progress = ((idx - 1) + file_progress) / total_files
                                    mb_downloaded = downloaded / 1024 / 1024
                                    mb_total = total_size / 1024 / 1024
                                    progress_callback(
                                        overall_progress,
                                        f"正在下载{file_name}... {mb_downloaded:.1f}MB / {mb_total:.1f}MB"
                                    )
            
            if progress_callback:
                progress_callback(1.0, "模型下载完成！")
            
            return True, "模型下载成功"
        
        except Exception as e:
            logger.error(f"下载ICP模型失败: {e}")
            return False, f"下载失败: {str(e)}"
    
    def download_models_sync(
        self,
        progress_callback: Optional[callable] = None
    ) -> Tuple[bool, str]:
        """同步下载模型（用于不支持异步的场景）"""
        if not HAS_HTTPX:
            return False, "httpx 未安装"
        
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            
            ibig_path, isma_path = self.get_model_paths()
            
            files_to_download = []
            if not ibig_path.exists():
                files_to_download.append(('检测模型(ibig)', self.MODEL_URLS["ibig"], ibig_path))
            if not isma_path.exists():
                files_to_download.append(('相似度模型(isma)', self.MODEL_URLS["isma"], isma_path))
            
            if not files_to_download:
                return True, "模型已存在"
            
            total_files = len(files_to_download)
            
            with httpx.Client(timeout=300.0, follow_redirects=True) as client:
                for idx, (file_name, url, path) in enumerate(files_to_download, 1):
                    if progress_callback:
                        progress_callback(
                            (idx - 1) / total_files,
                            f"正在下载{file_name}... ({idx}/{total_files})"
                        )
                    
                    with client.stream("GET", url) as response:
                        response.raise_for_status()
                        
                        total_size = int(response.headers.get("content-length", 0))
                        downloaded = 0
                        
                        with open(path, "wb") as f:
                            for chunk in response.iter_bytes(chunk_size=8192):
                                f.write(chunk)
                                downloaded += len(chunk)
                                
                                if total_size > 0 and progress_callback:
                                    file_progress = downloaded / total_size
                                    overall_progress = ((idx - 1) + file_progress) / total_files
                                    mb_downloaded = downloaded / 1024 / 1024
                                    mb_total = total_size / 1024 / 1024
                                    progress_callback(
                                        overall_progress,
                                        f"正在下载{file_name}... {mb_downloaded:.1f}MB / {mb_total:.1f}MB"
                                    )
            
            if progress_callback:
                progress_callback(1.0, "模型下载完成！")
            
            return True, "模型下载成功"
        
        except Exception as e:
            logger.error(f"下载ICP模型失败: {e}")
            return False, f"下载失败: {str(e)}"
    
    def load_models(self) -> Tuple[bool, str]:
        """加载ONNX模型"""
        try:
            ibig_path, isma_path = self.get_model_paths()
            
            if not ibig_path.exists():
                return False, f"检测模型不存在: {ibig_path}"
            if not isma_path.exists():
                return False, f"相似度模型不存在: {isma_path}"
            
            logger.info("正在加载检测模型...")
            self.detector = YOLODetector(ibig_path)
            
            logger.info("正在加载相似度模型...")
            self.siamese = Siamese(isma_path)
            
            logger.info("模型加载完成")
            return True, "模型加载成功"
            
        except Exception as e:
            logger.error(f"加载ICP模型失败: {e}")
            return False, f"加载失败: {str(e)}"
    
    def unload_models(self):
        """卸载模型"""
        import gc
        self.detector = None
        self.siamese = None
        gc.collect()
        logger.info("模型已卸载")
    
    def _get_client_uid(self) -> str:
        """生成客户端唯一标识"""
        import json
        characters = "0123456789abcdef"
        unique_id = ["0"] * 36

        for i in range(36):
            unique_id[i] = random.choice(characters)

        unique_id[14] = "4"
        unique_id[19] = characters[(3 & int(unique_id[19], 16)) | 8]
        unique_id[8] = unique_id[13] = unique_id[18] = unique_id[23] = "-"

        point_id = "point-" + "".join(unique_id)
        return json.dumps({"clientUid": point_id})
    
    @staticmethod
    def _extract_sign(params: Any) -> str:
        """从验证响应的params字段中提取sign"""
        if isinstance(params, dict):
            sign_value = params.get("sign", "")
            return sign_value if isinstance(sign_value, str) else ""
        if isinstance(params, str):
            return params
        return ""
    
    async def get_session(self) -> 'httpx.AsyncClient':
        """获取或创建HTTP会话"""
        if self.session is None or self.session.is_closed:
            timeout = httpx.Timeout(30.0)
            self.session = httpx.AsyncClient(timeout=timeout)
        return self.session
    
    async def close(self):
        """关闭HTTP会话"""
        if self.session and not self.session.is_closed:
            await self.session.aclose()
    
    async def get_auth_token(self) -> Optional[str]:
        """获取认证token"""
        try:
            if self.token and time.time() < self.token_expire:
                return self.token
            
            import uuid
            timeStamp = round(time.time() * 1000)
            authSecret = "testtest" + str(timeStamp)
            authKey = hashlib.md5(authSecret.encode(encoding="UTF-8")).hexdigest()
            auth_data = {"authKey": authKey, "timeStamp": timeStamp}
            
            session = await self.get_session()
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Origin": "https://beian.miit.gov.cn",
                "Referer": "https://beian.miit.gov.cn/",
                "Cookie": f"__jsluid_s={uuid.uuid4().hex}",
                "Accept": "application/json, text/plain, */*",
                "Content-Type": "application/x-www-form-urlencoded"
            }
            
            response = await session.post(self.AUTH_URL, headers=headers, data=auth_data)
            
            if response.status_code == 200:
                data = response.json()
                
                if not data.get("success", False):
                    logger.error(f"获取token失败: {data.get('msg', '未知错误')}")
                    return None
                
                params = data.get("params", {})
                self.token = params.get("bussiness", "")
                
                if not self.token:
                    logger.error("获取token失败 - bussiness为空")
                    return None
                
                expire_ms = params.get("expire", 600000)
                self.token_expire = time.time() + (expire_ms / 1000)
                
                logger.info(f"成功获取token（有效期: {expire_ms/1000}秒）")
                return self.token
            else:
                logger.error(f"获取token失败 - HTTP {response.status_code}")
                return None
                    
        except Exception as e:
            logger.error(f"获取token异常: {e}")
            return None
    
    async def get_captcha_images(self) -> Optional[Tuple['Image.Image', 'Image.Image', str, str, str]]:
        """获取验证码图片"""
        try:
            token = await self.get_auth_token()
            if not token:
                return None
            
            import json
            import uuid
            client_uid_data = self._get_client_uid()
            client_uid = json.loads(client_uid_data)["clientUid"]
            
            session = await self.get_session()
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Origin": "https://beian.miit.gov.cn",
                "Referer": "https://beian.miit.gov.cn/",
                "Cookie": f"__jsluid_s={uuid.uuid4().hex}",
                "Accept": "application/json, text/plain, */*",
                "Token": token,
                "Content-Type": "application/json",
            }
            
            response = await session.post(self.GET_CAPTCHA, headers=headers, data=client_uid_data)
            
            if response.status_code == 200:
                data = response.json()
                
                if not data.get("success", False):
                    logger.error(f"获取验证码失败: {data.get('msg', '未知错误')}")
                    return None
                
                params = data.get("params", {})
                
                big_image_b64 = params.get("bigImage", "")
                small_image_b64 = params.get("smallImage", "")
                captcha_uuid = params.get("uuid", "")
                secret_key = params.get("secretKey", "")
                
                if not all([big_image_b64, small_image_b64, captcha_uuid, secret_key]):
                    logger.error("获取验证码失败 - 数据不完整")
                    return None
                
                big_image_data = base64.b64decode(big_image_b64)
                small_image_data = base64.b64decode(small_image_b64)
                
                big_image = Image.open(io.BytesIO(big_image_data))
                small_image = Image.open(io.BytesIO(small_image_data))
                
                logger.info(f"获取验证码成功")
                return big_image, small_image, captcha_uuid, secret_key, client_uid
            else:
                logger.error(f"获取验证码失败 - HTTP {response.status_code}")
                return None
                    
        except Exception as e:
            logger.error(f"获取验证码异常: {e}")
            return None
    
    async def solve_captcha(self, big_image: 'Image.Image', small_image: 'Image.Image') -> Optional[List[Dict[str, int]]]:
        """识别滑块验证码"""
        try:
            if not self.detector or not self.siamese:
                logger.error("模型未加载")
                return None

            # 转换图像为 OpenCV 格式 (BGR)
            big_rgb = np.array(big_image.convert("RGB"))
            small_rgb = np.array(small_image.convert("RGB"))
            
            if HAS_CV2:
                big_cv = cv2.cvtColor(big_rgb, cv2.COLOR_RGB2BGR)
                small_cv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
            elif HAS_IMAGE_UTILS:
                big_cv = image_utils.rgb_to_bgr(big_rgb)
                small_cv = image_utils.rgb_to_bgr(small_rgb)
            else:
                # 简单的 RGB 到 BGR 转换
                big_cv = big_rgb[:, :, ::-1].copy()
                small_cv = small_rgb[:, :, ::-1].copy()

            success, det_results = self.detector.predict(big_cv)
            if not success:
                logger.info(f"目标检测失败：{det_results}")
                return None
            
            # 调试：输出检测到的框数量和坐标
            logger.debug(f"YOLO检测到 {len(det_results)} 个候选框")
            for idx, r in enumerate(det_results):
                logger.debug(f"  框{idx}: 中心={r['box_mid_xy']}")

            # 构建相似度矩阵：sim_matrix[i][j] = 小图区域i 与 大图候选框j 的相似度
            sim_matrix = []
            all_coords = [det['box_mid_xy'] for det in det_results]
            
            for slice_idx, i in enumerate(self.SMALL_SLICE_FOUR_INDEX):
                undet_sim = small_cv[i[0]['y']:i[1]['y'],i[0]['x']:i[1]['x']]
                # BGR 转 RGB
                if HAS_CV2:
                    undet_sim = cv2.cvtColor(undet_sim, cv2.COLOR_BGR2RGB)
                elif HAS_IMAGE_UTILS:
                    undet_sim = image_utils.bgr_to_rgb(undet_sim)
                else:
                    undet_sim = undet_sim[:, :, ::-1].copy()
                undet_sim = Image.fromarray(undet_sim)
                
                row = []
                for bigimg in det_results:
                    undet_big = bigimg['img']
                    det = self.siamese.detect_image(undet_sim, undet_big)
                    row.append(det)
                sim_matrix.append(row)
                
                # 调试：输出相似度分数
                sorted_indices = sorted(range(len(row)), key=lambda k: row[k], reverse=True)
                top3 = [(round(row[k], 3), all_coords[k]) for k in sorted_indices[:3]]
                logger.debug(f"小图区域{slice_idx} 相似度排名前3: {top3}")
            
            # 使用贪心算法进行全局最优匹配（简化版匈牙利算法）
            # 将所有 (相似度, 小图索引, 大图索引) 放入列表，按相似度排序
            all_matches = []
            for i in range(4):
                for j in range(len(det_results)):
                    all_matches.append((sim_matrix[i][j], i, j))
            all_matches.sort(reverse=True)  # 按相似度从高到低
            
            # 贪心选择：每个小图区域和大图候选框只能被使用一次
            used_small = set()
            used_big = set()
            det_comp_result = [None, None, None, None]
            
            for sim, small_idx, big_idx in all_matches:
                if small_idx not in used_small and big_idx not in used_big:
                    det_comp_result[small_idx] = all_coords[big_idx]
                    used_small.add(small_idx)
                    used_big.add(big_idx)
                    logger.debug(f"小图区域{small_idx} 匹配: {all_coords[big_idx]}, 相似度={round(sim, 3)}")
                    if len(used_small) == 4:
                        break
            
            # 如果有未匹配的（不应该发生），用剩余的填充
            for i in range(4):
                if det_comp_result[i] is None:
                    for j in range(len(det_results)):
                        if j not in used_big:
                            det_comp_result[i] = all_coords[j]
                            used_big.add(j)
                            logger.debug(f"小图区域{i} 备选填充: {all_coords[j]}")
                            break

            data = [{'x':int(i[0]),'y':int(i[1])} for i in det_comp_result]

            if len(data) != 4:
                logger.error(f"验证码识别失败：需要4个点，实际得到 {len(data)} 个")
                return None

            logger.info("验证码识别完成")
            
            # 保存调试信息供可视化使用
            self._last_det_results = det_results
            self._last_big_image = big_image
            self._last_small_image = small_image
            self._last_points = data
            
            return data

        except Exception as e:
            logger.error(f"识别验证码失败: {e}")
            return None
    
    async def verify_captcha(self, uuid: str, secret_key: str, client_uid: str, points: List[Dict[str, int]]) -> Tuple[bool, str]:
        """验证验证码"""
        if not HAS_CRYPTO:
            logger.error("加密库未安装")
            return False, ""
        
        try:
            token = await self.get_auth_token()
            if not token:
                return False, ""
            
            import json
            points_json = json.dumps(points, ensure_ascii=False, separators=(',', ':'))
            cipher = AES.new(secret_key.encode('utf-8'), AES.MODE_ECB)
            encrypted = cipher.encrypt(pad(points_json.encode('utf-8'), AES.block_size))
            encrypted_b64 = base64.b64encode(encrypted).decode('utf-8')
            
            session = await self.get_session()
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Origin": "https://beian.miit.gov.cn",
                "Referer": "https://beian.miit.gov.cn/",
                "Token": token,
                "Content-Type": "application/json"
            }
            
            payload = {
                "token": uuid,
                "secretKey": secret_key,
                "clientUid": client_uid,
                "pointJson": encrypted_b64
            }
            
            response = await session.post(self.CHECK_CAPTCHA, headers=headers, json=payload)
            
            if response.status_code == 200:
                data = response.json()
                logger.debug(f"验证响应: {data}")
                
                success = data.get("success", False)
                msg = data.get("msg", "")
                params = data.get("params", "")
                
                # 先检查success字段（最重要）
                if success:
                    new_sign = self._extract_sign(params)
                    logger.info(f"验证码验证成功, sign长度={len(new_sign) if new_sign else 0}")
                    return True, new_sign
                
                # 只有验证失败时才检查是否返回了新的验证码
                if isinstance(params, dict) and params.get("smallImage"):
                    logger.error(f"验证码验证失败（返回新验证码）: {msg}")
                    return False, ""
                else:
                    logger.error(f"验证码验证失败: {msg}")
                    return False, ""
            else:
                logger.error(f"验证码验证失败 - HTTP {response.status_code}")
                return False, ""
                    
        except Exception as e:
            logger.error(f"验证验证码失败: {e}")
            return False, ""
    
    async def query_icp(
        self,
        query_type: str,
        search: str,
        page_num: int = 1,
        page_size: int = 20,
        max_retries: int = 3
    ) -> Optional[Dict[str, Any]]:
        """查询ICP备案信息"""
        if not self.detector or not self.siamese:
            logger.error("模型未加载")
            return None
        
        for retry in range(max_retries):
            try:
                logger.info(f"开始查询 ({retry+1}/{max_retries}): {search}")
                
                # 1. 获取验证码
                captcha_data = await self.get_captcha_images()
                if not captcha_data:
                    await asyncio.sleep(1)
                    continue
                
                big_image, small_image, captcha_uuid, secret_key, client_uid = captcha_data
                
                # 2. 识别验证码
                points = await self.solve_captcha(big_image, small_image)
                if not points:
                    await asyncio.sleep(1)
                    continue
                
                # 3. 验证验证码
                verified, new_sign = await self.verify_captcha(captcha_uuid, secret_key, client_uid, points)
                if not verified:
                    await asyncio.sleep(1)
                    continue
                
                # 4. 查询ICP信息
                session = await self.get_session()
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Origin": "https://beian.miit.gov.cn",
                    "Referer": "https://beian.miit.gov.cn/",
                    "Token": self.token,
                    "Sign": new_sign,
                    "Uuid": captcha_uuid,
                    "Content-Type": "application/json"
                }
                
                query_params = self.QUERY_TYPES.get(query_type, self.QUERY_TYPES["web"]).copy()
                query_params["pageNum"] = str(page_num)
                query_params["pageSize"] = str(page_size)
                query_params["unitName"] = search
                
                response = await session.post(self.QUERY_URL, headers=headers, json=query_params)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    if data.get("success"):
                        logger.info(f"查询成功: {search}")
                        return data.get("params", {})
                    else:
                        msg = data.get("msg", "未知错误")
                        logger.error(f"查询失败: {msg}")
                        await asyncio.sleep(1)
                        continue
                else:
                    logger.error(f"HTTP错误 {response.status_code}")
                    await asyncio.sleep(1)
                    continue
                        
            except Exception as e:
                logger.error(f"查询异常 (重试 {retry+1}/{max_retries}): {e}")
                await asyncio.sleep(1)
                continue
        
        logger.error(f"查询失败，已达到最大重试次数: {search}")
        return None
    
    def get_debug_image(self) -> Optional['Image.Image']:
        """生成调试图片，显示检测框和选择顺序"""
        if not hasattr(self, '_last_big_image') or not self._last_big_image:
            return None
        
        try:
            from PIL import ImageDraw, ImageFont
            
            # 复制大图
            debug_img = self._last_big_image.copy().convert("RGB")
            draw = ImageDraw.Draw(debug_img)
            
            # 画所有检测框（绿色）
            if hasattr(self, '_last_det_results') and self._last_det_results:
                for idx, det in enumerate(self._last_det_results):
                    cx, cy = det['box_mid_xy']
                    # 画十字标记
                    draw.line([(cx-10, cy), (cx+10, cy)], fill=(0, 200, 0), width=2)
                    draw.line([(cx, cy-10), (cx, cy+10)], fill=(0, 200, 0), width=2)
                    # 画框序号
                    draw.text((cx+12, cy-8), f"D{idx}", fill=(0, 200, 0))
            
            # 画选择的点（红色，带数字顺序）
            if hasattr(self, '_last_points') and self._last_points:
                for idx, pt in enumerate(self._last_points):
                    x, y = pt['x'], pt['y']
                    # 画圆圈
                    r = 15
                    draw.ellipse([(x-r, y-r), (x+r, y+r)], outline=(255, 0, 0), width=3)
                    # 画数字（点击顺序）
                    draw.text((x-5, y-8), str(idx+1), fill=(255, 0, 0))
            
            return debug_img
            
        except Exception as e:
            logger.error(f"生成调试图片失败: {e}")
            return None
    
    def get_debug_small_image(self) -> Optional['Image.Image']:
        """生成小图调试图片，显示4个裁剪区域"""
        if not hasattr(self, '_last_small_image') or not self._last_small_image:
            return None
        
        try:
            from PIL import ImageDraw
            
            debug_img = self._last_small_image.copy().convert("RGB")
            draw = ImageDraw.Draw(debug_img)
            
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
            
            for idx, region in enumerate(self.SMALL_SLICE_FOUR_INDEX):
                x1, y1 = region[0]['x'], region[0]['y']
                x2, y2 = region[1]['x'], region[1]['y']
                draw.rectangle([(x1, y1), (x2, y2)], outline=colors[idx], width=2)
                draw.text((x1+2, y1+2), str(idx+1), fill=colors[idx])
            
            return debug_img
            
        except Exception as e:
            logger.error(f"生成小图调试图片失败: {e}")
            return None
    
    def format_icp_result(self, result: Dict[str, Any]) -> str:
        """格式化ICP查询结果"""
        if "params" in result and isinstance(result["params"], dict):
            data_list = result["params"].get("list", [])
            total = result["params"].get("total", 0)
        else:
            data_list = result.get("list", [])
            total = result.get("total", 0)
        
        if not data_list:
            return "未查询到相关备案信息"
        
        lines = [f"共查询到 {total} 条结果", "-" * 40]
        
        for idx, item in enumerate(data_list, 1):
            lines.append(f"\n【记录 {idx}】")
            lines.append(f"主办单位: {item.get('unitName', 'N/A')}")
            lines.append(f"单位性质: {item.get('natureName', 'N/A')}")
            
            if "domain" in item:
                lines.append(f"域名: {item.get('domain', 'N/A')}")
            if "serviceName" in item:
                lines.append(f"服务名称: {item.get('serviceName', 'N/A')}")
            
            main_licence = item.get('mainLicence', 'N/A')
            service_licence = item.get('serviceLicence', 'N/A')
            if main_licence != 'N/A':
                lines.append(f"主体备案号: {main_licence}")
            if service_licence != 'N/A':
                lines.append(f"服务备案号: {service_licence}")
            
            lines.append(f"审核日期: {item.get('updateRecordTime', 'N/A')}")
        
        return '\n'.join(lines)

