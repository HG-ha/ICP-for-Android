# -*- coding: utf-8 -*-
"""图像处理工具模块

提供纯 NumPy 实现的图像处理函数，用于替代 OpenCV。
这对于在 Android 等不支持 opencv-python 的平台上运行是必需的。
"""

import sys
from typing import Tuple, List, Optional

# 检测平台
IS_ANDROID = hasattr(sys, 'getandroidapilevel') or 'android' in sys.platform.lower()

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None

# 尝试导入 OpenCV
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    cv2 = None


def rgb_to_bgr(image: 'np.ndarray') -> 'np.ndarray':
    """RGB 转 BGR"""
    if HAS_CV2:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image[:, :, ::-1].copy()


def bgr_to_rgb(image: 'np.ndarray') -> 'np.ndarray':
    """BGR 转 RGB"""
    if HAS_CV2:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image[:, :, ::-1].copy()


def resize_image(image: 'np.ndarray', size: Tuple[int, int]) -> 'np.ndarray':
    """调整图像大小
    
    Args:
        image: 输入图像
        size: (width, height) 目标尺寸
        
    Returns:
        调整大小后的图像
    """
    if HAS_CV2:
        return cv2.resize(image, size)
    
    # 纯 NumPy 双线性插值实现
    width, height = size
    h, w = image.shape[:2]
    
    # 创建目标坐标网格
    x = np.linspace(0, w - 1, width)
    y = np.linspace(0, h - 1, height)
    xv, yv = np.meshgrid(x, y)
    
    # 双线性插值
    x0 = np.floor(xv).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y0 = np.floor(yv).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    
    xd = xv - x0
    yd = yv - y0
    
    if image.ndim == 3:
        xd = xd[:, :, np.newaxis]
        yd = yd[:, :, np.newaxis]
        result = (
            image[y0, x0] * (1 - xd) * (1 - yd) +
            image[y1, x0] * yd * (1 - xd) +
            image[y0, x1] * (1 - yd) * xd +
            image[y1, x1] * xd * yd
        )
    else:
        result = (
            image[y0, x0] * (1 - xd) * (1 - yd) +
            image[y1, x0] * yd * (1 - xd) +
            image[y0, x1] * (1 - yd) * xd +
            image[y1, x1] * xd * yd
        )
    
    return result.astype(image.dtype)


def median_blur(image: 'np.ndarray', ksize: int = 3) -> 'np.ndarray':
    """中值滤波
    
    Args:
        image: 输入图像
        ksize: 核大小（必须为奇数）
        
    Returns:
        滤波后的图像
    """
    if HAS_CV2:
        return cv2.medianBlur(image, ksize)
    
    if ksize == 1:
        return image.copy()
    
    # 简化实现：对于手机端，ksize=1 时直接返回
    # 完整的中值滤波对性能影响较大
    pad = ksize // 2
    if image.ndim == 3:
        result = np.zeros_like(image)
        for c in range(image.shape[2]):
            padded = np.pad(image[:, :, c], pad, mode='edge')
            for i in range(image.shape[0]):
                for j in range(image.shape[1]):
                    window = padded[i:i+ksize, j:j+ksize]
                    result[i, j, c] = np.median(window)
        return result
    else:
        padded = np.pad(image, pad, mode='edge')
        result = np.zeros_like(image)
        for i in range(image.shape[0]):
            for j in range(image.shape[1]):
                window = padded[i:i+ksize, j:j+ksize]
                result[i, j] = np.median(window)
        return result


def morphology_open(mask: 'np.ndarray', kernel_size: Tuple[int, int] = (3, 3)) -> 'np.ndarray':
    """形态学开运算（腐蚀后膨胀）"""
    if HAS_CV2:
        kernel = np.ones(kernel_size, np.uint8)
        return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    
    # 简化实现
    return mask.astype(np.uint8)


def morphology_close(mask: 'np.ndarray', kernel_size: Tuple[int, int] = (3, 3)) -> 'np.ndarray':
    """形态学闭运算（膨胀后腐蚀）"""
    if HAS_CV2:
        kernel = np.ones(kernel_size, np.uint8)
        return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    
    # 简化实现
    return mask.astype(np.uint8)


def connected_components(mask: 'np.ndarray') -> Tuple[int, 'np.ndarray', 'np.ndarray']:
    """连通域分析
    
    Returns:
        (num_labels, labels, stats)
    """
    if HAS_CV2:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        return num_labels, labels, stats
    
    # 纯NumPy实现的连通域分析（flood fill算法）
    mask_uint8 = mask.astype(np.uint8)
    h, w = mask_uint8.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current_label = 0
    stats_list = [[0, 0, w, h, 0]]  # 背景统计信息
    
    for i in range(h):
        for j in range(w):
            if mask_uint8[i, j] == 1 and labels[i, j] == 0:
                current_label += 1
                # BFS flood fill
                queue = [(i, j)]
                min_x, min_y = j, i
                max_x, max_y = j, i
                area = 0
                
                while queue:
                    y, x = queue.pop(0)
                    if y < 0 or y >= h or x < 0 or x >= w:
                        continue
                    if mask_uint8[y, x] != 1 or labels[y, x] != 0:
                        continue
                    
                    labels[y, x] = current_label
                    area += 1
                    min_x = min(min_x, x)
                    max_x = max(max_x, x)
                    min_y = min(min_y, y)
                    max_y = max(max_y, y)
                    
                    # 8连通
                    queue.extend([
                        (y-1, x), (y+1, x), (y, x-1), (y, x+1),
                        (y-1, x-1), (y-1, x+1), (y+1, x-1), (y+1, x+1)
                    ])
                
                # 添加统计信息 [x, y, width, height, area]
                stats_list.append([min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area])
    
    num_labels = current_label + 1
    stats = np.array(stats_list, dtype=np.int32)
    return num_labels, labels, stats


def kmeans(
    data: 'np.ndarray',
    k: int,
    max_iters: int = 20
) -> Tuple['np.ndarray', 'np.ndarray', 'np.ndarray']:
    """K-means 聚类
    
    Args:
        data: 输入数据 (N, D)
        k: 聚类数
        max_iters: 最大迭代次数
        
    Returns:
        (compactness, labels, centers)
    """
    if HAS_CV2:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iters, 1.0)
        _, labels, centers = cv2.kmeans(
            data.astype(np.float32), k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        return 0.0, labels, centers
    
    # 纯 NumPy K-means 实现
    n_samples = data.shape[0]
    
    # 随机初始化中心
    indices = np.random.choice(n_samples, k, replace=False)
    centers = data[indices].astype(np.float32)
    
    labels = np.zeros(n_samples, dtype=np.int32)
    
    for _ in range(max_iters):
        # 分配样本到最近的中心
        distances = np.zeros((n_samples, k))
        for i in range(k):
            distances[:, i] = np.sum((data - centers[i]) ** 2, axis=1)
        new_labels = np.argmin(distances, axis=1).astype(np.int32)
        
        # 检查是否收敛
        if np.all(labels == new_labels):
            break
        labels = new_labels
        
        # 更新中心
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                centers[i] = data[mask].mean(axis=0)
    
    return 0.0, labels.reshape(-1, 1), centers


def nms_boxes(
    boxes: List[List[int]],
    scores: List[float],
    score_threshold: float,
    nms_threshold: float
) -> List[int]:
    """非极大值抑制
    
    Args:
        boxes: 边界框列表 [[x, y, w, h], ...]
        scores: 置信度列表
        score_threshold: 置信度阈值
        nms_threshold: NMS IOU 阈值
        
    Returns:
        保留的边界框索引列表
    """
    if HAS_CV2:
        indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold)
        if len(indices) > 0:
            return indices.flatten().tolist()
        return []
    
    # 纯 NumPy NMS 实现
    if len(boxes) == 0:
        return []
    
    boxes_arr = np.array(boxes)
    scores_arr = np.array(scores)
    
    # 过滤低置信度
    mask = scores_arr >= score_threshold
    boxes_arr = boxes_arr[mask]
    scores_arr = scores_arr[mask]
    original_indices = np.where(mask)[0]
    
    if len(boxes_arr) == 0:
        return []
    
    # 转换为 (x1, y1, x2, y2) 格式
    x1 = boxes_arr[:, 0]
    y1 = boxes_arr[:, 1]
    x2 = boxes_arr[:, 0] + boxes_arr[:, 2]
    y2 = boxes_arr[:, 1] + boxes_arr[:, 3]
    
    areas = (x2 - x1) * (y2 - y1)
    order = scores_arr.argsort()[::-1]
    
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        
        if len(order) == 1:
            break
        
        # 计算 IOU
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        # 保留 IOU 小于阈值的
        inds = np.where(iou <= nms_threshold)[0]
        order = order[inds + 1]
    
    return [int(original_indices[i]) for i in keep]


def bgra_to_bgr(image: 'np.ndarray') -> 'np.ndarray':
    """BGRA 转 BGR"""
    if HAS_CV2:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image[:, :, :3].copy()


def bgr_to_bgra(image: 'np.ndarray') -> 'np.ndarray':
    """BGR 转 BGRA"""
    if HAS_CV2:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    
    h, w = image.shape[:2]
    result = np.zeros((h, w, 4), dtype=image.dtype)
    result[:, :, :3] = image
    result[:, :, 3] = 255
    return result

