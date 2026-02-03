"""
ONNX Runtime 推理模块

在 Android 上使用 Chaquopy 内置 java 模块调用 ONNX Runtime Java API
在桌面端使用原生 onnxruntime Python 包
"""
import sys
import os
from typing import Dict, List, Any, Optional

# 检测平台
IS_ANDROID = hasattr(sys, 'getandroidapilevel') or 'android' in sys.platform.lower()

# 尝试导入 numpy
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None


class OnnxInference:
    """ONNX 模型推理封装类"""
    
    def __init__(self, model_path: str):
        """
        初始化 ONNX 推理引擎
        
        Args:
            model_path: ONNX 模型文件路径
        """
        self.model_path = model_path
        self._session = None
        self._env = None
        self._is_android = IS_ANDROID
        
        if self._is_android:
            self._init_android()
        else:
            self._init_desktop()
    
    def _init_android(self):
        """Android 平台初始化 - 使用 Chaquopy 内置 java 模块"""
        try:
            # Chaquopy 内置的 java 模块
            from java import jclass
            
            # 获取 ONNX Runtime Java 类
            self.OrtEnvironment = jclass('ai.onnxruntime.OrtEnvironment')
            self.OrtSession = jclass('ai.onnxruntime.OrtSession')
            self.OnnxTensor = jclass('ai.onnxruntime.OnnxTensor')
            self.HashMap = jclass('java.util.HashMap')
            
            # 创建环境
            self._env = self.OrtEnvironment.getEnvironment()
            
            # 创建会话
            self._session = self._env.createSession(self.model_path)
            
            print(f"[ONNX] Android 模式初始化成功: {self.model_path}")
            
        except Exception as e:
            print(f"[ONNX] Android 初始化失败: {e}")
            import traceback
            traceback.print_exc()
            self._session = None
    
    def _init_desktop(self):
        """桌面平台初始化 - 使用原生 onnxruntime"""
        try:
            import onnxruntime as ort
            
            # 创建推理会话
            self._session = ort.InferenceSession(
                self.model_path,
                providers=['CPUExecutionProvider']
            )
            
            print(f"[ONNX] 桌面模式初始化成功: {self.model_path}")
            
        except ImportError:
            print("[ONNX] onnxruntime 未安装，请运行: pip install onnxruntime")
            self._session = None
        except Exception as e:
            print(f"[ONNX] 桌面初始化失败: {e}")
            self._session = None
    
    def is_ready(self) -> bool:
        """检查推理引擎是否就绪"""
        return self._session is not None
    
    def run(self, inputs: Dict[str, Any]) -> Optional[List[Any]]:
        """
        运行推理
        
        Args:
            inputs: 输入字典，键为输入名称，值为数据
            
        Returns:
            输出列表
        """
        if not self.is_ready():
            print("[ONNX] 推理引擎未就绪")
            return None
        
        try:
            if self._is_android:
                return self._run_android(inputs)
            else:
                return self._run_desktop(inputs)
        except Exception as e:
            print(f"[ONNX] 推理失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _run_android(self, inputs: Dict[str, Any]) -> List[Any]:
        """Android 平台推理"""
        from java import jarray, jfloat
        
        # 创建输入 Map
        ort_inputs = self.HashMap()
        
        for name, data in inputs.items():
            # 将数据转换为 Java 数组
            if HAS_NUMPY and isinstance(data, np.ndarray):
                flat_data = data.flatten().astype(np.float32).tolist()
            elif isinstance(data, (list, tuple)):
                flat_data = list(data)
            else:
                flat_data = [float(data)]
            
            # 创建 Java float 数组
            java_array = jarray(jfloat)(flat_data)
            
            # 创建 OnnxTensor
            tensor = self.OnnxTensor.createTensor(self._env, java_array)
            ort_inputs.put(name, tensor)
        
        # 运行推理
        results = self._session.run(ort_inputs)
        
        # 转换输出
        outputs = []
        result_iter = results.values().iterator()
        while result_iter.hasNext():
            result = result_iter.next()
            value = result.getValue()
            # 转换为 Python list
            if HAS_NUMPY:
                outputs.append(np.array(list(value)))
            else:
                outputs.append(list(value))
        
        return outputs
    
    def _run_desktop(self, inputs: Dict[str, Any]) -> List[Any]:
        """桌面平台推理"""
        if HAS_NUMPY:
            # 确保输入是 numpy 数组
            np_inputs = {}
            for name, data in inputs.items():
                if isinstance(data, np.ndarray):
                    np_inputs[name] = data
                else:
                    np_inputs[name] = np.array(data, dtype=np.float32)
            
            outputs = self._session.run(None, np_inputs)
        else:
            outputs = self._session.run(None, inputs)
        
        return outputs
    
    def get_input_info(self) -> List[Dict[str, Any]]:
        """获取模型输入信息"""
        if not self.is_ready():
            return []
        
        if self._is_android:
            try:
                infos = []
                input_names = self._session.getInputNames()
                for i in range(input_names.size()):
                    name = input_names.get(i)
                    infos.append({"name": str(name), "index": i})
                return infos
            except:
                return [{"name": "input", "shape": "unknown"}]
        else:
            return [
                {
                    "name": inp.name,
                    "shape": inp.shape,
                    "type": inp.type,
                }
                for inp in self._session.get_inputs()
            ]
    
    def close(self):
        """关闭推理会话"""
        if self._session is not None:
            if self._is_android:
                try:
                    self._session.close()
                except:
                    pass
            self._session = None


# 便捷函数
def load_model(model_path: str) -> OnnxInference:
    """加载 ONNX 模型"""
    return OnnxInference(model_path)


def check_onnx_available() -> Dict[str, Any]:
    """检查 ONNX Runtime 是否可用"""
    result = {
        "platform": "android" if IS_ANDROID else "desktop",
        "available": False,
        "version": None,
        "providers": [],
        "numpy": HAS_NUMPY,
    }
    
    if IS_ANDROID:
        try:
            from java import jclass
            OrtEnvironment = jclass('ai.onnxruntime.OrtEnvironment')
            env = OrtEnvironment.getEnvironment()
            result["available"] = True
            result["version"] = "1.17.0 (AAR)"
            result["providers"] = ["CPU", "NNAPI"]
        except Exception as e:
            result["error"] = str(e)
    else:
        try:
            import onnxruntime as ort
            result["available"] = True
            result["version"] = ort.__version__
            result["providers"] = ort.get_available_providers()
        except ImportError:
            result["error"] = "onnxruntime not installed"
    
    return result


# 简单的测试函数
def test_onnx():
    """测试 ONNX Runtime 是否正常工作"""
    info = check_onnx_available()
    print(f"ONNX Runtime 检测结果:")
    print(f"  平台: {info['platform']}")
    print(f"  可用: {info['available']}")
    print(f"  版本: {info.get('version', 'N/A')}")
    print(f"  NumPy: {info['numpy']}")
    if 'error' in info:
        print(f"  错误: {info['error']}")
    return info
