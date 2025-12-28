import numpy as np
from exercise1_material.src_to_implement.Exercise1.Layers.Base import BaseLayer

class ReLU(BaseLayer):
    def __init__(self):
        super().__init__()  # 初始化 BaseLayer 的内容
        self.trainable = False
        self._input_tensor = None #防止有人先调用back出现它没被赋值的情况
        pass

    def forward(self, input_tensor):
        self._input_tensor = input_tensor
        # if input_tensor >= 0:
        #     next_layer = self.input_tensor
        # if input_tensor < 0:
        #     next_layer = 0
        return np.maximum(input_tensor, 0)

    def backward(self, error_tensor):
        relu_grad = (self._input_tensor > 0).astype(error_tensor.dtype)
        return error_tensor * relu_grad
