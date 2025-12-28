import numpy as np
from exercise1_material.src_to_implement.Exercise1.Optimization.Optimizers import Sgd
from Layers.Base import BaseLayer

class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()  # 初始化 BaseLayer 的内容
        self.input_size = input_size
        self.output_size = output_size
        self.trainable = True
        self.weights = np.random.uniform(0, 1, (input_size + 1, output_size))  # 生成一个范围在0-1 大小为i+1，o的矩阵
        #+1为了对应前向处理weight时用到多一列的bias，上一行
        self._optimizer = None
        self._gradient_weights = None

    def initialize(self,weights_initializer, bias_initializer):
        self.weights[:-1, :] = weights_initializer.initialize((self.input_size, self.output_size), self.input_size, self.output_size)
        self.weights[-1, :] = bias_initializer.initialize((1, self.output_size), 1, self.output_size)


    # ---------- forward -----------
    def forward(self, input_tensor):
        # bias_w = np.ones((input_tensor.shape[0], 1))             #加bias incooreperate into weight mateix
        batch_size = input_tensor.shape[0]     # size 获取出入张量的批次大小
        bias_w = np.ones((batch_size, 1))      # 偏置列 全为1
        input_tensor_bias = np.hstack((input_tensor, bias_w))    #变成(batch_size, input_dim + 1)
        self.input_tensor = input_tensor_bias                  #传入grad_weight的input要加bias列
        tensor = self.input_tensor @ self.weights               #(linear output)
        return tensor # (batch_size * output_dim)

    # ---------- backward -----------
    def backward(self, error_tensor):
        #calculate gradient dL/dW
        self._gradient_weights = self.input_tensor.T @ error_tensor  #gradient weight不用去那一列因为bias也需要更新
        #上一步的error tensor dL/dY
        pre_error = error_tensor @ self.weights.T
        # error_tensor:(batch_size,output_dim) self.weight:(inp_dim+1,output_dim)
        pre_error = pre_error[:, :-1]  # remove added column in the input_size
        if self.optimizer is not None:
            self.weights = self._optimizer.calculate_update(self.weights, self._gradient_weights)
        return pre_error

    # def backward(self, error_tensor):
    #     self._gradient_weights = np.dot(self.input_tensor.T, error_tensor)  # 误差张量
    #     if self.optimizer is not None:
    #         self.weights = self.optimizer.calculate_update(self.weights, self._gradient_weights)
    #     # 返回去掉偏置列的误差张量
    #     return np.dot(error_tensor, self.weights.T)[:, :-1]  #

    # ---------- optimizer property ----------
    @property
    def optimizer(self):
        """getter: layer.optimizer"""
        return self._optimizer
    @optimizer.setter
    def optimizer(self, optimizer):
        """setter: layer.optimizer"""
        self._optimizer = optimizer

    # ---------- gradient_weights property ----------
    @property
    def gradient_weights(self):
        return self._gradient_weights





