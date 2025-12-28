import numpy as np
from Optimization.Optimizers import Sgd

class FulllyConnected:
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size

        # self.lr #learning rate

        self.trainable = True
        self.weight = np.random.uniform(0,1, size=(self.input_size, self.output_size))
        self.b = np.random.rand(self.output_size)

        self._optimizer = None

    @property
    def optimizer(self):
        """getter: layer.optimizer"""
        return self._optimizer
    @optimizer.setter
    def optimizer(self, optimizer):
        """setter: layer.optimizer"""
        self._optimizer = optimizer

    def forward(self, input_tensor):
        self.input = input_tensor
        tensor = input_tensor @ self.weight + self.b #(linear output)
        return tensor

    def backward(self, error_tensor):
        #calculate gradient
        gradient_weights = self.input_tensor.T @ error_tensor
        gradient_b = np.sum(error_tensor, axis=0)

        #上一步的error tensor
        pre_error = error_tensor @ self.weight.T
        if self.optimizer is not None:
            self.weight = self._optimizer.calculate_update(self.weight, gradient_weights)
            self.b = self._optimizer.calculate_update(self.b, gradient_b)
        return pre_error




