import numpy as np
from Layers.Base import BaseLayer
# from exercise3_material.src_to_implement.TrainLeNet import batch_size


class Flatten(BaseLayer):
    def __init__(self):
        super().__init__()
        self.input_shape = None
        self.output_shape = None

    def forward(self, input_tensor):
        self.input_shape = input_tensor.shape
        batch_size = self.input_shape[0]
        total_feature = np.prod(self.input_shape[1:])
        output_tensor = input_tensor.reshape(batch_size, total_feature)
        return output_tensor

    def backward(self, error_tensor):
        output_error = error_tensor.reshape(self.input_shape)
        return output_error
