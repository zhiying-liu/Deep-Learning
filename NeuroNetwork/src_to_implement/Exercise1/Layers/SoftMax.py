import numpy as np

class SoftMax:
    def __init__(self):
        self.trainable = False
        pass

    def forward(self, input_tensor):
        self._output_tensor = None
        #input_tensor.shape = (batch_size, num_classes)
        input_tensor = input_tensor - np.max(input_tensor, axis=1, keepdims=True) #防止exp太大
        exp_val  = np.exp(input_tensor)
        sum_exp = np.sum(exp_val, axis=1, keepdims=True) #所有样本之和
        self._output_tensor = exp_val / sum_exp
        return self._output_tensor

    def backward(self, error_tensor):
        #error(dL/dyi) * yj求和
        sum_term = np.sum(error_tensor * self._output_tensor, axis=1, keepdims=True)
        # prev_error = y_i * (δ_next_i - sum_j (y_j * δ_next_j))
        pre_error = self._output_tensor * (error_tensor - sum_term)

        return pre_error




