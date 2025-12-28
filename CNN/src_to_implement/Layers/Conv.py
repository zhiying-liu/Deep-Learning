import numpy as np
import copy
from numpy import convolve
from scipy.signal import correlate, correlate2d
from Layers.Base import BaseLayer

class Conv(BaseLayer):
    def __init__(self, stride_shape, convolution_shape, num_kernels):
        super().__init__()  # 初始化 BaseLayer 的内容
        # self.in_channels = in_channels
        # self.out_channels = out_channels
        # self.kernel_size = kernel_size
        self.stride_shape = stride_shape    #value or a tuple
        self.convolution_shape = convolution_shape
        self.num_kernels = num_kernels  #integer value
        self.trainable = True
        self.input_channels = self.convolution_shape[0]  #kernel深度，RGB=3
        self.kernel_shape = self.convolution_shape[1:] #初始化设置的kernel长宽

        self.weights = np.random.uniform(0, 1, size=(self.num_kernels, self.input_channels, *self.kernel_shape))
        self.bias = np.random.uniform(0, 1, size=(self.num_kernels,))
        self._gradient_weights = None
        self._gradient_bias = None
        self._optimizer = None
        self._bias_optimizer = None
        self.input_padded = None

    def initialize(self, weights_initializer, bias_initializer):
        c = self.convolution_shape[0]

        if len(self.convolution_shape) == 3:  # 2D: (C, kH, kW)
            c, kH, kW = self.convolution_shape
            weights_shape = (self.num_kernels, c, kH, kW)
            fan_in = c * kH * kW
            fan_out = self.num_kernels * kH * kW
        else:  # 1D: (C, W)
            c, w = self.convolution_shape
            weights_shape = (self.num_kernels, c, w)
            fan_in = c * w
            fan_out = self.num_kernels * w

        self.weights = weights_initializer.initialize(weights_shape, fan_in, fan_out)
        self.bias = bias_initializer.initialize((self.num_kernels,), self.num_kernels, self.num_kernels)

        # 梯度缓存也建好
        self._gradient_weights = np.zeros_like(self.weights)
        self._gradient_bias = np.zeros_like(self.bias)

    def forward(self, input_tensor):
        batch_size = input_tensor.shape[0]
        self.input_tensor = input_tensor

        if len(self.convolution_shape) == 2:
            # ---------- 1D ----------
            input_width = input_tensor.shape[2]
            kernel_width = self.weights.shape[2]
            stride = self.stride_shape[0]
            # pad = (kernel_width - 1) // 2  # integer
            # 1. 计算起始 Padding (向下取整)
            padding_w_start = (kernel_width - 1) // 2
            # 2. 计算结束 Padding (确保总和是 kernel_w - 1)
            padding_w_end = (kernel_width - 1) - padding_w_start

            # output_width = (input_width + 2*pad - kernel_width) // stride + 1
            output_width = (input_width - 1) // stride + 1

            output = np.zeros((batch_size, self.num_kernels, output_width))
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    cov_accum = np.zeros(output_width)  # 初始化累加器 (1D shape)
                    for c in range(self.input_channels):
                        input_padded = np.pad(
                            input_tensor[b, c],
                            pad_width=(padding_w_start, padding_w_end),
                        )
                        # self.input_padded = input_padded
                        cov = correlate(input_padded, self.weights[k, c], mode='valid')
                        cov = cov[::self.stride_shape[0]]  # stride
                        cov_accum += cov  # 在这里累加
                    output[b, k] = cov_accum + self.bias[k]

        else:
            # ---------- 2D ----------
            H, W = input_tensor.shape[2], input_tensor.shape[3]
            kernel_h, kernel_w = self.weights.shape[2], self.weights.shape[3]
            stride_h, stride_w = self.stride_shape[0], self.stride_shape[1]

            # pad_h = (kernel_h - 1) // 2
            # pad_w = (kernel_w - 1) // 2
            # 1. 计算起始 Padding (向下取整)
            pad_h_start = (kernel_h - 1) // 2
            pad_h_end = (kernel_h - 1) - pad_h_start
            # 2. 计算结束 Padding (确保总和是 kernel_w - 1)
            pad_w_start = (kernel_w - 1) // 2
            pad_w_end = (kernel_w - 1) - pad_w_start

            # output_h = (H + 2*pad_h  - kernel_h) // stride_h + 1
            # output_w = (W+ 2*pad_w - kernel_w) // stride_w + 1
            output_h = (H - 1) // stride_h + 1
            output_w = (W - 1) // stride_w + 1

            output = np.zeros((batch_size, self.num_kernels, output_h, output_w))
            for b in range(batch_size):
                for k in range(self.num_kernels):
                    cov_accum = np.zeros((output_h, output_w))
                    for c in range(self.input_channels):
                        input_padded = np.pad(
                            input_tensor[b, c],
                            ((pad_h_start, pad_h_end), (pad_w_start, pad_w_end))
                        )
                        # self.input_padded = input_padded
                        cov = correlate2d(input_padded, self.weights[k, c], mode='valid')
                        cov = cov[::self.stride_shape[0], ::self.stride_shape[1]]
                        cov_accum += cov
                    output[b, k] = cov_accum + self.bias[k]
        return output

    def backward(self, error_tensor):
        batch_size = error_tensor.shape[0]
        self.kernel_dim = len(self.kernel_shape)
        # 初始化 error_tensor_next（同 input 大小）
        error_tensor_next = np.zeros_like(self.input_tensor)
        self._gradient_weights = np.zeros_like(self.weights)

        # ====== 一次性把所有 error 求和 =======
        if self.kernel_dim == 1:
            self._gradient_bias = np.sum(error_tensor, axis=(0, 2))  # shape (K,)
        else:
            self._gradient_bias = np.sum(error_tensor, axis=(0, 2, 3))  # shape (K,)

        # ====== stride backward 必须做“上采样” =======
        if self.kernel_dim == 1:
            stride = self.stride_shape[0]
            # 构建 fullError，与 forward 之前的 same padding 对齐
            fullError = np.zeros((batch_size, self.num_kernels, self.input_tensor.shape[2]))
            _, _, error_w = error_tensor.shape
            fullError[:, :, ::stride] = error_tensor  # 关键步骤：stride 逆操作
            # fullError[:, :, :error_w * stride : stride] = error_tensor
        else:
            stride_h, stride_w = self.stride_shape
            _, _, H, W = self.input_tensor.shape
            _, _, err_h, err_w = error_tensor.shape
            fullError = np.zeros((batch_size, self.num_kernels, H, W))
            fullError[:, :, ::stride_h, ::stride_w] = error_tensor
            # fullError[:, :, :err_h * stride_h : stride_h, :err_w * stride_w : stride_w] = error_tensor

        # ===================== 1D conv=====================
        if self.kernel_dim == 1:
            kW = self.kernel_shape[0]
            pad_left = (kW - 1) // 2
            pad_right = (kW - 1) - pad_left
            padded_input = np.pad(
                self.input_tensor,
                ((0, 0), (0, 0), (pad_left, pad_right)),
                mode="constant",
            )
            grad_input = np.zeros_like(self.input_tensor)

            for b in range(batch_size):
                for k in range(self.num_kernels):
                    for c in range(self.input_channels):
                        # ====== 计算权重梯度 ======
                        # patch: 输入段
                        # fullError[b,k]: 还原stride后的误差
                        padded_error = np.pad(fullError[b, k], pad_width=(pad_left, pad_right), mode='constant')
                        # padded input:(H+kH-1, W+kW-1), padded_error(H, W) as conv kernel, 输出(2p+1, 2pad+1)=(kernel, kernel)
                        self._gradient_weights[k, c] += correlate(
                            padded_input[b, c],
                            fullError[b, k],
                            mode='valid'
                        )

                        # ====== 计算对输入的误差 ======
                        flipped_kernel = np.flip(self.weights[k, c])  # ← 修复点
                        grad_input[b, c] += convolve(fullError[b, k], flipped_kernel, mode='same')

            return grad_input
        else:
            # =============== 2D conv =====================
            kH, kW = self.kernel_shape
            pad_h_start = (kH - 1) // 2
            pad_h_end = (kH - 1) - pad_h_start
            pad_w_start = (kW - 1) // 2
            pad_w_end = (kW - 1) - pad_w_start

            padded_input = np.pad(
                self.input_tensor,
                ((0, 0),
                 (0, 0),
                 (pad_h_start, pad_h_end),
                 (pad_w_start, pad_w_end)),
                mode="constant",
            )
            grad_input = np.zeros_like(self.input_tensor)

            for b in range(batch_size):
                for k in range(self.num_kernels):
                    for c in range(self.input_channels):
                        padded_error = np.pad(
                            fullError[b, k],
                            pad_width=((pad_h_start, pad_h_end), (pad_w_start, pad_w_end)),
                            mode='constant'
                        )
                        # ===== 权重梯度 =====
                        # padded input:(H+kH-1, W+kW-1), error_tensor(H, W) as conv kernel, 输出(2p+1, 2pad+1)=(kernel, kernel)
                        self._gradient_weights[k, c] += correlate2d(
                            padded_input[b, c],
                            fullError[b, k],
                            mode='valid'
                        )

                        # ===== 输入梯度（使用翻转后的卷积核！）=====
                        flipped_kernel = np.flip(self.weights[k, c], axis=(0, 1))  # ← 修复点
                        grad_input[b, c] += correlate2d(
                            fullError[b, k],
                            flipped_kernel,
                            mode='same'
                        )
        # 更新（可保持你的原结构）
        if self._optimizer:
            self.weights = self._optimizer.calculate_update(self.weights, self._gradient_weights)

        if self._bias_optimizer:
            self.bias = self._bias_optimizer.calculate_update(self.bias, self._gradient_bias)

        return grad_input


    @property
    def gradient_weights(self):
        return self._gradient_weights
    @property
    def gradient_bias(self):
        return self._gradient_bias

    @property
    def optimizer(self):
        return self._optimizer
    @optimizer.setter
    def optimizer(self, optimizer_obj):
        self._optimizer = optimizer_obj
        # Create separate optimizer instances for weights and bias if not None
        if optimizer_obj is not None:
            self.optimizerWeights = copy.deepcopy(optimizer_obj)
            self.optimizerBias = copy.deepcopy(optimizer_obj)
        else:
            self.optimizerWeights = None
            self.optimizerBias = None