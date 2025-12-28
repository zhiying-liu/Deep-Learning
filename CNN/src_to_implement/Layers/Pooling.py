import numpy as np
from .Base import BaseLayer

class Pooling(BaseLayer):
    def __init__(self, stride_shape, pooling_shape):
        super().__init__()
        # 都转换成标准的 tuple 形式
        self.argmax = None
        if isinstance(stride_shape, int):
            self.stride_shape = (stride_shape, stride_shape)
        else:
            self.stride_shape = tuple(int(s) for s in stride_shape)

        if isinstance(pooling_shape, int):
            self.pooling_shape = (pooling_shape, pooling_shape)
        else:
            self.pooling_shape = tuple(int(s) for s in pooling_shape)

        self.strideY, self.strideX = self.stride_shape
        self.pool_height, self.pool_width = self.pooling_shape
        self.maxIndices = None

    def forward(self, input_tensor):
        # store input for backwards
        self.input_tensor = input_tensor
        batch_size, in_channel, height, width = input_tensor.shape

        # 初始化output大小
        output_height = (height - self.pool_height) // self.strideY + 1
        output_width = (width - self.pool_width) // self.strideX + 1
        # output tensor
        output = np.zeros((batch_size, in_channel, output_height, output_width))

        # store argmax positions: (batch, channel, out_h, out_w, 2)
        self.maxIndices = np.zeros((batch_size, in_channel, output_height, output_width, 2), dtype=int)

        for b in range(batch_size):
            for c in range(in_channel):
                for out_h in range(output_height):
                    for out_w in range(output_width):
                        h_start = out_h * self.strideY
                        w_start = out_w * self.strideX
                        h_end = h_start + self.pool_height
                        w_end = w_start + self.pool_width

                        region = input_tensor[b, c, h_start:h_end, w_start:w_end]
                        flat_index = np.argmax(region)
                        max_h, max_w = np.unravel_index(flat_index, region.shape)

                        # store output
                        output[b, c, out_h, out_w] = region[max_h, max_w]

                        # store absolute coordinates for backward
                        self.maxIndices[b, c, out_h, out_w] = (h_start + max_h, w_start + max_w)

        return output

    def backward(self, error_tensor):
        batch_size, in_channel, out_height, out_width = error_tensor.shape
        bw_input = np.zeros_like(self.input_tensor)

        for b in range(batch_size):
            for c in range(in_channel):
                for out_h in range(out_height):
                    for out_w in range(out_width):
                        max_index = self.maxIndices[b, c, out_h, out_w]

                        # retrieve saved max index (absolute pos)
                        max_h, max_w = self.maxIndices[b, c, out_h, out_w]

                        # propagate gradient only to the max location
                        bw_input[b, c, max_h, max_w] += error_tensor[b, c, out_h, out_w]

        return bw_input



