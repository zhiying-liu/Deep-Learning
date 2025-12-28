import numpy as np

class Constant:
    def __init__(self, constant=0.1):
        self.constant = constant

    #initializer 不知道 FullyConnected 的权重形状，必须由 layer 明确告诉它。
    def initialize(self, weights_shape, fan_in, fan_out):
        return np.full(weights_shape, self.constant)

class UniformRandom:
    def __init__(self):
        pass

    def initialize(self, weights_shape, fan_in, fan_out):
        return np.random.uniform(0, 1, size=weights_shape)

class Xavier:
    def __init__(self):
        pass

    def initialize(self, weights_shape, fan_in, fan_out):
        std = np.sqrt(2 / (fan_in + fan_out))
        return np.random.normal(0, std, weights_shape)

class He:
    def __init__(self):
        pass

    def initialize(self, weights_shape, fan_in, fan_out):
        std = np.sqrt(2 / fan_in)
        return np.random.normal(0, std, weights_shape)