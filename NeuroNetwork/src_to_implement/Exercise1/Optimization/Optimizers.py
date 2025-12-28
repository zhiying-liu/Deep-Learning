import numpy as np
from nbformat.v2 import new_worksheet


class Sgd:
    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate

    def calculate_update(self, weight_tensor, gradient_tensor):
        return weight_tensor - self.learning_rate * gradient_tensor

class SgdWithMomentum:
    def __init__(self, learning_rate: float, momentum_rate: float):
        self.learning_rate = learning_rate
        self.momentum_rate = momentum_rate
        self.v = None

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.v is None:
            self.v = np.zeros_like(weight_tensor)
        self.v = self.momentum_rate * self.v + gradient_tensor #v：梯度累积的速度
        new_weight_tensor = weight_tensor - self.learning_rate * self.v
        return new_weight_tensor

class Adam:
    def __init__(self, learning_rate: float, mu: float, rho: float):
        self.learning_rate = learning_rate
        self.mu = mu
        self.rho = rho
        self.v = None
        self.r = None
        self.t = None
        self.epsilon = 1e-8

    def calculate_update(self, weight_tensor, gradient_tensor):
        if self.v is None:
            self.v = np.zeros_like(weight_tensor)
            self.r = np.zeros_like(weight_tensor)
        self.t += 1

        self.v = self.mu*self.v + (1-self.mu)*gradient_tensor
        self.r = self.rho*self.r + (1-self.rho)*gradient_tensor
        # Bias Correction
        v_hat = self.v / 1 - self.mu**self.t
        r_hat = self.r / 1 - self.rho**self.t
        new_weight_tensor = weight_tensor - self.learning_rate * v_hat / (np.sqrt(r_hat) + self.epsilon)

        return new_weight_tensor