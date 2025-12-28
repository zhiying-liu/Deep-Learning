
class Sgd:
    def __init__(self, learning_rate: float):
        self.learning_rate = learning_rate

    def calculate_update(self, weight_tensor, gradient_tensor):
        if weight_tensor.shape != gradient_tensor.shape:
            raise ValueError("Gradient and weight tensor must have the same shape.")
        return weight_tensor - self.learning_rate * gradient_tensor
