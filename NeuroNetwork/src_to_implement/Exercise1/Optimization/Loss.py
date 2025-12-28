from pycparser.ply.yacc import LRTable
from exercise1_material.src_to_implement.Exercise1.Layers.SoftMax import SoftMax
import numpy as np

class CrossEntropyLoss:
    def __init__(self):
        self.prediction_tensor = None
        self.label_tensor = None

    def forward(self, prediction_tensor, label_tensor):
        # self.prediction_tensor = np.clip(prediction_tensor, a_min=1e-10, a_max=1-1e-10)   #防止出现 log(0)
        self.prediction_tensor = prediction_tensor
        self.label_tensor = label_tensor

        epsilon = np.finfo(np.float64).eps
        # Compute the loss as the negative sum of the label_tensor times the log of the prediction_tensor
        loss = -np.sum(label_tensor * np.log(self.prediction_tensor + epsilon))
        return loss



    def backward(self, label_tensor):
        epsilon = np.finfo(np.float64).eps
        error_tensor = -(self.label_tensor / (self.prediction_tensor + epsilon))
        return error_tensor
