import copy
from Layers.SoftMax import SoftMax

class NeuralNetwork:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.loss = []  # loss value for each iteration after calling train
        self.layers = []
        self.data_layers = None  # input data and labels
        self.loss_layer = None  #the special layer providing loss and prediction
        self.softmax_layer = SoftMax()
        return

    def forward(self):
        input_tensor, label_tensor = self.data_layer.next()
        self.label_tensor = label_tensor #backward使用
        # forward 传播
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)

        loss = self.loss_layer.forward(input_tensor, label_tensor)
        return loss


    def backward(self):
        error_tensor = self.loss_layer.backward(self.label_tensor)
        #先 softmax back
        #再 传回FC
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)
        return error_tensor

    def append_layer(self, layer):
        if layer.trainable:
            layer.optimizer = copy.deepcopy(self.optimizer)
        self.layers.append(layer)
        return

    def train(self, iterations):
        for _ in range(iterations):
            loss = self.forward()
            self.loss.append(loss)
            self.backward()
            # self.optimizer.update()

    def test(self, input_tensor):
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        prediction = self.softmax_layer.forward(input_tensor)
        return prediction

