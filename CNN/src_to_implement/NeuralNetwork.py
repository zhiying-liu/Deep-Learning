import numpy as np
import copy


class NeuralNetwork:
    def __init__(self, optimizer, weights_initializer, bias_initializer):
        #difference betweened type list and instances of list
        self.loss = []
        self.optimizer = optimizer
        self.layers = []
        self.data_layer = None
        self.loss_layer = None
        self.weights_initializer = weights_initializer
        self.bias_initializer = bias_initializer

    def forward(self):
        input_tensor, label_tensor = self.data_layer.next()
        # Pass through every layer
        output_tensor = np.copy(input_tensor)
        for layer in self.layers:
            output_tensor = layer.forward(output_tensor)

        # Compute loss
        loss = self.loss_layer.forward(output_tensor, label_tensor)
        return loss, label_tensor

    def backward(self, label_tensor):
        # Start backpropagation from the loss layer
        error_tensor = self.loss_layer.backward(label_tensor)

        # Propagate gradients backward through all layers in reverse order
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)

    def append_layer(self, layer):
        if layer.trainable:
            # Assign a deep copy of the optimizer
            # use the optimizer to update the parameters
            layer.optimizer = copy.deepcopy(self.optimizer)
            layer.initialize(self.weights_initializer, self.bias_initializer)
        self.layers.append(layer)

    def train(self, iterations):
        for _ in range(iterations):
            # Perform forward pass and retrieve loss and label_tensor
            loss, label_tensor = self.forward()
            self.loss.append(loss)
            # Perform backward pass
            self.backward(label_tensor)

    def test(self, input_tensor):
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)

        # Return final output from the last layer
        return input_tensor
