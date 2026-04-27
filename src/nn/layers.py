import torch

from .backend import apply_relu_layer, apply_linear_layer, apply_softmax_layer


class ReluLayer(torch.nn.Module):

    def __init__(self, in_features, out_features):
        super(ReluLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.weight = torch.nn.Parameter(torch.randn(in_features, out_features))
        self.bias = torch.nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return apply_relu_layer(x, self.weight, self.bias)


class LinearLayer(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(LinearLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.weight = torch.nn.Parameter(torch.randn(in_features, out_features))
        self.bias = torch.nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return apply_linear_layer(x, self.weight, self.bias)


class SoftmaxLayer(torch.nn.Module):

    def __init__(self):
        super(SoftmaxLayer, self).__init__()

    def forward(self, x):
        return apply_softmax_layer(x)


