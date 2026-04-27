import torch
from torch import autograd

from ..wrapper import relu_layer, gemm, bias_gemm, relu, softmax

class ReluLayerBackend(autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias):

        output = relu_layer(x, weight, bias)
        ctx.save_for_backward(x, weight, output)

        return output

    @staticmethod
    def backward(ctx, grad_output):

        x, weight, output = ctx.saved_tensors

        relu_grad = (output > 0).type(grad_output.dtype)

        d_linear = grad_output * relu_grad

        grad_x = gemm(d_linear, weight.t().contiguous())
        grad_weight = gemm(x.t().contiguous(), d_linear)
        grad_bias = d_linear.sum(0)

        return grad_x, grad_weight, grad_bias


def apply_relu_layer(x, weight, bias):
    return ReluLayerBackend.apply(x, weight, bias)


class LinearLayerBackend(autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias):
        output = bias_gemm(x, weight, bias)
        ctx.save_for_backward(x, weight, output)

        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, output = ctx.saved_tensors

        grad_x = gemm(grad_output, weight.t().contiguous())
        grad_weight = gemm(x.t().contiguous(), grad_output)
        grad_bias = grad_output.sum(0)

        return grad_x, grad_weight, grad_bias


def apply_linear_layer(x, weight, bias):
    return LinearLayerBackend.apply(x, weight, bias)


class SoftmaxLayerBackend(autograd.Function):

    @staticmethod
    def forward(ctx, x):  # dim is always -1

        y = softmax(x)

        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, grad_output):

        y, = ctx.saved_tensors

        grad_times_y = grad_output * y

        sum_grad_times_y = torch.sum(grad_times_y, dim=-1, keepdim=True)

        grad_input = y * (grad_output - sum_grad_times_y)

        return grad_input,


def apply_softmax_layer(x):
    return SoftmaxLayerBackend.apply(x)