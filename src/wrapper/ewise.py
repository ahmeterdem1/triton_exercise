import triton
import torch
import triton.language as tl

from ..kernel.ewise import (_relu_kernel, _sigmoid_kernel,
                              _add_kernel, _softmax_kernel,
                              _dot_kernel, _cross_entropy_kernel)


def relu(x: torch.Tensor):

    output = torch.empty_like(x)
    n_elements = x.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    _relu_kernel[grid](output, x, n_elements)
    return output


def sigmoid(x: torch.Tensor):

    output = torch.empty_like(x)
    n_elements = x.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    _sigmoid_kernel[grid](output, x, n_elements)
    return output

def add(
        x: torch.Tensor,
        y: torch.Tensor,
    ):

    output = torch.empty_like(x)
    n_elements = x.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    _add_kernel[grid](x_ptr=x,
                      y_ptr=y,
                      output_ptr=output,
                      n_elements=n_elements)

    return output

def softmax(
        x: torch.Tensor,
):

    n_rows, n_cols = x.shape
    output = torch.empty_like(x)

    grid = lambda meta: (n_rows,)
    _softmax_kernel[grid](out_ptr=output,
                          x_ptr=x,
                          n_cols=n_cols,
                          row_stride=x.stride(0),
                          BLOCK_SIZE=triton.next_power_of_2(n_cols))

    return output


def cross_entropy(
        x: torch.Tensor,
        y: torch.Tensor,
):

    n_rows, n_cols = x.shape
    output = torch.empty(size=(n_rows,), device="cuda", dtype=torch.float32)

    grid = lambda meta: (n_rows,)
    _cross_entropy_kernel[grid](
        out_ptr=output,
        x_ptr=x,
        y_ptr=y,
        n_cols=n_cols,
        row_stride=x.stride(0),
        BLOCK_SIZE=triton.next_power_of_2(n_cols),
    )

    return output.mean()  # This is an array that probably is a lot smaller than x


def dot(
        x: torch.Tensor,
        y: torch.Tensor,
):
    n_elements = x.numel()

    output = torch.zeros((1,), device="cuda", dtype=torch.float32)

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _dot_kernel[grid](out_ptr=output,
                      x_ptr=x,
                      y_ptr=y,
                      n_elements=n_elements)

    return output
