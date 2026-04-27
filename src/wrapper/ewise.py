import triton
import torch
import triton.language as tl

from ..kernel.ewise import (_relu_kernel, _sigmoid_kernel,
                              _add_kernel, _softmax_kernel,
                              _dot_kernel, _cross_entropy_kernel,
                            _scor_kernel)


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


def scor(
        x: torch.Tensor,
        y: torch.Tensor,
        random_indexes: torch.Tensor = None,
        alpha: float = 1e-04,
):
    n_rows, n_cols = x.shape
    ce_output = torch.empty(size=(n_rows,), device="cuda", dtype=torch.float32)
    scor_output = torch.empty(size=(n_rows,), device="cuda", dtype=torch.float32)
    if random_indexes is None:
        random_indexes = torch.randint(low=0, high=n_cols, size=(n_rows,), device="cuda")

    x_t = x.t().contiguous()

    grid = lambda meta: (n_rows,)
    _scor_kernel[grid](
        ce_out_ptr=ce_output,
        scor_out_ptr=scor_output,
        x_ptr=x,
        x_t_ptr=x_t,
        y_ptr=y,
        random_index_ptr=random_indexes,
        B=n_rows,
        C=n_cols,
        stride_xb=x.stride(0),
        stride_xt=x_t.stride(0),
        BLOCK_SIZE=triton.next_power_of_2(max(n_cols, n_rows)),
    )

    return ce_output.mean() + alpha * torch.sqrt(torch.sum(scor_output, dim=0))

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
