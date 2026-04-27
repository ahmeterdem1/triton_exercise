import triton
import torch
import triton.language as tl

from ..kernel.linear import (_gemm_kernel, _bias_gemm_kernel,
                               _relu_layer_kernel)


def gemm(
        x: torch.Tensor,
        y: torch.Tensor,
):

    M, K, N = x.shape[0], x.shape[1], y.shape[1]

    output = torch.empty(size=(M, N), device="cuda", dtype=x.dtype)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]),)

    _gemm_kernel[grid](
        out_ptr=output,
        x_ptr=x,
        y_ptr=y,
        stride_xm=x.stride(0),
        stride_yk=y.stride(0),
        stride_om=output.stride(0),
        stride_on=output.stride(-1),
        M=M,
        N=N,
        K=K,
    )

    return output


def bias_gemm(
        x: torch.Tensor,
        y: torch.Tensor,
        b: torch.Tensor,
):

    M, K, N = x.shape[0], x.shape[1], y.shape[1]

    output = torch.empty(size=(M, N), device="cuda", dtype=x.dtype)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]),)

    _bias_gemm_kernel[grid](
        out_ptr=output,
        x_ptr=x,
        y_ptr=y,
        b_ptr=b,
        stride_xm=x.stride(0),
        stride_yk=y.stride(0),
        stride_om=output.stride(0),
        stride_on=output.stride(-1),
        M=M,
        N=N,
        K=K,
    )

    return output


def relu_layer(
        x: torch.Tensor,
        y: torch.Tensor,
        b: torch.Tensor,
):

    M, K, N = x.shape[0], x.shape[1], y.shape[1]

    output = torch.empty(size=(M, N), device="cuda", dtype=x.dtype)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]),)

    _relu_layer_kernel[grid](
        out_ptr=output,
        x_ptr=x,
        y_ptr=y,
        b_ptr=b,
        stride_xm=x.stride(0),
        stride_yk=y.stride(0),
        stride_om=output.stride(0),
        stride_on=output.stride(-1),
        M=M,
        N=N,
        K=K,
    )

    return output
