import triton
import torch
import triton.language as tl

from ..utils import get_gemm_configs

@triton.autotune(
    configs=get_gemm_configs(),
    key=['M', 'N', 'K'],
)
@triton.jit
def _gemm_kernel(
        out_ptr, # MN
        x_ptr,  # MK
        y_ptr,  # MN
        stride_xm,
        stride_yk,
        stride_om,
        stride_on,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
):

    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    rm = (pid_m * BLOCK_M + tl.arange(start=0, end=BLOCK_M))[:, None]
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))[None, :]
    rk = tl.arange(start=0, end=BLOCK_K)

    x_ptrs = x_ptr + (rm * stride_xm + rk[None, :])
    y_ptrs = y_ptr + (rk[:, None] * stride_yk + rn)

    accumulator = tl.zeros(shape=(BLOCK_M, BLOCK_N), dtype=tl.float32)

    mask_m = rm < M  # M and N are not numel's, they are dimension lengths
    mask_n = rn < N
    OTHER = 0.

    for k in range(0, K, BLOCK_K):
        k_mask = (k + rk) < K

        x = tl.load(pointer=x_ptrs, mask=mask_m & k_mask[None, :], other=OTHER)
        y = tl.load(pointer=y_ptrs, mask=k_mask[:, None] & mask_n, other=OTHER)

        accumulator = tl.dot(input=x,
                             other=y,
                             acc=accumulator,
                             input_precision="ieee")

        # These pointer values only change along their respective matrices K axis
        # so their masks in tl.load along M and N axes remain the same
        x_ptrs += BLOCK_K
        y_ptrs += BLOCK_K * stride_yk

    out_ptrs = out_ptr + (rm * stride_om + rn * stride_on)
    out_mask = mask_m & mask_n

    tl.store(pointer=out_ptrs, value=accumulator, mask=out_mask)


@triton.autotune(
    configs=get_gemm_configs(),
    key=['M', 'N', 'K'],
)
@triton.jit
def _bias_gemm_kernel(
        out_ptr, # MN
        x_ptr,  # MK
        y_ptr,  # MN
        b_ptr,
        stride_xm,
        stride_yk,
        stride_om,
        stride_on,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    rm = (pid_m * BLOCK_M + tl.arange(start=0, end=BLOCK_M))[:, None]
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))[None, :]
    rk = tl.arange(start=0, end=BLOCK_K)

    x_ptrs = x_ptr + (rm * stride_xm + rk[None, :])
    y_ptrs = y_ptr + (rk[:, None] * stride_yk + rn)

    accumulator = tl.zeros(shape=(BLOCK_M, BLOCK_N), dtype=tl.float32)

    mask_m = rm < M  # M and N are not numel's, they are dimension lengths
    mask_n = rn < N
    OTHER = 0.

    for k in range(0, K, BLOCK_K):
        k_mask = (k + rk) < K

        x = tl.load(pointer=x_ptrs, mask=mask_m & k_mask[None, :], other=OTHER)
        y = tl.load(pointer=y_ptrs, mask=k_mask[:, None] & mask_n, other=OTHER)

        accumulator = tl.dot(input=x,
                             other=y,
                             acc=accumulator,
                             input_precision="ieee")

        x_ptrs += BLOCK_K
        y_ptrs += BLOCK_K * stride_yk

    # Basic GEMM up until here

    b = tl.load(pointer=b_ptr + rn, mask=mask_n)

    accumulator = tl.add(x=accumulator, y=b)

    # Same as basic GEMM after here

    out_ptrs = out_ptr + (rm * stride_om + rn * stride_on)
    out_mask = mask_m & mask_n

    tl.store(pointer=out_ptrs, value=accumulator, mask=out_mask)


@triton.autotune(
    configs=get_gemm_configs(),
    key=['M', 'N', 'K'],
)
@triton.jit
def _relu_layer_kernel(
out_ptr, # MN
        x_ptr,  # MK
        y_ptr,  # MN
        b_ptr,
        stride_xm,
        stride_yk,
        stride_om,
        stride_on,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    rm = (pid_m * BLOCK_M + tl.arange(start=0, end=BLOCK_M))[:, None]
    rn = (pid_n * BLOCK_N + tl.arange(start=0, end=BLOCK_N))[None, :]
    rk = tl.arange(start=0, end=BLOCK_K)

    x_ptrs = x_ptr + (rm * stride_xm + rk[None, :])
    y_ptrs = y_ptr + (rk[:, None] * stride_yk + rn)

    accumulator = tl.zeros(shape=(BLOCK_M, BLOCK_N), dtype=tl.float32)

    mask_m = rm < M  # M and N are not numel's, they are dimension lengths
    mask_n = rn < N
    OTHER = 0.

    for k in range(0, K, BLOCK_K):
        k_mask = (k + rk) < K

        x = tl.load(pointer=x_ptrs, mask=mask_m & k_mask[None, :], other=OTHER)
        y = tl.load(pointer=y_ptrs, mask=k_mask[:, None] & mask_n, other=OTHER)

        accumulator = tl.dot(input=x,
                             other=y,
                             acc=accumulator,
                             input_precision="ieee")

        x_ptrs += BLOCK_K
        y_ptrs += BLOCK_K * stride_yk

    # Basic GEMM up until here

    b = tl.load(pointer=b_ptr + rn, mask=mask_n)

    accumulator = tl.add(x=accumulator, y=b)

    accumulator = tl.maximum(x=accumulator, y=OTHER)  # OTHER = 0.

    # Same as basic GEMM after here

    out_ptrs = out_ptr + (rm * stride_om + rn * stride_on)
    out_mask = mask_m & mask_n

    tl.store(pointer=out_ptrs, value=accumulator, mask=out_mask)
