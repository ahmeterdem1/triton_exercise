import triton
import torch
import triton.language as tl

from ..utils import get_configs

@triton.autotune(
    configs=get_configs(),
    key=["n_elements"],
)
@triton.jit
def _relu_kernel(
        out_ptr,
        x_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr
    ):

    pid = tl.program_id(axis=0)

    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(start=0, end=BLOCK_SIZE)
    mask = offset < n_elements

    x = tl.load(pointer=x_ptr + offset, mask=mask)
    output = tl.maximum(x=x, y=0)

    tl.store(pointer=out_ptr + offset, value=output, mask=mask)


@triton.autotune(
    configs=get_configs(),
    key=["n_elements"],
)
@triton.jit
def _sigmoid_kernel(
        out_ptr,
        x_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr
    ):

    pid = tl.program_id(axis=0)

    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(start=0, end=BLOCK_SIZE)
    mask = offset < n_elements

    x = tl.load(pointer=x_ptr + offset, mask=mask)
    x = 1 + tl.exp(x=-x)
    x = tl.div_rn(x=1, y=x)

    tl.store(pointer=out_ptr + offset, value=x, mask=mask)

@triton.autotune(
    configs=get_configs(),
    key=["n_elements"],
)
@triton.jit
def _add_kernel(
        x_ptr,
        y_ptr,
        output_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr
    ):

    pid = tl.program_id(axis=0)

    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    output = x + y

    tl.store(output_ptr + offsets, output, mask=mask)


# No autotune here
@triton.jit
def _softmax_kernel(
        out_ptr,
        x_ptr,
        n_cols,
        row_stride,
        BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    row_start_index = pid * row_stride

    # block size has to be equal or bigger than the num colums
    offsets = tl.arange(start=0, end=BLOCK_SIZE)
    mask = offsets < n_cols

    x = tl.load(pointer=x_ptr + row_start_index + offsets, mask=mask, other=-float("inf"))
    x = x - tl.max(input=x, axis=0)
    x = tl.exp(x=-x)
    x = x / tl.sum(input=x, axis=0)

    tl.store(pointer=out_ptr + row_start_index + offsets, value=x, mask=mask)


@triton.jit
def _cross_entropy_kernel(
        out_ptr,  # output, (B,) => (1,)
        x_ptr,  # logits (B, C) => (1, BLOCK_SIZE)
        y_ptr,  # indexes (B,) => (1,)
        n_cols,
        row_stride,
        BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    row_start_index = pid * row_stride
    offsets = tl.arange(start=0, end=BLOCK_SIZE)
    mask = offsets < n_cols

    y = tl.load(pointer=y_ptr + pid)

    x = tl.load(pointer=x_ptr + row_start_index + offsets, mask=mask, other=-float("inf"))
    max_logit = tl.max(input=x, axis=0)
    lse = max_logit + tl.log(tl.sum(input=tl.exp(x - max_logit), axis=0))

    logit = tl.load(x_ptr + row_start_index + y)

    tl.store(pointer=out_ptr + pid, value=lse - logit)

@triton.jit
def _scor_kernel(
        ce_out_ptr,  # ce output
        scor_out_ptr,  #  (N, C, C) where "N" is the num_threads
        x_ptr,
        x_t_ptr,
        y_ptr,
        random_index_ptr,
        B,
        C,
        stride_xb,
        stride_xt,
        BLOCK_SIZE: tl.constexpr  # Should both encapsulate B and C
):
    pid = tl.program_id(axis=0)

    row_start_index = pid * stride_xb
    column_start_index = (pid % C) * stride_xt
    offsets = tl.arange(start=0, end=BLOCK_SIZE)
    mask = offsets < C
    scor_mask = offsets < B

    y = tl.load(pointer=y_ptr + pid)

    x = tl.load(pointer=x_ptr + row_start_index + offsets, mask=mask, other=-float("inf"))
    max_logit = tl.max(input=x, axis=0)
    lse = max_logit + tl.log(tl.sum(input=tl.exp(x - max_logit), axis=0))

    logit = tl.load(x_ptr + row_start_index + y)

    tl.store(pointer=ce_out_ptr + pid, value=lse - logit)

    # CE computation ended here, scor begins
    scor_x = tl.load(pointer=x_t_ptr + column_start_index + offsets, mask=scor_mask, other=0.)
    random_index = tl.load(pointer=random_index_ptr + pid)
    scor_other_x = tl.load(x_t_ptr + random_index * stride_xt + offsets, mask=scor_mask, other=0.)

    scor_value = tl.sum(scor_x * scor_other_x)
    tl.store(pointer=scor_out_ptr + pid, value=scor_value * scor_value)


@triton.autotune(
    configs=get_configs(),
    key=["n_elements"],
)
@triton.jit
def _dot_kernel(
        out_ptr,
        x_ptr,
        y_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)

    block_start_index = pid * BLOCK_SIZE
    offset = block_start_index + tl.arange(start=0, end=BLOCK_SIZE)
    mask = offset < n_elements

    x = tl.load(pointer=x_ptr + offset, mask=mask, other=0.)
    y = tl.load(pointer=y_ptr + offset, mask=mask, other=0.)

    x = tl.sum(input=x * y, axis=0)

    tl.atomic_add(pointer=out_ptr, val=x)

