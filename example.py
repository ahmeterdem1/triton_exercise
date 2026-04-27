import torch
import triton
from src.wrapper import gemm, bias_gemm, relu_layer, softmax, dot
import numpy as np

# batch size, hidden, hidden
M, K, N = 128, 4096, 4096
x = torch.randn((M, K), device="cuda", dtype=torch.float32)
y = torch.randn((K, N), device="cuda", dtype=torch.float32)
b = torch.randn((N,), device="cuda", dtype=torch.float32)

# matmul

print("Starting matmul experiments")

torch_results = triton.testing.do_bench(lambda: x @ y, warmup=5, rep=50)
torch.cuda.empty_cache()

print(f"Torch matmul results: {np.mean(torch_results):.5f} ms")

triton_results = triton.testing.do_bench(lambda: gemm(x, y), warmup=5, rep=50)
torch.cuda.empty_cache()

print(f"Triton matmul results: {np.mean(triton_results):.5f} ms")

torch_result = x @ y
max_error = torch.max(torch.abs(torch_result - gemm(x, y))).item()

print(f"Max error: {max_error}")

# relu layer

print("Starting linear layer with relu experiments")

torch_results = triton.testing.do_bench(lambda: torch.relu(x @ y + b), warmup=5, rep=50)
torch.cuda.empty_cache()

print(f"Torch relu layer results: {np.mean(torch_results):.5f} ms")

triton_results = triton.testing.do_bench(lambda: relu_layer(x, y, b), warmup=5, rep=50)
torch.cuda.empty_cache()

print(f"Triton relu layer results: {np.mean(triton_results):.5f} ms")

torch_result = torch.relu(x @ y + b)
max_error = torch.max(torch.abs(torch_result - relu_layer(x, y, b))).item()

print(f"Max error: {max_error}")




