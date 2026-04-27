import torch
import torch.nn.functional as F
import triton
import numpy as np

# Import your custom cross entropy wrapper here
# Assuming you placed it in src/wrapper/ewise.py
from src.wrapper.ewise import cross_entropy, scor

import torch
import torch.nn.functional as F


def classic_scor(x: torch.Tensor,
                 y: torch.Tensor,
                 random_indexes: torch.Tensor,
                 alpha: float = 1e-04):
    B, C = x.shape

    # 1. CROSS ENTROPY
    ce_loss = F.cross_entropy(x, y, reduction='mean')

    # 2. SCOR COMPUTATION
    # Create the column indices for the first vector (pid % C)
    safe_col_indexes = torch.arange(B, device=x.device) % C

    # Extract the columns. This creates two (B, B) matrices where
    # each column 'i' is the column vector we want to dot product.
    cols1 = x[:, safe_col_indexes]
    cols2 = x[:, random_indexes]

    # Element-wise multiply and sum along the row dimension (dim=0)
    # This gives us a 1D tensor of shape (B,) containing the dot products
    dot_products = torch.sum(cols1 * cols2, dim=0)

    # Square the dot products
    scor_output = dot_products ** 2

    # Final aggregation matching your wrapper
    scor_loss = alpha * torch.sqrt(torch.sum(scor_output))

    return ce_loss + scor_loss


def test_scor():
    torch.manual_seed(42)

    # Use 4096 x 4096 for a fair test (fits in BLOCK_SIZE safely)
    B, C = 4096, 4096
    print(f"Testing SCOR with B={B}, C={C}")

    # Generate data
    x = torch.randn(B, C, device="cuda", dtype=torch.float32)
    y = torch.randint(0, C, (B,), device="cuda", dtype=torch.int64)
    random_indexes = torch.randint(0, C, (B,), device="cuda", dtype=torch.int64)

    # ==========================================
    # 1. CORRECTNESS TEST
    # ==========================================
    print("\n--- Correctness Test ---")

    torch_loss = classic_scor(x, y, random_indexes)
    triton_loss = scor(x, y, random_indexes)

    diff = abs((torch_loss - triton_loss).item())

    print(f"PyTorch Loss: {torch_loss.item():.6f}")
    print(f"Triton Loss:  {triton_loss.item():.6f}")
    print(f"Absolute Difference: {diff:.6f}")

    if diff < 1e-4:
        print("✅ Correctness Test Passed!")
    else:
        print("❌ Correctness Test Failed!")

    # ==========================================
    # 2. SPEED BENCHMARK
    # ==========================================
    print("\n--- Speed Benchmark ---")

    ms_torch = triton.testing.do_bench(lambda: classic_scor(x, y, random_indexes))
    ms_triton = triton.testing.do_bench(lambda: scor(x, y, random_indexes))

    print(f"PyTorch Execution Time: {ms_torch:.4f} ms")
    print(f"Triton Execution Time:  {ms_triton:.4f} ms")

    print("\n" + "=" * 40)
    if ms_triton < ms_torch:
        print(f"🏆 Triton is {ms_torch / ms_triton:.2f}x FASTER than PyTorch!")
    else:
        print(f"🔹 PyTorch is {ms_triton / ms_torch:.2f}x FASTER than Triton.")
    print("=" * 40)

if __name__ == "__main__":
    test_scor()