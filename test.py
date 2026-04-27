import torch
import torch.nn.functional as F
import triton
import numpy as np

# Import your custom cross entropy wrapper here
# Assuming you placed it in src/wrapper/ewise.py
from src.wrapper.ewise import cross_entropy


def test_cross_entropy():
    # Set seed for reproducibility
    torch.manual_seed(42)

    # Define dimensions (LLM Scale)
    B = 4096  # Batch size
    C = 32000  # Number of classes (Vocabulary size)

    print(f"Testing Cross Entropy with Batch Size (B)={B}, Classes (C)={C}")

    # Create random logits and random target indices on the GPU
    # Multiply by 5 to give the logits a realistic pre-softmax spread
    x = torch.randn(B, C, device="cuda", dtype=torch.float32) * 5.0
    y = torch.randint(0, C, (B,), device="cuda", dtype=torch.int64)

    # ==========================================
    # 1. CORRECTNESS TEST
    # ==========================================
    print("\n--- Correctness Test ---")

    # PyTorch native cross entropy (Unreduced to match Triton's [B] output)
    torch_loss = F.cross_entropy(x, y, reduction="mean")

    # Custom Triton cross entropy
    triton_loss = cross_entropy(x, y)

    # Calculate the maximum absolute difference
    max_error = torch.max(torch.abs(torch_loss - triton_loss)).item()
    print(f"Max absolute error between Torch and Triton: {max_error:.6f}")

    # Check if the error is within acceptable floating point tolerance
    # (CE involves exp() and log(), so small floating point drifts are normal)
    if max_error < 1e-4:
        print("✅ Correctness Test Passed!")
    else:
        print("❌ Correctness Test Failed! Max error is too high.")

    # ==========================================
    # 2. SPEED BENCHMARK
    # ==========================================
    print("\n--- Speed Benchmark ---")

    # We use triton.testing.do_bench to handle warmup and synchronization automatically

    ms_torch = triton.testing.do_bench(
        lambda: F.cross_entropy(x, y, reduction='mean'),
        warmup=20,
        rep=100
    )

    ms_triton = triton.testing.do_bench(
        lambda: cross_entropy(x, y),
        warmup=20,
        rep=100
    )

    print(f"PyTorch Execution Time: {ms_torch:.4f} ms")
    print(f"Triton Execution Time:  {ms_triton:.4f} ms")

    print("\n" + "=" * 40)
    if ms_triton < ms_torch:
        print(f"🏆 Triton is {ms_torch / ms_triton:.2f}x FASTER than PyTorch!")
    else:
        print(f"🔹 PyTorch is {ms_triton / ms_torch:.2f}x FASTER than Triton.")
    print("=" * 40)


if __name__ == "__main__":
    test_cross_entropy()