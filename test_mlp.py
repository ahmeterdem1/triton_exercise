import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import time
import numpy as np

# Import your custom layers
from src.nn import ReluLayer, LinearLayer

# --- 1. CONFIGURATION ---
BATCH_SIZE = 128
HIDDEN_DIM = 1024  # Large enough to give the GPU a real workout
EPOCHS = 5
WARMUP_STEPS = 10

# Enable TF32 for fair comparison with your tf32 kernels
torch.backends.cuda.matmul.allow_tf32 = True


# --- 2. MODEL DEFINITIONS ---
class TorchMLP(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        # PyTorch native layers
        self.fc1 = nn.Linear(784, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class TritonMLP(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        # Your custom Triton layers
        self.layer1 = ReluLayer(in_features=784, out_features=hidden_dim)
        self.layer2 = ReluLayer(in_features=hidden_dim, out_features=hidden_dim)
        self.layer3 = LinearLayer(in_features=hidden_dim, out_features=10)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)


# --- 3. DATASET PREPARATION ---
def get_mnist_on_gpu():
    print("Loading MNIST dataset into GPU VRAM...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    # Flatten the 28x28 images to 784 and push entire dataset to CUDA
    X_train = train_dataset.data.view(-1, 784).float().cuda() / 255.0
    Y_train = train_dataset.targets.cuda()

    X_test = test_dataset.data.view(-1, 784).float().cuda() / 255.0
    Y_test = test_dataset.targets.cuda()

    return X_train, Y_train, X_test, Y_test


# --- 4. ACCURACY EVALUATION ---
def evaluate_accuracy(model, X_test, Y_test):
    model.eval()
    correct = 0
    total = Y_test.size(0)

    with torch.no_grad():
        for i in range(0, total, BATCH_SIZE):
            batch_x = X_test[i:i + BATCH_SIZE]
            batch_y = Y_test[i:i + BATCH_SIZE]
            outputs = model(batch_x)

            # Get the index of the max log-probability
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == batch_y).sum().item()

    return (correct / total) * 100.0


# --- 5. BENCHMARKING LOGIC ---
def benchmark_model(model, X_train, Y_train, X_test, Y_test, model_name="Torch"):
    criterion = nn.CrossEntropyLoss()
    # Using SGD as it's computationally lightweight
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    num_samples = X_train.size(0)

    # --- WARMUP ---
    print(f"\nWarming up {model_name} (Compiling Triton kernels if applicable)...")
    model.train()
    for i in range(WARMUP_STEPS):
        idx = i * BATCH_SIZE
        batch_x, batch_y = X_train[idx:idx + BATCH_SIZE], Y_train[idx:idx + BATCH_SIZE]
        optimizer.zero_grad()
        loss = criterion(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()

    # --- TRAINING BENCHMARK ---
    print(f"Benchmarking {model_name} Training ({EPOCHS} epochs)...")
    train_times = []

    for epoch in range(EPOCHS):
        torch.cuda.synchronize()
        start_time = time.perf_counter()

        model.train()
        for i in range(0, num_samples, BATCH_SIZE):
            batch_x = X_train[i:i + BATCH_SIZE]
            batch_y = Y_train[i:i + BATCH_SIZE]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        torch.cuda.synchronize()
        end_time = time.perf_counter()
        train_times.append(end_time - start_time)

    avg_train_time = np.mean(train_times)
    print(f"[{model_name}] Avg Training Time per Epoch: {avg_train_time:.4f} seconds")

    # --- CALCULATE FINAL ACCURACY ---
    final_accuracy = evaluate_accuracy(model, X_test, Y_test)
    print(f"[{model_name}] Final Test Accuracy: {final_accuracy:.2f}%")

    # --- INFERENCE BENCHMARK ---
    print(f"Benchmarking {model_name} Inference Speed...")
    model.eval()
    num_test_samples = X_test.size(0)
    inference_times = []

    with torch.no_grad():
        for _ in range(EPOCHS):
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            for i in range(0, num_test_samples, BATCH_SIZE):
                batch_x = X_test[i:i + BATCH_SIZE]
                outputs = model(batch_x)

            torch.cuda.synchronize()
            end_time = time.perf_counter()
            inference_times.append(end_time - start_time)

    avg_inf_time = np.mean(inference_times)
    print(f"[{model_name}] Avg Inference Time (Full Test Set): {avg_inf_time:.5f} seconds")

    return avg_train_time, avg_inf_time, final_accuracy


# --- 6. EXECUTION ---
if __name__ == "__main__":
    X_train, Y_train, X_test, Y_test = get_mnist_on_gpu()

    # Initialize models and move to GPU
    torch_model = TorchMLP(HIDDEN_DIM).cuda()
    triton_model = TritonMLP(HIDDEN_DIM).cuda()

    # Run PyTorch
    torch_train, torch_inf, torch_acc = benchmark_model(torch_model, X_train, Y_train, X_test, Y_test,
                                                        model_name="PyTorch Native")

    # Run Triton
    triton_train, triton_inf, triton_acc = benchmark_model(triton_model, X_train, Y_train, X_test, Y_test,
                                                           model_name="Custom Triton")

    # --- RESULTS ---
    print("\n" + "=" * 40)
    print("🚀 FINAL METRICS COMPARISON")
    print("=" * 40)

    print(f"Model Accuracies:")
    print(f"  PyTorch Accuracy: {torch_acc:.2f}%")
    print(f"  Triton Accuracy:  {triton_acc:.2f}%")
    if abs(torch_acc - triton_acc) > 5.0:
        print("  ⚠️ WARNING: Accuracies are vastly different. Check your backward pass logic!")

    print(f"\nTraining Speed (Faster is better):")
    if triton_train < torch_train:
        print(f"🏆 Triton is {torch_train / triton_train:.2f}x FASTER than PyTorch!")
    else:
        print(f"🔹 PyTorch is {triton_train / torch_train:.2f}x FASTER than Triton.")

    print(f"\nInference Speed (Faster is better):")
    if triton_inf < torch_inf:
        print(f"🏆 Triton is {torch_inf / triton_inf:.2f}x FASTER than PyTorch!")
    else:
        print(f"🔹 PyTorch is {triton_inf / torch_inf:.2f}x FASTER than Triton.")
    print("=" * 40)
