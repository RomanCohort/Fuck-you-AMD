"""
gfx1151 ROCm BUG - Minimal Reproduction Script

Purpose: Submit to AMD to verify gfx1151 (RDNA 3.5 / Radeon 8060S)
with ROCm 7.1 has non-deterministic memory corruption bugs.

Environment:
    - Windows 11 + AMD Radeon 8060S (gfx1151)
    - ROCm 7.1
    - PyTorch nightly (torch==2.12.0a0+rocm7.13.0a20260313)
    - Or any torch 2.12+ ROCm 7.1+ version

Usage:
    python reproduce_gfx1151_bug.py

Expected output (correct):
    [BUG 1] OK: max(dim)={normal value < 100}
    [BUG 2] OK: max()={normal value < 100}

Actual output (with BUG):
    [BUG 1] CORRUPTED: max(dim)=996483895066095708327351713236254720
    [BUG 2] CORRUPTED: max()=~10^50 garbage
"""

import sys
import warnings

warnings.filterwarnings("ignore")

print("=" * 60)
print("gfx1151 ROCm Bug Reproduction Script")
print("=" * 60)

# Environment info
try:
    import torch

    print("\nPyTorch version: " + torch.__version__)
    print("ROCm version:    " + str(torch.version.hip))
    print("Device name:     " + torch.cuda.get_device_name(0))
    gcn_arch = torch.cuda.get_device_properties(0).gcnArchName
    print("gcnArchName:     " + str(gcn_arch))

    is_gfx1151 = gcn_arch is not None and "gfx1151" in gcn_arch.lower()
    if not is_gfx1151:
        print("\n[WARN] Current device is " + str(gcn_arch) + ", not gfx1151.")
        print("       Run on RDNA 3.5 (gfx1151) device.")
        sys.exit(0)

    print("\n[OK] gfx1151 device confirmed, starting tests...\n")
except ImportError as e:
    print("ERROR: torch not available: " + str(e))
    sys.exit(1)


def test_reduction_bug():
    """
    BUG 1: .sum(dim) / .max(dim) / .min(dim) / .mean(dim)
    return non-deterministic garbage values (~10^50).

    Test: max(dim) on [4, 251, 5] float32 tensor
    Expected: value < 100
    Actual (with BUG): ~10^50 garbage
    """
    print("=" * 60)
    print("BUG 1: Reduction operations return corrupted values")
    print("=" * 60)
    print("Shape: [4, 251, 5], dtype=torch.float32, device=cuda")
    print()

    B, L, C = 4, 251, 5
    n_trials = 30
    corrupted = 0

    for i in range(n_trials):
        x = torch.randn(B, L, C, device="cuda")

        val_max, idx_max = x.max(dim=-1)
        max_val = val_max.max().item()

        val_sum = x.sum(dim=-1)
        sum_max = val_sum.max().item()

        val_min, idx_min = x.min(dim=-1)
        min_val = val_min.min().item()

        val_mean = x.mean(dim=-1)
        mean_val = val_mean.mean().item()

        if abs(max_val) > 100 or abs(sum_max) > 100 or abs(min_val) > 100 or abs(mean_val) > 100:
            corrupted += 1
            print("  [{:2d}] CORRUPTED: max(dim)={:.4e}, sum={:.4e}, min={:.4e}, mean={:.4e}".format(
                i, max_val, sum_max, min_val, mean_val))
        else:
            print("  [{:2d}] OK: max={:.4f}, sum={:.2f}, min={:.4f}, mean={:.4f}".format(
                i, max_val, sum_max, min_val, mean_val))

    print()
    print("  Corrupted: {}/{} ({:.0f}%)".format(corrupted, n_trials, 100 * corrupted / n_trials))
    print("  GPU: " + torch.cuda.get_device_name(0))
    print("  ROCm: " + str(torch.version.hip))
    print()
    return corrupted


def test_scalar_ops():
    """
    BUG 2: Scalar operations (.sum() / .max() without dim) also affected.

    Test: .max() on [4, 251, 128] float32 tensor
    """
    print("=" * 60)
    print("BUG 2: Scalar reduction also affected")
    print("=" * 60)
    print("Shape: [4, 251, 128], dtype=torch.float32, device=cuda")
    print()

    B, L, D = 4, 251, 128
    n_trials = 20
    corrupted = 0

    for i in range(n_trials):
        x = torch.randn(B, L, D, device="cuda")

        max_val = x.max().item()
        mean_val = x.mean().item()
        sum_val = x.sum().item()

        if abs(max_val) > 100 or abs(mean_val) > 100:
            corrupted += 1
            print("  [{:2d}] CORRUPTED: max()={:.4e}, mean()={:.4e}, sum()={:.4e}".format(
                i, max_val, mean_val, sum_val))
        else:
            print("  [{:2d}] OK: max()={:.4f}, mean()={:.4f}".format(i, max_val, mean_val))

    print()
    print("  Corrupted: {}/{} ({:.0f}%)".format(corrupted, n_trials, 100 * corrupted / n_trials))
    print()
    return corrupted


def test_backward_bug():
    """
    BUG 3: backward() via AddmmBackward0 produces NaN gradients.

    PyTorch autograd engine calls native ROCm reduction kernels
    directly in backward pass, bypassing Python-level patches.

    Test: nn.Linear chain + MSE loss backward
    """
    print("=" * 60)
    print("BUG 3: Backward produces NaN via AddmmBackward0")
    print("=" * 60)
    print("A chain of 3 nn.Linear layers with MSE loss")
    print()

    n_trials = 20
    nan_count = 0

    for i in range(n_trials):
        torch.manual_seed(42 + i)

        x = torch.randn(4, 100, 64, device="cuda")
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
        ).cuda()

        out = model(x)
        target = torch.randn_like(out)
        loss = torch.nn.functional.mse_loss(out, target)

        loss.backward()

        grad_nan = any(
            p.grad is not None and p.grad.isnan().any()
            for _, p in model.named_parameters()
        )
        grad_inf = any(
            p.grad is not None and p.grad.isinf().any()
            for _, p in model.named_parameters()
        )

        if grad_nan or grad_inf:
            nan_count += 1
            issues = []
            if grad_nan:
                issues.append("grad_nan")
            if grad_inf:
                issues.append("grad_inf")
            print("  [{:2d}] CORRUPTED: {}, loss={:.4e}".format(i, ", ".join(issues), loss.item()))
        else:
            grad_max = max(p.grad.max().item() for _, p in model.named_parameters())
            print("  [{:2d}] OK: loss={:.4f}, grad_max={:.4e}".format(i, loss.item(), grad_max))

    print()
    print("  Corrupted: {}/{} ({:.0f}%)".format(nan_count, n_trials, 100 * nan_count / n_trials))
    print()
    return nan_count


if __name__ == "__main__":
    bug1 = test_reduction_bug()
    bug2 = test_scalar_ops()
    bug3 = test_backward_bug()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("  BUG 1 (reduction dim):    {}/30 corrupted".format(bug1))
    print("  BUG 2 (scalar reduction): {}/20 corrupted".format(bug2))
    print("  BUG 3 (backward NaN):     {}/20 corrupted".format(bug3))
    print()
    if bug1 > 0 or bug2 > 0 or bug3 > 0:
        print("  [BUG] gfx1151 ROCm has non-deterministic memory corruption")
        print("  Recommend submitting to AMD for fix or workaround")
    else:
        print("  [OK] No bug reproduced, may be fixed or architecture not affected")
    print()
    print("=" * 60)
