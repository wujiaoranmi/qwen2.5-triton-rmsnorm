import pytest
import torch
from triton_rmsnorm import triton_rmsnorm
@pytest.mark.parametrize("stage", ["prefill", "decode"])
def test_real_data(stage):
    sample = torch.load(
        f"artifacts/layer0_{stage}.pt",
        map_location="cuda",
        weights_only=True,
    )
    x = sample["s_ref"]
    weight = sample["weight"]
    eps = sample["eps"]
    y_ref = sample["y_ref"]
    y = triton_rmsnorm(x, weight, eps)
    error = (y.float() - y_ref.float()).abs()
    print(f"\n阶段: {stage}")
    print(f"输入形状: {x.shape}")
    print(f"最大绝对误差: {error.max().item()}")
    print(f"平均绝对误差: {error.mean().item()}")
    assert torch.isfinite(y).all()
    torch.testing.assert_close(
        y,
        y_ref,
        rtol=1e-3,
        atol=1e-3,
    )
@pytest.mark.parametrize("M", [1, 8, 128, 512])
def test_random_data(M):
    torch.manual_seed(42)
    x = torch.randn(
        M, 896,
        device="cuda",
        dtype=torch.float16,
    )
    weight = torch.randn(
        896,
        device="cuda",
        dtype=torch.float16,
    )
    eps = 1e-6
    x_fp32 = x.float()
    mean_square = x_fp32.square().mean(
        dim=-1, keepdim=True
    )
    normalized = x_fp32 * torch.rsqrt(
        mean_square + eps
    )
    y_ref = weight * normalized.to(x.dtype)
    y = triton_rmsnorm(x, weight, eps)
    error = (y.float() - y_ref.float()).abs()
    print(
        f"\nM={M}, "
        f"max_error={error.max().item()}, "
        f"mean_error={error.mean().item()}"
    )
    assert torch.isfinite(y).all()
    torch.testing.assert_close(
        y,
        y_ref,
        rtol=1e-3,
        atol=1e-3,
    )
