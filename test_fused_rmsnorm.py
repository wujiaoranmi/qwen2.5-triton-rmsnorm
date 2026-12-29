import torch
import pytest
from reference import residual_add_rmsnorm
from fused_rmsnorm import fused_rmsnorm
@pytest.mark.parametrize("stage",["prefill","decode"])
def test_real_data(stage):
    sample = torch.load(
        f"artifacts/layer0_{stage}.pt",
        map_location = "cuda",
        weights_only = True
    )
    r = sample["r"]
    a = sample["a"]
    weight = sample["weight"]
    eps = sample["eps"]
    s_ref = sample["s_ref"]
    y_ref = sample["y_ref"]
    s,y = fused_rmsnorm(r,a,weight,eps)
    print(f"\nstage:{stage}")
    print(f"s_max_error:{(s.float()-s_ref.float()).abs().max().item()}")
    print(f"y_max_error:{(y.float()-y_ref.float()).abs().max().item()}")
    assert torch.isfinite(s).all()
    torch.testing.assert_close(
        s,
        s_ref,
        atol = 0,
        rtol = 0
    )
    assert torch.isfinite(y).all()
    torch.testing.assert_close(
        y,
        y_ref,
        atol = 1e-3,
        rtol = 1e-3
    )
@pytest.mark.parametrize("M",[1,8,128,512])
def test_random_data(M):
    torch.manual_seed(42)
    r = torch.randn((M,896),device = "cuda",dtype = torch.float16)
    a = torch.randn((M,896),device = "cuda",dtype = torch.float16)
    weight = torch.randn(896,device = "cuda",dtype = torch.float16)
    eps = 1e-6
    s_ref,y_ref = residual_add_rmsnorm(r,a,weight,eps)
    s,y = fused_rmsnorm(r,a,weight,eps)
    y_error = (y.float() - y_ref.float()).abs()
    s_error = (s.float() - s_ref.float()).abs()
    print(f"\nM={M}")
    print(f"\ns_max_error:{s_error.max().item()}")
    print(f"s_mean_error:{s_error.mean().item()}")
    print(f"\ny_max_error:{y_error.max().item()}")
    print(f"y_mean_error:{y_error.mean().item()}")
    assert torch.isfinite(s).all()
    assert torch.isfinite(y).all()
    torch.testing.assert_close(
        s, s_ref, atol=0, rtol=0
    )
    torch.testing.assert_close(
        y, y_ref, atol=1e-3, rtol=1e-3
    )
@pytest.mark.parametrize(
    "r_value,a_value",
    [
        (0.0,0.0),
        (300,300),
        (0.0001,0.0001),
        (100.0,-100.0)
    ]
)
def test_special_data(r_value,a_value):
    r = torch.full((8,896),r_value,device = "cuda",dtype = torch.float16)
    a = torch.full((8,896),a_value,device = "cuda",dtype = torch.float16)
    weight = torch.ones(896,device = "cuda", dtype = torch.float16)
    eps = 1e-6
    s_ref,y_ref = residual_add_rmsnorm(r,a,weight,eps)
    s,y = fused_rmsnorm(r,a,weight,eps)
    assert torch.isfinite(s).all()
    assert torch.isfinite(y).all()
    assert torch.isfinite(s_ref).all()
    assert torch.isfinite(y_ref).all()
    torch.testing.assert_close(
        s,
        s_ref,
        atol = 0,
        rtol = 0
    )
    torch.testing.assert_close(
        y,
        y_ref,
        atol = 1e-3,
        rtol = 1e-3
    )
