import pytest
import torch
from reference import residual_add_rmsnorm
@pytest.mark.parametrize("stage",["prefill","decode"])
def test_reference(stage):
    sample = torch.load(
        f"artifacts/layer0_{stage}.pt",
        map_location="cuda",
        weights_only=True
    )
    s,y = residual_add_rmsnorm(sample["r"],sample["a"],sample["weight"],sample["eps"])
    s_error = (s.float() - sample["s_ref"].float()).abs()
    y_error = (y.float() - sample["y_ref"].float()).abs()
    print(
        f"{stage}:s_max = {s_error.max().item():.8g}, "
        f"y_max = {y_error.max().item():.8g}, "
        f"y_mean = {y_error.mean().item():.8g}"
    )
    torch.testing.assert_close(s,sample["s_ref"],atol = 0, rtol = 0)
    torch.testing.assert_close(y,sample["y_ref"],atol = 0, rtol = 0)
    
