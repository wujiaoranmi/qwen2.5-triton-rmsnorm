import torch
def residual_add_rmsnorm(r,a,weight,eps):
    s = r + a
    s_fp32 = s.float()
    mean_square = s_fp32.pow(2).mean(-1,keepdim = True)
    normalized = s_fp32 * torch.rsqrt(mean_square + eps)
    y = weight * normalized.to(s.dtype)
    return s,y
def residual_add_rmsnorm_fp64(r, a, weight, eps):
    s = r + a
    x = s.to(torch.float64)
    mean_square = (x * x).mean(dim=-1,keepdim=True)
    normalized = x * torch.rsqrt(mean_square + eps)
    y = weight * normalized.to(s.dtype)
    return s, y
