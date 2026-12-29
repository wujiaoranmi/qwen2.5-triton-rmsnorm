import torch
x = torch.full(
    (1, 896),
    300.0,
    device="cuda",
    dtype=torch.float16,
)
eps = 1e-6
square_fp16 = x * x
square_fp32 = x.float() * x.float()
print("FP16 square:", square_fp16[0, 0].item())
print("FP32 square:", square_fp32[0, 0].item())
mean_fp16 = square_fp16.mean(dim=-1, keepdim=True)
mean_fp32 = square_fp32.mean(dim=-1, keepdim=True)
y_fp16 = x * torch.rsqrt(mean_fp16 + eps)
y_fp32 = x.float() * torch.rsqrt(mean_fp32 + eps)
print("FP16 output:", y_fp16[0, 0].item())
print("FP32 output:", y_fp32[0, 0].item())
print("FP16 output finite:", torch.isfinite(y_fp16).all().item())
