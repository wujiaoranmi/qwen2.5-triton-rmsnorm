import torch
import triton
import triton.language as tl
@triton.jit
def fused_rmsnorm_kernel(R,A,W,S,Y,N:tl.constexpr,EPS:tl.constexpr,BLOCK_SIZE:tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0,BLOCK_SIZE)
    offset = row * N + cols
    mask = cols < N
    r = tl.load(R + offset,mask = mask,other = 0)
    a = tl.load(A + offset,mask = mask,other = 0)
    w = tl.load(W + cols,mask = mask,other = 0)
    s = r + a
    tl.store(S + offset,s,mask = mask)
    s = s.to(tl.float32)
    mean_square = tl.sum(s * s,axis = 0) / N
    normalized = s * tl.rsqrt(mean_square + EPS)
    y = w * normalized.to(tl.float16)
    tl.store(Y + offset,y,mask = mask)
def fused_rmsnorm(r,a,weight,eps):
    assert weight.ndim == 1
    assert weight.shape[0] == r.shape[-1]
    assert r.shape == a.shape
    assert r.is_cuda
    assert r.device == a.device == weight.device
    assert r.is_contiguous()
    assert a.is_contiguous()
    assert weight.is_contiguous()
    assert r.dtype == torch.float16
    assert a.dtype == torch.float16
    assert weight.dtype == torch.float16
    original_shape = r.shape
    r = r.reshape(-1,r.shape[-1])
    a = a.reshape(-1,a.shape[-1])
    M,N = r.shape
    s = torch.empty_like(r)
    y = torch.empty_like(r)
    BLOCK_SIZE = triton.next_power_of_2(N)
    fused_rmsnorm_kernel[(M,)](r,a,weight,s,y,N,eps,BLOCK_SIZE = BLOCK_SIZE)
    return s.reshape(original_shape),y.reshape(original_shape)
    
