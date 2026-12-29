import torch
import triton
import triton.language as tl
@triton.jit
def rms_kernel(X,W,Y,N:tl.constexpr,EPS:tl.constexpr,BLOCK_SIZE:tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0,BLOCK_SIZE)
    offset = row * N + cols
    mask = cols < N
    x = tl.load(X+offset,mask = mask,other = 0).to(tl.float32)
    w = tl.load(W+cols,mask = mask,other = 0)
    mean_square = tl.sum(x * x,axis = 0) / N
    normalized = x *  tl.rsqrt(mean_square + EPS)
    y = w * normalized.to(tl.float16)
    tl.store(Y + offset,y,mask = mask)
def triton_rmsnorm(x,weight,eps):
    assert weight.device == x.device
    assert weight.ndim == 1
    assert weight.shape[0] == x.shape[-1]
    assert x.is_cuda
    assert x.is_contiguous()
    assert weight.is_contiguous()
    assert x.dtype == torch.float16
    assert weight.dtype == torch.float16
    original_shape = x.shape
    x = x.reshape(-1,x.shape[-1])
    M,N = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    rms_kernel[(M,)](x,weight,y,N,eps,BLOCK_SIZE = BLOCK_SIZE)
    return y.reshape(original_shape)
