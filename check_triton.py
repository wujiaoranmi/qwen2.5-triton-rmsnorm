import triton
import triton.language as tl
import torch
@triton.jit
def add_kernel(x_ptr,y_ptr,out_ptr,n,BLOCK:tl.constexpr):
	offset = tl.program_id(0) * BLOCK + tl.arange(0,BLOCK)
	mask = offset < n
	x = tl.load(x_ptr + offset,mask=mask,other=0)
	y = tl.load(y_ptr + offset,mask=mask,other=0)
	tl.store(out_ptr + offset,x+y,mask=mask)
n = 1000
block_size = 256
grid = (triton.cdiv(n,block_size),)
x = torch.randn(1000,device = "cuda")
y = torch.randn_like(x)
out = torch.empty_like(x)
add_kernel[grid](x,y,out,n,BLOCK=block_size)
torch.testing.assert_close(out,x+y)
print("triton高效可用")
