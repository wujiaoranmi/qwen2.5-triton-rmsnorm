import torch
import triton
import csv
from statistics import median
from pathlib import Path
from reference import residual_add_rmsnorm
from triton_rmsnorm import triton_rmsnorm
from fused_rmsnorm import fused_rmsnorm
M_LIST = [1, 8, 32, 128, 512, 1024, 2048, 4096]
N = 896
EPS = 1e-6
WARMUP = 50
ITERS = 500
REPEATS = 7
OUT = Path("artifacts/day7")
OUT.mkdir(parents=True, exist_ok=True)
def pytorch_impl(r,a,weight,eps):
    return residual_add_rmsnorm(r,a,weight,eps)
def triton_impl(r,a,weight,eps):
    s = r + a
    return s,triton_rmsnorm(s,weight,eps)
def fused_impl(r,a,weight,eps):
    return fused_rmsnorm(r,a,weight,eps)
@torch.inference_mode()
def benchmark(fn,r,a,weight,eps):
    for _ in range(WARMUP):
        fn(r,a,weight,eps)
    torch.cuda.synchronize()
    times = []
    for _ in range(REPEATS):
        start = torch.cuda.Event(enable_timing = True)
        end = torch.cuda.Event(enable_timing = True)
        start.record()
        for _ in range(ITERS):
            fn(r,a,weight,eps)
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end)
        avg_us = elapsed * 1000 / ITERS
        times.append(avg_us)
    return median(times),times
def effective_bandwidth(M,N,time_us,fused):
    if fused:
        total_bytes = 5 * M * N * 2
    else:
        total_bytes = 6 * M * N * 2
    return total_bytes / (time_us * 1000) #GB/s
@torch.inference_mode()
def main():
    torch.manual_seed(42)
    print("GPU:",torch.cuda.get_device_name(0))
    print("Pytorch:",torch.__version__)
    print("Triton:",triton.__version__)
    raw_data = []
    summary_data = []
    for M in M_LIST:
        r = torch.randn((M,N),device = "cuda",dtype = torch.float16)
        a = torch.randn((M,N),device = "cuda",dtype = torch.float16)
        weight = torch.randn((N,),device = "cuda",dtype = torch.float16)
        assert r.dtype == a.dtype == weight.dtype == torch.float16
        s1, y1 = pytorch_impl(r, a, weight, EPS)
        s2, y2 = triton_impl(r, a, weight, EPS)
        s3, y3 = fused_impl(r, a, weight, EPS)
        torch.testing.assert_close(s2, s1, atol=0, rtol=0)
        torch.testing.assert_close(s3, s1, atol=0, rtol=0)
        torch.testing.assert_close(y2, y1, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(y3, y1, atol=1e-3, rtol=1e-3)
        t1,times1 = benchmark(pytorch_impl,r,a,weight,EPS)
        t2,times2 = benchmark(triton_impl,r,a,weight,EPS)
        t3,times3 = benchmark(fused_impl,r,a,weight,EPS)
        reduction13 = (t1 - t3) / t1 * 100
        reduction23 = (t2 - t3) / t2 * 100
        bw2 = effective_bandwidth(M,N,t2,False)
        bw3 = effective_bandwidth(M,N,t3,True)
        speedup12 = t1/t2
        speedup23 = t2/t3
        speedup13 = t1/t3
        print(f"\nnumber of token:{M}")
        print(f"PyTorch: {t1:.3f} us")
        print(f"Triton:  {t2:.3f} us")
        print(f"Fused:   {t3:.3f} us")
        print(f"Speedup12: {speedup12:.3f}x")
        print(f"Speedup23: {speedup23:.3f}x")
        print(f"Speedup13: {speedup13:.3f}x")
        print(f"Reduction13: {reduction13:.2f}%")
        print(f"Reduction23: {reduction23:.2f}%")
        print(f"Triton BW: {bw2:.3f} GB/s")
        print(f"Fused BW:  {bw3:.3f} GB/s")
        for name,values in [
            ("pytorch",times1),
            ("triton",times2),
            ("fused",times3),
        ]:
            for run,value in enumerate(values,start = 1):
                raw_data.append([M,N,name,run,value])
        summary_data.append([
            M, N,
            t1, t2, t3,
            speedup12, speedup23, speedup13,
            reduction13, reduction23,
            bw2, bw3
        ])
    with open(OUT / "raw.csv","w",newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["M","N","implementation","run","time_us"])
        writer.writerows(raw_data)
    with open(OUT / "summary.csv","w",newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["M","N","pytorch_us","triton_us","fused_us","speedup12","speedup23","speedup13","reduction13_pct","reduction23_pct","bandwidth2_GB/s","bandwidth3_GB/s"])
        writer.writerows(summary_data)
if __name__ == "__main__":
    main()
