import argparse
import csv
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest.mock import patch
import torch
import transformers
import triton
from transformers import AutoModelForCausalLM
from day9_step import measure_once
from fused_model import enable_all_fusion, disable_all_fusion
from fused_rmsnorm import fused_rmsnorm
from triton_rmsnorm import triton_rmsnorm
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path("artifacts/day9")
VERSIONS = ("hf", "unfused", "fused")
LENGTHS = (128, 512)
STEPS = 32
WARMUP = 2
SEED = 42
def unfused(r, a, weight, eps):
    s = r + a
    return s, triton_rmsnorm(s, weight, eps)
def run_version(name, model, ids, steps):
    if name == "hf":
        return measure_once(model, ids, steps)
    operator = {"unfused": unfused, "fused": fused_rmsnorm}[name]
    saved = enable_all_fusion(model)
    try:
        with patch("fused_layer.fused_rmsnorm", new=operator):
            return measure_once(model, ids, steps)
    finally:
        disable_all_fusion(model, saved)
def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def summarize(rows):
    summary = []
    for length in LENGTHS:
        subset = [r for r in rows if r["seq_len"] == length]
        for metric in ("prefill_ms", "decode_ms_step", "total_ms"):
            values = {}
            for name in VERSIONS:
                values[name] = [r[metric] for r in subset if r["version"] == name]
            hf, u, f = [median(values[name]) for name in VERSIONS]
            wins = sum(c < b for b, c in zip(values["unfused"], values["fused"]))
            summary.append(dict(seq_len=length, metric=metric, hf=hf, unfused=u, fused=f,
                                hf_over_fused=hf / f, unfused_over_fused=u / f,
                                fusion_reduction_pct=100 * (1 - f / u),
                                fused_wins_vs_unfused=wins, rounds=len(values["hf"])))
            print(f"{length:3d} {metric:15s} HF={hf:.4f} U={u:.4f} F={f:.4f} "
                  f"HF/F={hf/f:.3f}x U/F={u/f:.3f}x  F 快于 U 的轮次 {wins}/{len(values['hf'])}")
    return summary
def export_traces(model, ids):
    from torch.profiler import ProfilerActivity, profile
    for name in VERSIONS:
        run_version(name, model, ids, 1)  # 让首次编译发生在采集区间外
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True) as prof:
            run_version(name, model, ids, 1)
        path = OUT / f"trace_{name}.json"
        prof.export_chrome_trace(str(path))
        print(f"已保存 {path}，请在时间线中查看 prefill 和 decode 的 GPU 轨道。")
@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true", help="只导出时间线，不改测速 CSV")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("请在能使用 CUDA 的项目虚拟环境里运行。")
    OUT.mkdir(parents=True, exist_ok=True)
    print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__,
          "CUDA", torch.version.cuda, "triton", triton.__version__,
          "transformers", transformers.__version__)
    print("model", MODEL_ID, "dtype=FP16 batch=1 seed=", SEED)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda").eval()
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    prompt = torch.randint(100, 10000, (1, max(LENGTHS)), generator=rng).to("cuda")
    if args.profile:
        export_traces(model, prompt)
        return
    rows = []
    for length in LENGTHS:
        ids = prompt[:, :length].contiguous()
        print(f"\nseq_len={length}，每个版本预热 {WARMUP} 次，Decode {STEPS} 步")
        for _ in range(WARMUP):
            for name in VERSIONS:
                run_version(name, model, ids, STEPS)
        for run,order in enumerate(permutations(VERSIONS),start = 1):
            results = {}
            for name in order:
                results[name] = run_version(name,model,ids,STEPS)
            hf_tokens = results["hf"][2]
            assert hf_tokens.shape == (1,STEPS + 1)
            for position,name in enumerate(order,start = 1):
                prefill_ms,decode_ms_step,predictions = results[name]
                assert predictions.shape == hf_tokens.shape
                same = torch.equal(hf_tokens,predictions)
                total_ms = prefill_ms + decode_ms_step * STEPS
                rows.append(dict(seq_len=length, run=run, position=position, version=name,
                                 prefill_ms=prefill_ms, decode_ms_step=decode_ms_step,
                                 total_ms=total_ms,
                                 same_tokens_as_hf=same))
                if not same:
                    print(f"注意 seq_len={length} run={run} {name} 预测序列与 HF 有差异，请复查。")
            print(f"  第 {run} 轮完成，顺序 {' / '.join(order)}")
    write_csv(OUT / "raw.csv",rows)
    summary = summarize(rows)
    write_csv(OUT / "summary.csv",summary)
    print(f"已写入 {OUT}，共 {len(rows)} 条计时记录。")
    if not all(r["same_tokens_as_hf"] for r in rows):
        print("本次有预测序列差异。保留原始数据，复查精度后再解释性能。")
if __name__ == "__main__":
    main()
       
