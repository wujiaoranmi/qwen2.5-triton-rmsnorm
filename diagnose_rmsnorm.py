"""放在 ~/project，运行 python diagnose_rmsnorm.py 128 或 python diagnose_rmsnorm.py。
每层共用相同输入，主路径只回传 Reference。最后再独立比较三条路径的 logits。
R = PyTorch Reference，U = PyTorch Add + Triton RMSNorm，F = Triton 融合。
这是数值诊断，运行时包含同步和额外计算，不用于计时。
"""
import argparse
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM

from fused_model import enable_all_fusion, disable_all_fusion
from fused_rmsnorm import fused_rmsnorm
from reference import residual_add_rmsnorm,residual_add_rmsnorm_fp64
from triton_rmsnorm import triton_rmsnorm

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ATOL = RTOL = 1e-3  # 沿用 Day 5 对单次算子 y 的筛查标准，仅用于局部对照。


def unfused(r, a, weight, eps):
    s = r + a
    return s, triton_rmsnorm(s, weight, eps)


def count(mask):
    return int(mask.sum().item())


def validate(actual, ref, label):
    if actual.shape != ref.shape or actual.dtype != ref.dtype:
        raise ValueError(f"{label} 形状或类型不同，实际 {actual.shape} {actual.dtype}，"
                         f"参考 {ref.shape} {ref.dtype}")
    if not torch.isfinite(actual).all().item():
        raise ValueError(f"{label} 出现 NaN 或 Inf")


def compare_layer(i, r, a, weight, eps):
    s_r, y_r = residual_add_rmsnorm(r, a, weight, eps)
    s_u, y_u = unfused(r, a, weight, eps)
    s_f, y_f = fused_rmsnorm(r, a, weight, eps)
    s_64, y_64 = residual_add_rmsnorm_fp64(r, a, weight, eps)
    for name, value, ref in (
        ("s_R", s_r, r), ("s_U", s_u, s_r), ("s_F", s_f, s_r),
        ("y_R", y_r, r), ("y_U", y_u, y_r), ("y_F", y_f, y_r)
    ):
        validate(value, ref, f"layer={i} {name}")

    # diff 是逐元素不相等的个数，bad 是超过 Day 5 容差的个数。
    stats = {
        "S_diff": count((s_f != s_r) | (s_u != s_r)),
        "F_U_diff": count(y_f != y_u),
        "U_R_diff": count(y_u != y_r),
        "F_R_diff": count(y_f != y_r),
        "U_bad": count(~torch.isclose(y_u, y_r, atol=ATOL, rtol=RTOL)),
        "F_bad": count(~torch.isclose(y_f, y_r, atol=ATOL, rtol=RTOL)),
    }
    if stats["F_bad"] > 0:
        bad_mask = ~torch.isclose(y_f, y_r, atol=ATOL, rtol=RTOL)
        print("FP64:", y_64[bad_mask].tolist())
        print("PyTorch:", y_r[bad_mask].tolist())
        print("Triton:", y_f[bad_mask].tolist())
    err = (y_f.float() - y_r.float()).abs()
    idx = err.argmax().item()
    print(f"layer={i:02d} " + " ".join(f"{k}={v}" for k, v in stats.items())
          + f" max|F-R|={err.max().item():.8g}")
    if stats["S_diff"]:
        j = ((s_f != s_r) | (s_u != s_r)).int().argmax().item()
        print(f"  残差首个不同位置（展平）{j}，"
              f"R={s_r.flatten()[j].item()} U={s_u.flatten()[j].item()} "
              f"F={s_f.flatten()[j].item()}")
    if stats["F_bad"] or stats["F_U_diff"]:
        print(f"  max|F-R| 位置（展平）{idx}，"
              f"R={y_r.flatten()[idx].item():.8g} U={y_u.flatten()[idx].item():.8g} "
              f"F={y_f.flatten()[idx].item():.8g}")
    # 关键点：用 R 驱动下一层，防止前一层偏差混进这一层。
    return (s_r, y_r), stats


def report_logits(name, actual, ref):
    validate(actual, ref, name)
    diff = actual.float() - ref.float()
    top = int(actual.argmax().item())
    print(f"{name} top1={top} max_abs={diff.abs().max().item():.8g} "
          f"RMSE={diff.square().mean().sqrt().item():.8g} "
          f"exact={torch.equal(actual, ref)}")


def diagnose(model, length, seed):
    torch.manual_seed(seed)
    ids = torch.randint(100, 10000, (1, length), device="cuda", dtype=torch.long)
    layers = model.model.layers
    rows = []

    def run():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1,
                    output_hidden_states=True)
        return out.logits[0, -1].detach().clone()

    def probe(r, a, weight, eps):
        i = len(rows)
        if i >= len(layers):
            raise RuntimeError("融合调用次数超过层数")
        expected = layers[i].post_attention_layernorm.weight
        if weight is not expected and not torch.equal(weight, expected):
            raise RuntimeError(f"第 {i+1} 次调用的权重与预期层不匹配，请核对传参与层顺序")
        result, stats = compare_layer(i, r, a, weight, eps)
        rows.append(stats)
        return result

    print(f"\nseq_len={length} seed={seed}，layer 从 0 开始")
    original = run()
    saved = enable_all_fusion(model)
    try:
        with patch("fused_layer.fused_rmsnorm", new=probe):
            reference = run()
        if len(rows) != len(layers):
            raise RuntimeError(f"只记录了 {len(rows)} 次调用，预期 {len(layers)} 次")
        with patch("fused_layer.fused_rmsnorm", new=unfused):
            separate = run()
        fused = run()
    finally:
        disable_all_fusion(model, saved)

    totals = {k: sum(row[k] for row in rows) for k in rows[0]}
    print(f"SUMMARY seq_len={length} layers={len(rows)} "
          + " ".join(f"{k}={v}" for k, v in totals.items()))
    for key in ("S_diff", "F_U_diff", "U_R_diff", "F_R_diff", "U_bad", "F_bad"):
        first = next((i for i, row in enumerate(rows) if row[key]), None)
        if first is not None:
            print(f"  {key} 首次出现于 layer={first}")
    validate(original, original, "原始 logits")
    print(f"原始模型 top1={original.argmax().item()}")
    report_logits("R vs 原始", reference, original)
    report_logits("U vs 原始", separate, original)
    report_logits("F vs 原始", fused, original)
    report_logits("F vs U", fused, separate)

    if not torch.equal(reference, original):
        print("先复核 Reference、模型接入和前向可重复性，本次对照未复现原始 logits。")
    if totals["S_diff"]:
        print("残差有差异，先对照 s_R、s_U、s_F 的加法、索引和舍入位置。")
    if totals["F_bad"] or totals["U_bad"]:
        print("存在超出第 5 天算子容差的元素，请定位首次超差的层。")
    if totals["F_U_diff"]:
        print("同输入下两个 Triton 实现有不同，请核对归约、类型转换及乘权重顺序。")
    elif not totals["S_diff"] and torch.equal(fused, separate):
        print("给定样本中，融合与未融合 Triton 的局部结果及末位 logits 均一致。")
    elif not totals["S_diff"]:
        print("参考输入上的局部结果相同，完整路径的 logits 却有差异，请检查运行可重复性和实际输入。")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", nargs="*", type=int, default=[8, 128, 512])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if any(n < 1 for n in args.lengths):
        parser.error("输入长度应为正整数")
    if not torch.cuda.is_available():
        raise SystemExit("需要在安装了项目依赖、可访问 CUDA 的环境中运行。")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda").eval()
    for length in args.lengths:
        diagnose(model, length, args.seed)


if __name__ == "__main__":
    main()
