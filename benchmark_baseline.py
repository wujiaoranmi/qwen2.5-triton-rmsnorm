import torch
from transformers import AutoModelForCausalLM
import transformers
from statistics import median
import time
from pathlib import Path
from torch.profiler import ProfilerActivity,profile,record_function
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = Path("artifacts/day3")
DECODE_STEPS = 32
REPEATS = 5
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype = torch.float16,
    local_files_only = True
).to("cuda").eval()
generator = torch.Generator().manual_seed(42)
tokens = torch.randint(100,10000,(1,512),generator = generator).to("cuda")
def forward_step(input_ids,cache = None):
    return model(
        input_ids,
        use_cache = True,
        past_key_values = cache,
        logits_to_keep = 1
    )
def next_token(output):
    return output.logits[:,-1,:].argmax(dim = -1,keepdim = True)
@torch.inference_mode()
def measure_once(prompt):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = forward_step(prompt)
    token = next_token(output)
    torch.cuda.synchronize()
    after_prefill = time.perf_counter()
    for _ in range(DECODE_STEPS):
        output = forward_step(token,cache = output.past_key_values)
        token = next_token(output)
    torch.cuda.synchronize()
    end = time.perf_counter()
    prefill_ms = (after_prefill - start) * 1000
    decode_ms_per_step = (end - after_prefill) * 1000 / DECODE_STEPS
    return prefill_ms,decode_ms_per_step
@torch.inference_mode()
def capture_trace(prompt):
    norm = model.model.layers[0].post_attention_layernorm
    original_forward = norm.forward
    def labeled_forward(x):
        with record_function("layer0/post_attention_rmsnorm"):
            return original_forward(x)
    norm.forward = labeled_forward
    try:
        with profile(
            activities = [ProfilerActivity.CPU,ProfilerActivity.CUDA],
            record_shapes = True
        ) as prof:
            with record_function("prefill_128"):
                output = forward_step(prompt)
                token = next_token(output)
            with record_function("decode_one_step"):
                forward_step(token,output.past_key_values)
            torch.cuda.synchronize()
    finally:
        norm.forward = original_forward
    prof.export_chrome_trace(str(OUT / "trace.json"))
    print(prof.key_averages().table(sort_by = "self_cuda_time_total",row_limit = 12))
    for evt in prof.key_averages():
        if evt.key == "layer0/post_attention_rmsnorm":
            print(
                evt.key,
                "次数:", evt.count,
                "| CPU 总时间(us):", evt.cpu_time_total,
                "| GPU 总时间(us):", evt.device_time_total,
            )
OUT.mkdir(parents=True,exist_ok=True)
print("GPU:",torch.cuda.get_device_name(0))
print("Pytorch:",torch.__version__,"Transformers:",transformers.__version__)
print("Attention backend:",model.config._attn_implementation)
with (OUT / "baseline.csv").open("w",encoding = "utf-8") as file:
    file.write("prompt_tokens,run,prefill_ms,decode_ms_per_step\n")
    for length in (128,512):
        prompt = tokens[:,:length]
        for _ in range(2):
            measure_once(prompt)
        prefill_times = []
        decode_times = []
        for run in range(1,REPEATS + 1):
            p_ms,d_ms = measure_once(prompt)
            prefill_times.append(p_ms)
            decode_times.append(d_ms)
            file.write(f"{length},{run},{p_ms:.4f},{d_ms:.4f}\n")
        print(
            f"输入 {length} tokens |"
            f"prefill中位数 {median(prefill_times):.3f} ms |"
            f"decode中位数 {median(decode_times):.3f} ms/步"
        )
capture_trace(tokens[:,:128])   
