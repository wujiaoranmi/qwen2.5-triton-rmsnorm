import torch
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id,local_files_only = True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    local_files_only = True,
    torch_dtype = torch.float16,
).to("cuda").eval()
layer = model.model.layers[0]
norm = layer.post_attention_layernorm
output_dir = Path("artifacts")
captured = {}
def capture_input(name):
    def hook(module,args):
        captured[name] = args[0].detach().cpu()
    return hook
def capture_output(name):
    def hook(module,args,output):
        tensor =  output[0] if isinstance(output,tuple) else output
        captured[name] = tensor.detach().cpu()
    return hook
handles = [
    layer.input_layernorm.register_forward_pre_hook(capture_input("r")),
    layer.self_attn.register_forward_hook(capture_output("a")),
    norm.register_forward_pre_hook(capture_input("s_ref")),
    norm.register_forward_hook(capture_output("y_ref"))
]
def check_and_save(stage,input_ids):
    expected_shape = (*input_ids.shape,model.config.hidden_size)
    print(f"\n[{stage}]")
    for name in ("r","a","s_ref","y_ref"):
        tensor = captured[name]
        print(f"{name:5s} shape={tuple(tensor.shape)} dtype={tensor.dtype}")
        assert tuple(tensor.shape) == expected_shape,f"{name}形状不匹配"
    residual_sum = captured["r"] + captured["a"]
    max_error = (residual_sum.float() - captured["s_ref"].float()).abs().max().item()
    print(f"r+a和s_ref的最大绝对误差:{max_error}")
    torch.testing.assert_close(residual_sum,captured["s_ref"],rtol=0,atol=0)
    path = output_dir / f"layer0_{stage}.pt"
    torch.save(
        {
            **captured,
            "weight":norm.weight.detach().cpu(),
            "eps":norm.variance_epsilon,
        },
        path,
    )
    print(f"已保存:{path}")
    captured.clear()
input_ids = tokenizer(
    "请用一句话解释什么是kvcache",
    return_tensors = "pt"
).input_ids.to("cuda")
try:
    with torch.inference_mode():
        prefill = model(input_ids,use_cache = True)
        check_and_save("prefill",input_ids)
        next_id = prefill.logits[:,-1,:].argmax(-1,keepdim = True)
        model(
            next_id,
            past_key_values = prefill.past_key_values,
            use_cache = True
        )
        check_and_save("decode",next_id)
finally:
    for handle in handles:
        handle.remove()
    
