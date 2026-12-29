import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype = torch.float16,
).to("cuda").eval()
input_ids = tokenizer(
    "请用一句话解释人工智能",
    return_tensors = "pt"
).input_ids.to("cuda")
with torch.inference_mode():
    prefill = model(input_ids = input_ids,use_cache = True)
    logits = prefill.logits
    next_id = logits[:,-1,:].argmax(-1,keepdim = True)
    decode = model(
        input_ids = next_id,
        past_key_values = prefill.past_key_values,
        use_cache = True
    )
assert decode.logits.shape[:2] == (1,1)
print("prefill输入形状：",tuple(input_ids.shape))
print("decode输入形状：",tuple(next_id.shape))
print("模型所在设备：",next(model.parameters()).device)
print("模型已完成prefill和带kv cache的单步decode")