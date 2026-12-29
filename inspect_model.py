import torch
from transformers import AutoModelForCausalLM
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype = torch.float16,
    local_files_only = True,
).to("cuda").eval()
print("模型层数:", len(model.model.layers))
print("Hidden Size:",model.config.hidden_size)
print("第一层:")
print(model.model.layers[0])
for idx,layer in enumerate(model.model.layers):
    print(
        idx,
        type(layer).__name__,
        layer.post_attention_layernorm.weight.shape,
        layer.post_attention_layernorm.variance_epsilon
    )
    
