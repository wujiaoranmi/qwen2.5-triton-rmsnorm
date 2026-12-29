import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
from time import perf_counter
def forward_step(model,input_ids,cache = None):
    return model(
        input_ids,
        logits_to_keep = 1,
        use_cache = True,
        past_key_values = cache,
        output_hidden_states = False
    )
def next_token(output):
    return output.logits[:,-1,:].argmax(-1,keepdim = True)
@torch.inference_mode()
def measure_once(model,input_ids,steps):
    assert steps > 0
    cache = DynamicCache()
    torch.cuda.synchronize()
    start = perf_counter()
    output = forward_step(model,input_ids,cache)
    token = next_token(output)
    torch.cuda.synchronize()
    middle = perf_counter()
    predictions = [token]
    for _ in range(steps):
        token = next_token(forward_step(model,token,cache))
        predictions.append(token)
    torch.cuda.synchronize()
    end = perf_counter()
    assert cache.get_seq_length() == input_ids.shape[1] + steps
    prefill_ms = (middle - start) * 1000
    decode_ms_step = (end - middle) * 1000 / steps
    return prefill_ms,decode_ms_step,torch.cat(predictions,dim = -1)
    
