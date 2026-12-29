import torch
import pytest
from unittest.mock import patch
from transformers import AutoModelForCausalLM, AutoTokenizer,DynamicCache
from fused_layer import enable_fusion, disable_fusion
from fused_rmsnorm import fused_rmsnorm
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
@pytest.fixture(scope="module")
def model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to("cuda").eval()
    return model
@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True,
    )
def compare_tensor(name,actual,reference):
    assert actual.shape == reference.shape
    assert actual.dtype == reference.dtype
    assert torch.isfinite(actual).all()
    assert torch.isfinite(reference).all()
    error = (actual.float() - reference.float()).abs()
    max_error = error.max().item()
    mean_error = error.mean().item()
    rmse = torch.sqrt((error ** 2).mean()).item()
    torch.testing.assert_close(
        actual,
        reference,
        atol=0,
        rtol=0,
    )
    print(f"\n{name}")
    print(f"shape: {actual.shape}")
    print(f"max_error: {max_error}")
    print(f"mean_error: {mean_error}")
    print(f"RMSE: {rmse}")
@torch.inference_mode()
def test_prefill(model,tokenizer):
    text = "请解释什么是张量并行。"
    input_ids = tokenizer(
        text,
        return_tensors = "pt"
    ).input_ids.to("cuda")
    ref = model(
        input_ids = input_ids,
        use_cache = True,
        output_hidden_states = True,
        logits_to_keep = 1,
    )
    original_forward = enable_fusion(model)
    try:
        with patch("fused_layer.fused_rmsnorm",wraps = fused_rmsnorm) as spy:
            out = model(input_ids = input_ids,
                        use_cache = True,
                        output_hidden_states = True,
                        logits_to_keep = 1,
             )
            assert spy.call_count == 1
    finally:
        disable_fusion(model,original_forward)
    out1 = ref.hidden_states[1]
    out2 = out.hidden_states[1]
    print("\ntest prefill")
    compare_tensor("first layer",out2,out1)
    ref_logits = ref.logits
    out_logits = out.logits
    compare_tensor("logits",out_logits,ref_logits)
    ref_token_id = ref_logits[:,-1,:].argmax(-1)
    out_token_id = out_logits[:,-1,:].argmax(-1)
    assert torch.equal(ref_token_id,out_token_id)
@torch.inference_mode()
def test_decode(model,tokenizer):
    text = "请解释什么是 KV Cache。"
    input_ids = tokenizer(
        text,
        return_tensors = "pt"
    ).input_ids.to("cuda")
    steps = 8
    prompt_len = input_ids.shape[1]
    
    ref_cache = DynamicCache()
    out_cache = DynamicCache()
    ref = model(
        input_ids = input_ids,
        use_cache = True,
        past_key_values = ref_cache,
        logits_to_keep = 1,
    )
    original_forward = enable_fusion(model)
    try:
        out = model(
        input_ids = input_ids,
        use_cache = True,
        past_key_values = out_cache,
        logits_to_keep = 1,
    )
    finally:
        disable_fusion(model,original_forward)
    input_ids = ref.logits[:,-1,:].argmax(-1,keepdim = True)
    print("\ntest decode")
    for i in range(steps):
        ref = model(
            input_ids = input_ids,
            use_cache = True,
            past_key_values = ref_cache,
            logits_to_keep = 1,
            output_hidden_states = True,
        )
        original_forward = enable_fusion(model)
        try:
            with patch(
                "fused_layer.fused_rmsnorm",
                wraps=fused_rmsnorm
            ) as spy:
                out = model(
                    input_ids=input_ids,
                    use_cache=True,
                    past_key_values=out_cache,
                    logits_to_keep=1,
                    output_hidden_states=True,
                )
                assert spy.call_count == 1
        finally:
            disable_fusion(model, original_forward)
        assert ref_cache.get_seq_length() == prompt_len + i + 1
        assert out_cache.get_seq_length() == prompt_len + i + 1
        compare_tensor(
            f"Decode {i+1} first layer",
            out.hidden_states[1],
            ref.hidden_states[1]
        )
        compare_tensor(
            f"Decode {i+1} logits",
            out.logits,
            ref.logits
        )
        ref_token_id = ref.logits[:, -1, :].argmax(-1, keepdim=True)
        out_token_id = out.logits[:, -1, :].argmax(-1, keepdim=True)
        assert torch.equal(ref_token_id, out_token_id)
        input_ids = ref_token_id
        
    
