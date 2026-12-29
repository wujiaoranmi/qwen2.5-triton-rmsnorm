import torch
import pytest
from unittest.mock import patch
from transformers import (AutoModelForCausalLM,AutoTokenizer,DynamicCache)
from fused_model import (enable_all_fusion,disable_all_fusion) 
from fused_rmsnorm import fused_rmsnorm
import torch.nn.functional as F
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
def test_enable_rollback(model):
    import fused_model
    original_forwards = [layer.forward for layer in model.model.layers]
    original_enable_fusion = fused_model.enable_fusion
    def fail_on_layer_3(model,layer_index):
        if layer_index == 3:
            raise RuntimeError("模拟第4层融合失败")
        return original_enable_fusion(model,layer_index)
    try:
        with patch("fused_model.enable_fusion",new = fail_on_layer_3):
            with pytest.raises(RuntimeError, match="模拟第4层融合失败"):
                fused_model.enable_all_fusion(model)
        for i, layer in enumerate(model.model.layers):
            assert layer.forward == original_forwards[i]
    finally:
        for i, layer in enumerate(model.model.layers):
            layer.forward = original_forwards[i]
@torch.inference_mode()
def test_all_layers_enabled(model,tokenizer):
    text = "请从专业的角度解释什么是kv cache"
    input_ids = tokenizer(
        text,
        return_tensors = "pt"
    ).input_ids.to("cuda")
    lens = len(model.model.layers)
    before = [layer.forward for layer in model.model.layers]
    original_forwards = enable_all_fusion(model)
    try:
        assert len(original_forwards) == lens
        with patch("fused_layer.fused_rmsnorm",wraps = fused_rmsnorm) as spy: 
            model(
                input_ids,
                logits_to_keep = 1
            )
        print(f"\n模型层数: {lens}")
        print(f"融合算子调用次数: {spy.call_count}")
        assert spy.call_count == lens
        for i,call in enumerate(spy.call_args_list):
            actual_weight = call.args[2]
            expected_weight = model.model.layers[i].post_attention_layernorm.weight
            assert actual_weight is expected_weight
    finally:
        disable_all_fusion(model,original_forwards)
    for i,layer in enumerate(model.model.layers):
        assert layer.forward == before[i]
    print("所有层的 forward 均已恢复")
def compare_tensor(name, actual, reference):
    assert actual.shape == reference.shape
    assert actual.dtype == reference.dtype
    assert torch.isfinite(actual).all()
    assert torch.isfinite(reference).all()
    error = (actual.float() - reference.float()).abs()
    max_error = error.max().item()
    mean_error = error.mean().item()
    rmse = torch.sqrt((error ** 2).mean()).item()
    max_idx = error.argmax().item()
    actual_value = actual.flatten()[max_idx].item()
    reference_value = reference.flatten()[max_idx].item()
    relative_error = max_error / max(abs(reference_value), 1e-8)
    mismatch_count = (actual != reference).sum().item()
    mismatch_ratio = mismatch_count / actual.numel()
    cosine_sim = F.cosine_similarity(
        actual.float().flatten(),
        reference.float().flatten(),
        dim=0
    ).item()
    print(
        f"{name}: "
        f"max={max_error:.8f}, "
        f"mean={mean_error:.8f}, "
        f"rmse={rmse:.8f},"
        f"cosine={cosine_sim:.10f}"
    )
    if max_error != 0:
        print(
            f"reference={reference_value:.8f}, "
            f"actual={actual_value:.8f}, "
            f"relative={relative_error:.4%}, "
            f"mismatch={mismatch_ratio:.4%}"
        )    
    return max_error, mean_error, rmse,cosine_sim
@pytest.mark.parametrize("seq_len",[8,128,512])
@torch.inference_mode()
def test_prefill(model,seq_len):
    torch.manual_seed(42)
    input_ids = torch.randint(100,10000,(1,seq_len),device = "cuda",dtype = torch.long)
    ref = model(
        input_ids,
        output_hidden_states = True,
        logits_to_keep = 1,
        use_cache = True
    )
    original_forwards = enable_all_fusion(model)
    try:
        out = model(
            input_ids,
            output_hidden_states = True,
            logits_to_keep = 1,
            use_cache = True
        )
    finally:
        disable_all_fusion(model,original_forwards)
    assert len(ref.hidden_states) == len(out.hidden_states) == len(model.model.layers) + 1
    error_layers = []
    for i in range(len(ref.hidden_states)):
        max_error, mean_error, rmse,cosine_sim = compare_tensor(
            f"seq_len:{seq_len} hidden_state[{i}]",
            out.hidden_states[i],
            ref.hidden_states[i]
        )
        if max_error != 0:
            error_layers.append(i)
    compare_tensor(
        f"seq_len:{seq_len} logits",
        out.logits,
        ref.logits
    )
    out_token = out.logits[:, -1, :].argmax(-1, keepdim=True)
    ref_token = ref.logits[:, -1, :].argmax(-1, keepdim=True)
    print(f"原始模型预测Token: {ref_token.tolist()}")
    print(f"融合模型预测Token: {out_token.tolist()}")
    print(f"出现误差的位置: {error_layers}")
    assert torch.equal(out_token, ref_token)
@pytest.mark.parametrize("seq_len",[128,512])
@torch.inference_mode()
def test_decode(model,seq_len):
    torch.manual_seed(42)
    input_ids = torch.randint(100,10000,(1,seq_len),device = "cuda",dtype = torch.long)
    steps = 32
    ref_cache = DynamicCache()
    out_cache = DynamicCache()
    ref = model(
        input_ids,
        use_cache = True,
        past_key_values = ref_cache,
        logits_to_keep = 1
    )
    original_forwards = enable_all_fusion(model)
    try:
        out = model(
            input_ids,
            use_cache = True,
            past_key_values = out_cache,
            logits_to_keep = 1
        )
    finally:
        disable_all_fusion(model,original_forwards)
    print("\ndecode stage")
    compare_tensor("prefill logits",out.logits,ref.logits)
    ref_token_id = ref.logits[:,-1,:].argmax(-1,keepdim = True)
    out_token_id = out.logits[:,-1,:].argmax(-1,keepdim = True)
    assert torch.equal(ref_token_id,out_token_id)
    assert ref_cache.get_seq_length() == seq_len
    assert out_cache.get_seq_length() == seq_len
    input_ids = ref_token_id
    match_count = 0
    mismatch_steps = []
    for step in range(steps):
        ref = model(
            input_ids,
            use_cache = True,
            past_key_values = ref_cache,
            logits_to_keep = 1
        )
        original_forwards = enable_all_fusion(model)
        try:
            out = model(
                input_ids,
                use_cache = True,
                past_key_values = out_cache,
                logits_to_keep = 1
            )
        finally:
            disable_all_fusion(model,original_forwards)
        compare_tensor(f"decode {step+1} logits",out.logits,ref.logits)
        ref_token_id = ref.logits[:,-1,:].argmax(-1,keepdim = True)
        out_token_id = out.logits[:,-1,:].argmax(-1,keepdim = True)
        if torch.equal(ref_token_id, out_token_id):
            match_count += 1
        else:
            mismatch_steps.append(step + 1)
        assert ref_cache.get_seq_length() == out_cache.get_seq_length() == seq_len + step + 1
        input_ids = ref_token_id
    match_ratio = match_count / steps
    print(f"Decode步数: {steps}")
    print(f"Token一致次数: {match_count}")
    print(f"Token一致率: {match_ratio:.2%}")
    print(f"Token不一致的位置: {mismatch_steps}")
    assert match_count == steps            
    
