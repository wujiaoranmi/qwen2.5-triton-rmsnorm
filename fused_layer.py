from types import MethodType
from fused_rmsnorm import fused_rmsnorm
def fused_forward(self,hidden_states,**kwargs):
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states,self_attn_weights = self.self_attn(
        hidden_states = hidden_states,
        **kwargs
    )
    weight = self.post_attention_layernorm.weight
    eps = self.post_attention_layernorm.variance_epsilon
    residual,hidden_states = fused_rmsnorm(residual,hidden_states,weight,eps)
    hidden_states = self.mlp(hidden_states)
    hidden_states = hidden_states + residual
    outputs = (hidden_states,)
    if (kwargs.get("output_attentions",False)):
        outputs += (self_attn_weights,)
    return outputs
def enable_fusion(model,layer_index = 0):
    layer = model.model.layers[layer_index]
    original_forward = layer.forward
    layer.forward = MethodType(fused_forward,layer)
    return original_forward
def disable_fusion(model,original_forward,layer_index = 0):
    layer = model.model.layers[layer_index]
    layer.forward = original_forward
