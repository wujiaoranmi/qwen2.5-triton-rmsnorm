from fused_layer import enable_fusion,disable_fusion
def enable_all_fusion(model):
    layers = model.model.layers
    original_forwards = []
    try:
        for i in range(len(layers)):
            original_forward = enable_fusion(model,i)
            original_forwards.append(original_forward)
    except Exception:
        for i,original_forward in enumerate(original_forwards):
            disable_fusion(model,original_forward,i)
        raise
    return original_forwards
def disable_all_fusion(model,original_forwards):
    assert len(original_forwards) == len(model.model.layers)
    for i,original_forward in enumerate(original_forwards):
        disable_fusion(model,original_forward,i)
    
