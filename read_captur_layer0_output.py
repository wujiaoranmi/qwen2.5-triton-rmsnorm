import torch
for stage in ("prefill","decode"):
    sample = torch.load(f"artifacts/layer0_{stage}.pt",weights_only = True)
    print(stage,sorted(sample))
    print("weight:", tuple(sample["weight"].shape), "eps:", sample["eps"])
    
    
