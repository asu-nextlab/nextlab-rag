#!/usr/bin/env python3
"""CPU check: logits_to_keep bool-mask loss equals full-logits loss, and grads flow."""

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

cfg = AutoConfig.for_model("qwen3_5")
cfg.vocab_size = 1024
cfg.hidden_size = 64
cfg.intermediate_size = 128
cfg.num_hidden_layers = 3
cfg.num_attention_heads = 4
cfg.num_key_value_heads = 2
cfg.head_dim = 16
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(cfg).eval()

ids = torch.tensor([[5, 9, 7, 11, 3, 900, 8]])
labels = torch.tensor([[-100, -100, 7, 11, -100, 900, 8]])
seq_len = ids.shape[1]
keep = torch.zeros(seq_len, dtype=torch.bool)
keep[:-1] = labels[0, 1:].ne(-100)

with torch.no_grad():
    full = model(input_ids=ids, use_cache=False).logits
    masked = model(input_ids=ids, use_cache=False, logits_to_keep=keep).logits

ref_logits = full[0, :-1][keep[:-1]].float()
targets = labels[0, 1:][keep[:-1]]
loss_ref = F.cross_entropy(ref_logits, targets, reduction="sum") / keep.sum()
loss_mask = F.cross_entropy(masked[0].float(), targets, reduction="sum") / keep.sum()
print(f"kept positions: {int(keep.sum())} of {seq_len}")
print(f"loss full={loss_ref.item():.6f} masked={loss_mask.item():.6f} "
      f"max_logit_diff={(ref_logits - masked[0].float()).abs().max().item():.2e}")
assert torch.allclose(loss_ref, loss_mask, atol=1e-4), "loss mismatch"

# backward through the masked path flows into the base weights
loss_mask.backward()
grads = [n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
print(f"params with nonzero grad: {len(grads)} (e.g. {grads[:2]})")
assert grads, "no gradients flowed"
print("OK: logits_to_keep mask loss matches full logits and backward works")
