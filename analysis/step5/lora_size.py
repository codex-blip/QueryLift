"""How much does each fine-tuning change the weights? The size of the whole LoRA correction, for every saved adapter.

The model uses W + (alpha/r)·B·A. The size is the Frobenius norm: the root of the sum of all squared changes. Needs the folders in
adapters/ (only r16_all is public). No GPU.

python analysis/step5/lora_size.py
"""
import json

import torch
from safetensors import safe_open

from querylift.data import ROOT

print("| adapter | examples read | rank | size of the correction |\n|---|---|---|---|")
for step in sorted((ROOT / "adapters").glob("*/step_*"), key=lambda p: (p.parent.name, int(p.name[5:]))):
    config, squares = json.loads((step / "adapter_config.json").read_text(encoding="utf-8")), 0.0
    with safe_open(step / "adapter_model.safetensors", "pt") as f:
        for key in (k for k in f.keys() if "lora_A" in k):
            a, b = f.get_tensor(key).double(), f.get_tensor(key.replace("lora_A", "lora_B")).double()
            squares += torch.trace((b.T @ b) @ (a @ a.T)).item()  # the same as (b @ a).square().sum(), without the big matrix
    print(f"| {step.parent.name} | {step.name[5:]} | {config['r']} | {config['lora_alpha'] / config['r'] * squares ** 0.5:.1f} |")
