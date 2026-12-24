"""Can this GPU run and fine-tune the model? Measures speed and peak video memory on real prompts.

python scripts/check_gpu.py infer
python scripts/check_gpu.py train --batch 1

Uses training examples only and reports no accuracy: this is about hardware, not about quality.
"""
from __future__ import annotations

import argparse
import os
import random
import time

os.environ["USE_HUB_KERNELS"] = "NO"  # transformers would otherwise download and run code from the internet
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from querylift.data import db_path, load_split
from querylift.executor import execute
from querylift.system import full_speed

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"


def build_prompt(example, schemas: dict) -> str:
    if example.db_id not in schemas:
        rows = execute(db_path(example.db_id), "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL").rows
        schemas[example.db_id] = "\n".join(sql for (sql,) in rows)
    return f"{schemas[example.db_id]}\n\nQuestion: {example.question}\nAnswer with one SQLite query."


def chat(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def gb(n: int) -> str:
    return f"{n / 1024**3:.2f} GB"


def infer(tokenizer, texts: list[str], batch: int) -> None:
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}).eval()
    print("weights:", gb(torch.cuda.memory_allocated()))
    texts = sorted(texts, key=len)
    generate(model, tokenizer, texts[:batch])  # warm-up, not measured
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    new_tokens = sum(generate(model, tokenizer, texts[i:i + batch]) for i in range(0, len(texts), batch))
    seconds = time.perf_counter() - start
    print(f"batch {batch}: {len(texts)} questions in {seconds:.1f} s = {seconds / len(texts):.3f} s each, "
          f"{new_tokens / seconds:.0f} tokens/s, peak {gb(torch.cuda.max_memory_allocated())}, "
          f"reserved {gb(torch.cuda.max_memory_reserved())}")


@torch.inference_mode()
def generate(model, tokenizer, texts: list[str]) -> int:
    inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=128, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return int((out[:, inputs.input_ids.shape[1]:] != tokenizer.pad_token_id).sum())


def train(tokenizer, texts: list[str], batch: int, steps: int) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    quantized = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, quantization_config=quantized, device_map={"": 0})
    print("4-bit weights:", gb(torch.cuda.memory_allocated()))
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    model.train()

    def step(chunk: list[str]) -> int:
        inputs = tokenizer(chunk, return_tensors="pt", padding=True).to("cuda")
        labels = inputs.input_ids.masked_fill(inputs.attention_mask == 0, -100)
        model(**inputs, labels=labels).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        return inputs.input_ids.shape[1]

    longest = sorted(texts, key=len)[-batch:]
    n_tokens = step(longest)
    torch.cuda.synchronize()
    print(f"longest batch: {n_tokens} tokens x {batch}, peak {gb(torch.cuda.max_memory_allocated())}, "
          f"reserved {gb(torch.cuda.max_memory_reserved())}")
    chunks = [random.sample(texts, batch) for _ in range(steps)]
    start = time.perf_counter()
    for chunk in chunks:
        step(chunk)
    torch.cuda.synchronize()
    print(f"batch {batch}: {(time.perf_counter() - start) / (steps * batch):.3f} s per example over {steps * batch} random examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["infer", "train"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--n", type=int, default=64, help="questions for infer, steps for train")
    args = parser.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    print("power saving off:", full_speed())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    examples = load_split("train")
    schemas: dict = {}
    texts = [chat(tokenizer, build_prompt(e, schemas)) for e in examples]
    if args.mode == "infer":
        infer(tokenizer, random.sample(texts, args.n), args.batch)
    else:
        texts = [t + e.gold_sql + tokenizer.eos_token for t, e in zip(texts, examples)]
        lengths = sorted(len(ids) for ids in tokenizer(texts).input_ids)
        print("tokens per training example: median", lengths[len(lengths) // 2], "p95", lengths[int(.95 * len(lengths))],
              "p99", lengths[int(.99 * len(lengths))], "max", lengths[-1])
        train(tokenizer, texts, args.batch, args.n)
