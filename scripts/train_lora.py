"""Fine-tune the model with QLoRA on the train split. Saves checkpoints; the same command continues after a stop.

The model weights stay frozen in 4-bit. Only the LoRA matrices are trained. The prompt is exactly the one of the baseline.

python scripts/train_lora.py --name r16_all --rank 16 --visits 11942 --save-at 2986 5971 8957
python scripts/train_lora.py --name r16_375 --rank 16 --examples 375

Writes adapters/<name>/: config.json, log.jsonl (losses), step_<visits>/ (a trained adapter), checkpoint.pt (to continue).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, prepare_model_for_kbit_training, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from querylift.data import ROOT, db_path, load_split
from querylift.model import MODEL, REVISION
from querylift.prompts import build_prompt
from querylift.runs import read_jsonl, write_json, write_jsonl
from querylift.system import full_speed
from querylift.training import IGNORED, clean_sql, encode_example, learning_rate, subset, visit_order

CHECKPOINT_EVERY = 50  # optimizer steps


def answer_loss(model, ids: list[int], labels: list[int]) -> torch.Tensor:
    """Mean cross-entropy over the answer tokens. The model computes scores only for the positions that predict them."""
    n = sum(label != IGNORED for label in labels)
    with torch.autocast("cuda", torch.bfloat16):  # compute in 16-bit; the LoRA matrices themselves are kept in 32-bit
        logits = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=n + 1, use_cache=False).logits[0, :-1]
    logits = logits.float()
    return torch.nn.functional.cross_entropy(logits, torch.tensor(labels[-n:], device="cuda"))


@torch.no_grad()
def mean_loss(model, encoded) -> float:
    model.eval()
    total = sum(answer_loss(model, *e).item() for e in encoded) / len(encoded)
    model.train()
    return round(total, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--examples", type=int, help="size of the training subset; default: all")
    parser.add_argument("--visits", type=int, default=5971, help="how many examples are read in total, repeats included")
    parser.add_argument("--save-at", type=int, nargs="*", default=[], help="also keep the adapter after so many visits")
    parser.add_argument("--accumulate", type=int, default=8, help="examples per optimizer step")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-tokens", type=int, default=3300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--measurements", type=int, default=6, help="how often the losses are measured on the way")
    parser.add_argument("--stop-after", type=int, help="stop after so many optimizer steps (to test speed and resuming)")
    args = parser.parse_args()
    print("power saving off:", full_speed(), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    train = {e.id: e for e in load_split("train")}
    encode = lambda e: encode_example(tokenizer, build_prompt("ddl_inline", db_path(e.db_id), e.question), clean_sql(e.gold_sql))
    every = {i: encode(e) for i, e in train.items()}
    usable = [i for i in train if len(every[i][0]) <= args.max_tokens]
    chosen = subset(usable, args.examples or len(usable))
    encoded = [every[i] for i in chosen]
    # Two losses are measured on the way: on questions about unseen databases, and on examples that are trained on.
    val_sample = [encode(e) for e in load_split("val", 100)]
    val_sample = [e for e in val_sample if len(e[0]) <= args.max_tokens]
    train_sample = [every[i] for i in subset(chosen, min(60, len(chosen)), seed=1)]

    steps = args.visits // args.accumulate
    marks = sorted({v // args.accumulate for v in args.save_at} | {steps})
    order = visit_order(len(encoded), steps * args.accumulate, args.seed)
    folder = ROOT / "adapters" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "model": MODEL, "revision": REVISION, "format": "ddl_inline", "rank": args.rank, "alpha": 2 * args.rank, "dropout": args.dropout,
        "target_modules": "all-linear", "quantization": "nf4, double, computing in bfloat16", "examples": len(chosen),
        "skipped_as_too_long": len(train) - len(usable), "max_tokens": args.max_tokens, "visits": steps * args.accumulate,
        "optimizer_steps": steps, "accumulate": args.accumulate, "highest_lr": args.lr, "schedule": "3% warm-up, cosine to 0",
        "optimizer": "AdamW, weight decay 0.01, gradient norm at most 1", "seed": args.seed, "torch": torch.__version__,
    }
    config_file = folder / "config.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise SystemExit(f"{folder} was made with other settings; use a new --name")
    write_json(config_file, config)
    if (folder / f"step_{steps * args.accumulate}" / "adapter_model.safetensors").exists():
        print(f"{args.name} is finished")
        return

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction((free - 150 * 2**20) / total)
    quantized = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, quantization_config=quantized, device_map={"": 0}, local_files_only=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=args.dropout,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.01)
    model.train()

    log, done, checkpoint = [], 0, folder / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        done = state["step"]
        log = [row for row in read_jsonl(folder / "log.jsonl") if row["step"] <= done]
        print(f"continuing after step {done} of {steps}", flush=True)
    else:
        log.append({"step": 0, "visits": 0, "val_loss": mean_loss(model, val_sample), "train_loss": mean_loss(model, train_sample)})
        print(log[-1], flush=True)

    measure_every = max(1, steps // args.measurements)
    running, start = [], time.perf_counter()
    for step in range(done, steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps, args.lr)
        for i in order[step * args.accumulate:(step + 1) * args.accumulate]:
            loss = answer_loss(model, *encoded[i])
            (loss / args.accumulate).backward()
            running.append(loss.item())
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        finished = step + 1
        if finished % measure_every == 0 or finished == steps:
            seconds = (time.perf_counter() - start) / ((finished - done) * args.accumulate)
            log.append({"step": finished, "visits": finished * args.accumulate, "running_loss": round(sum(running) / len(running), 4),
                        "val_loss": mean_loss(model, val_sample), "train_loss": mean_loss(model, train_sample),
                        "seconds_per_example": round(seconds, 3)})
            running = []
            print(log[-1], f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True)
        if finished in marks:
            model.save_pretrained(folder / f"step_{finished * args.accumulate}")
        if finished % CHECKPOINT_EVERY == 0 or finished == args.stop_after:
            write_jsonl(folder / "log.jsonl", log)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(), "step": finished,
                        "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, temporary)
            temporary.replace(checkpoint)
        if finished == args.stop_after:
            print(f"stopped after step {finished}, {(time.perf_counter() - start) / ((finished - done) * args.accumulate):.2f} s per example")
            return
    write_jsonl(folder / "log.jsonl", log)
    checkpoint.unlink(missing_ok=True)  # finished: only needed to continue


if __name__ == "__main__":
    main()
