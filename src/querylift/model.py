"""The one model of this project: load it, and let it answer prompts with greedy decoding."""
from __future__ import annotations

import gc
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers would otherwise download and run code
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria  # noqa: E402

from .answers import is_finished  # noqa: E402
from .system import full_speed  # noqa: E402

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
ANSWER_START = "SELECT"  # we begin the answer ourselves, so that the model writes SQL and no introduction
MAX_NEW_TOKENS = 300  # the longest gold query in train and val has 201 tokens


@dataclass(frozen=True)
class Answer:
    text: str
    prompt_tokens: int
    new_tokens: int
    finished: bool  # False if the token limit cut the answer off


class _StopAtEndOfSql(StoppingCriteria):
    """Stop each answer of a batch at its own end. Only a token with ; or ` in it can end one."""

    def __init__(self, tokenizer, answer_start: str, prompt_length: int, may_end: torch.Tensor):
        self.tokenizer, self.answer_start, self.prompt_length, self.may_end = tokenizer, answer_start, prompt_length, may_end

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(len(input_ids), dtype=torch.bool, device=input_ids.device)
        for i in self.may_end[input_ids[:, -1]].nonzero().flatten().tolist():
            done[i] = is_finished(self.answer_start + self.tokenizer.decode(input_ids[i, self.prompt_length:]))
        return done


class Generator:
    def __init__(
        self, answer_start: str = ANSWER_START, repetition_penalty: float = 1.0, max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = 0.0, seed: int = 0, adapter: str | Path | None = None,
    ):
        # The model's own settings file asks for a repetition penalty of 1.1. SQL has to repeat names,
        # so we switch it off (1.0) unless a run wants to measure its effect.
        full_speed()
        self.answer_start, self.repetition_penalty, self.max_new_tokens = answer_start, repetition_penalty, max_new_tokens
        self.temperature, self.seed = temperature, seed  # temperature 0: always the most likely token (greedy)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
        free, total = torch.cuda.mem_get_info()
        # Windows would silently move data to slow system memory. An error is better than that.
        torch.cuda.set_per_process_memory_fraction((free - 150 * 2**20) / total)
        self.adapter = Path(adapter) if adapter else None
        if self.adapter:  # add the trained LoRA matrices to the weights, in 32-bit so that rounding happens only once
            from peft import PeftModel

            model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32)
            self.model = PeftModel.from_pretrained(model, self.adapter).merge_and_unload().to(torch.bfloat16).to("cuda").eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}
            ).eval()
        vocabulary = self.tokenizer.batch_decode([[i] for i in range(self.model.config.vocab_size)])
        self.may_end = torch.tensor([";" in t or "`" in t for t in vocabulary], device="cuda")

    def settings(self) -> dict:
        """Everything that can change an answer, for config.json."""
        decoding = {"decoding": "sampling", "temperature": self.temperature, "seed": self.seed} if self.temperature else {"decoding": "greedy"}
        return {
            "model": MODEL, "revision": REVISION, "dtype": "bfloat16", **decoding,
            "repetition_penalty": self.repetition_penalty, "answer_start": self.answer_start,
            "max_new_tokens": self.max_new_tokens, "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0),
            **({"adapter": f"{self.adapter.parent.name}/{self.adapter.name}", "adapter_sha256": hashlib.sha256(
                (self.adapter / "adapter_model.safetensors").read_bytes()).hexdigest()} if self.adapter else {}),
        }

    def peak_memory_gb(self) -> float:
        return torch.cuda.max_memory_reserved() / 2**30

    def texts(self, prompts: list[str | list[dict]]) -> list[str]:
        """What the model really reads: the chat format around each prompt or conversation, and the start of its answer."""
        return [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}] if isinstance(p, str) else p, tokenize=False, add_generation_prompt=True
            ) + self.answer_start
            for p in prompts
        ]

    def count_tokens(self, prompts: list[str | list[dict]]) -> list[int]:
        return [len(ids) for ids in self.tokenizer(self.texts(prompts)).input_ids]

    def generate(self, prompts: list[str | list[dict]]) -> list[Answer]:
        """Answer the prompts as one batch. If memory runs out, free the unused pieces and try the same batch once more."""
        try:
            return self._generate(prompts)
        except torch.OutOfMemoryError:
            pass  # try again outside, because the error still holds the memory of the failed attempt
        print("  out of memory, trying this batch again", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return self._generate(prompts)

    @torch.inference_mode()
    def _generate(self, prompts: list[str | list[dict]]) -> list[Answer]:
        texts = self.texts(prompts)
        if self.temperature:  # the same batch and seed give the same answers, also after an interruption
            torch.manual_seed(int.from_bytes(hashlib.sha256(f"{self.seed}\0{chr(0).join(texts)}".encode()).digest()[:8]) >> 1)
        inputs = self.tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        length = inputs.input_ids.shape[1]
        output = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0,
            temperature=self.temperature or None, top_p=1.0 if self.temperature else None, top_k=0 if self.temperature else None,
            repetition_penalty=self.repetition_penalty, pad_token_id=self.tokenizer.pad_token_id,
            stopping_criteria=[_StopAtEndOfSql(self.tokenizer, self.answer_start, length, self.may_end)],
        )
        end_tokens = {self.tokenizer.pad_token_id, self.tokenizer.eos_token_id}
        answers = []
        for mask, row in zip(inputs.attention_mask.tolist(), output[:, length:].tolist()):
            tokens = []
            for token in row:
                if token in end_tokens:
                    break
                tokens.append(token)
            text = self.tokenizer.decode(tokens)
            finished = len(tokens) < self.max_new_tokens or is_finished(self.answer_start + text)
            answers.append(Answer(text, sum(mask), len(tokens), finished))
        return answers
