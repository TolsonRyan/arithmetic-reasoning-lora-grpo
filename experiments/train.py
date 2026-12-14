"""Train only LoRA on the course train.csv with SFT or GRPO."""

import argparse
import hashlib
import json
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_callback import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from baseline import CAP, MODEL, load_base
from research.profile_data import ROOT, family, read_split
from reward import INVALID, messages, parse_answer


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def score(prediction, label, kind):
    if prediction == INVALID:
        return 0.0
    if prediction == label:
        return 1.0
    if kind == "exact":
        return 0.0
    if kind == "starter" or (prediction < 0) != (label < 0):
        return 0.1
    left, right = str(abs(prediction)), str(abs(label))
    matching_digits = sum(x == y for x, y in zip(reversed(left), reversed(right)))
    return 0.1 + 0.2 * matching_digits / max(len(left), len(right))


class RolloutLog:
    def __init__(self, stream, groups, kind):
        self.stream = stream
        self.groups = groups
        self.kind = kind
        self.calls = 0
        self.ids = Counter()

    def __call__(self, completions, answer, row_id, form, completion_ids, **kwargs):
        self.calls += 1
        values = []
        for offset in range(0, len(completions), self.groups):
            ids = row_id[offset:offset + self.groups]
            if len(ids) != self.groups or len(set(ids)) != 1:
                raise ValueError(f"Unexpected GRPO generation group {ids}")
            self.ids[ids[0]] += 1
        for completion, label, row, fmt, token_ids in zip(
            completions, answer, row_id, form, completion_ids, strict=True
        ):
            text = completion[0]["content"] if isinstance(completion, list) else completion
            prediction = parse_answer(text)
            value = score(prediction, label, self.kind)
            values.append(value)
            record = dict(batch=self.calls, id=row, form=fmt, completion=text,
                          prediction=prediction, correct=prediction == label,
                          valid=prediction != INVALID, reward=value, tokens=len(token_ids))
            self.stream.write(json.dumps(record) + "\n")
        self.stream.flush()
        return values


class Timing(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            metrics = dict(elapsed_seconds=round(time.monotonic() - self.start, 3),
                           peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                           peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
            logs.update(metrics)
            state.log_history[-1].update(metrics)


def make_grpo(model, tokenizer, bf16, rows, args, stream):
    data = Dataset.from_list([
        dict(prompt=messages(row["expression"]), answer=int(row["answer"]),
             row_id=row["id"], form=family(row)) for row in rows
    ])
    rollout = RolloutLog(stream, args.group_size, args.reward)
    rollout.__name__ = f"{args.reward}_reward"
    cfg = GRPOConfig(
        output_dir=str(args.output), max_steps=args.steps,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        num_generations=args.group_size, max_prompt_length=128,
        max_completion_length=args.completion_length, learning_rate=args.lr,
        temperature=args.temperature, top_p=1.0, top_k=None, beta=args.beta,
        loss_type="grpo", num_iterations=1, fp16=not bf16, bf16=bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False, logging_steps=5, report_to="none", remove_unused_columns=False,
        save_strategy="steps" if args.save_steps else "no", save_steps=args.save_steps or 500,
        save_only_model=True, seed=args.seed,
    )
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tokenizer,
                          reward_funcs=rollout, train_dataset=data, callbacks=[Timing()])
    return trainer, rollout


def tokenize_sft(row, tokenizer):
    prompt = messages(row["expression"])
    prefix = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    complete = tokenizer.apply_chat_template(
        prompt + [{"role": "assistant", "content": f"FINAL: {row['answer']}"}],
        tokenize=True, add_generation_prompt=False,
    )
    if complete[:len(prefix)] != prefix:
        raise ValueError("The completion-only mask does not align with the chat template.")
    end = complete.index(tokenizer.eos_token_id, len(prefix)) + 1
    tokens = complete[:end]
    return dict(input_ids=tokens, labels=[-100] * len(prefix) + tokens[len(prefix):])


def make_sft(model, tokenizer, bf16, rows, args):
    data = Dataset.from_list([tokenize_sft(row, tokenizer) for row in rows])
    tokenizer.padding_side = "right"

    def collate(batch):
        length = max(len(row["input_ids"]) for row in batch)
        padding = [length - len(row["input_ids"]) for row in batch]
        ids = [row["input_ids"] + [tokenizer.pad_token_id] * n for row, n in zip(batch, padding)]
        attention = [[1] * len(row["input_ids"]) + [0] * n for row, n in zip(batch, padding)]
        labels = [row["labels"] + [-100] * n for row, n in zip(batch, padding)]
        return {k: torch.tensor(v) for k, v in dict(input_ids=ids, attention_mask=attention, labels=labels).items()}

    cfg = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=8, gradient_accumulation_steps=2,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, report_to="none", save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500, save_only_model=True, seed=args.seed,
        label_names=["labels"],
    )
    return Trainer(model=model, args=cfg, train_dataset=data, processing_class=tokenizer,
                   data_collator=collate, callbacks=[Timing()])


def train(args):
    expected = json.loads((ROOT / "research/data_profile.json").read_text(encoding="utf-8-sig"))
    train_hash = file_hash(ROOT / "train.csv")
    if train_hash != expected["sha256"]["train.csv"]:
        raise ValueError("The supplied training file has changed.")
    _, rows = read_split("train")
    args.output.mkdir(parents=True, exist_ok=False)
    set_seed(args.seed)
    model, tokenizer, bf16 = load_base()
    revision = model.config._commit_hash
    expected = json.loads((ROOT / "research/environment.json").read_text(encoding="utf-8"))
    if revision != expected["revision"]:
        raise ValueError(f"Unexpected base revision {revision}")
    if args.init:
        model = PeftModel.from_pretrained(model, str(args.init), is_trainable=True)
    else:
        cfg = LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank,
                         target_modules=args.targets, lora_dropout=0.0, bias="none")
        model = get_peft_model(model, cfg)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    total = sum(p.numel() for p in trainable.values())
    if not 0 < total <= CAP or any(".lora_" not in name for name in trainable):
        raise ValueError(f"Unexpected trainable parameters: {list(trainable)} ({total:,})")
    for parameter in trainable.values():
        parameter.data = parameter.data.float()
    print(f"Trainable parameters: {total:,}", flush=True)
    config = vars(args) | {"base_model": MODEL, "revision": revision, "train_sha256": train_hash,
                          "trainable_parameters": total, "code_sha256": file_hash(__file__)}
    if args.init:
        config["init_adapter_sha256"] = file_hash(args.init / "adapter_model.safetensors")
    write_json(args.output / "config.json", {
        k: str(v) if isinstance(v, Path) else v for k, v in config.items()
    })
    model.config.use_cache = args.method == "grpo"
    log_context = (args.output / "rollouts.jsonl").open("w", encoding="utf-8") if args.method == "grpo" else nullcontext()
    with log_context as stream:
        if args.method == "grpo":
            trainer, rollout = make_grpo(model, tokenizer, bf16, rows, args, stream)
        else:
            trainer, rollout = make_sft(model, tokenizer, bf16, rows, args), None
        write_json(args.output / "trainer_config.json", trainer.args.to_dict())
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        trainer.train()
        torch.cuda.synchronize()
        seconds = time.monotonic() - start
        trainer.save_model(str(args.output / "adapter"))
        write_json(args.output / "history.json", trainer.state.log_history)
        stats = dict(gpu=torch.cuda.get_device_name(), seed=args.seed, steps=trainer.state.global_step,
                     trainable_parameters=total, seconds=seconds, epochs=trainer.state.epoch,
                     peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                     peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        if rollout:
            stats.update(prompt_groups=sum(rollout.ids.values()), unique_train_prompts=len(rollout.ids))
        write_json(args.output / "stats.json", stats)
        print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["grpo", "sft"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--init", type=Path)
    parser.add_argument("--reward", choices=["starter", "digits", "exact"], default="starter")
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--group-size", type=int, choices=[2, 4, 8], default=4)
    parser.add_argument("--completion-length", type=int, choices=[48, 64, 96, 128], default=64)
    parser.add_argument("--save-steps", type=int, default=0)
    train(parser.parse_args())
