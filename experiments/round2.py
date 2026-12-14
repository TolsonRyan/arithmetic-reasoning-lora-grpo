"""Round-two inference experiments and GRPO on official rows with configurable sampling."""
import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel

from baseline import load_base
from experiments import train as original
from research.profile_data import group_families, read_split
from reward import INVALID, messages, parse_answer


def direct(expression):
    return [{"role": "user", "content": f"Evaluate: {expression}\nReturn only FINAL: followed by the integer."}]


def equations(expression):
    return [{"role": "user", "content": (
        f"Evaluate {expression}. Work with equations only. Simplify one operation per line. "
        "No prose. End with a separate line FINAL: followed by the integer."
    )}]


def worksheet(expression):
    return [{"role": "user", "content": (
        f"Expression: {expression}\nRead the entire expression before calculating. "
        "Respect parentheses, then multiplication, then addition or subtraction. "
        f"Check the expression again: {expression}\nGive the result on a line starting with FINAL:"
    )}]


def places(expression):
    return [{"role": "user", "content": (
        f"Evaluate {expression}. Use standard order of operations.\n"
        "Answer places: thousands | hundreds | tens | ones. "
        "Use at least four digits, including leading zeros. Write a single FINAL: line."
    )}]


def work(expression):
    return [{"role": "user", "content": (
        f"Calculate {expression}. Write compact arithmetic working with no prose. "
        "Finish with a new line FINAL: followed by the integer."
    )}, {"role": "assistant", "content": "Work:"}]


PROMPTS = {"starter": messages, "direct": direct, "equations": equations,
           "worksheet": worksheet, "places": places, "work": work}


def rendered(tokenizer, prompt, expression):
    dialogue = PROMPTS[prompt](expression)
    prefill = dialogue[-1]["role"] == "assistant"
    return tokenizer.apply_chat_template(dialogue, tokenize=False,
                                         add_generation_prompt=not prefill, continue_final_message=prefill)


def configure_place_training(args):
    # Align the digits of the provided answer. The only target is the original signed integer.
    original_tokenize = original.tokenize_sft
    original_trainer = original.make_sft

    def encode(row, tokenizer):
        signed = str(row["answer"])
        formatted = ("-" if signed.startswith("-") else "") + signed.lstrip("+-").zfill(4)
        return original_tokenize(dict(row, answer=formatted), tokenizer)

    def trainer(model, tokenizer, bf16, rows, settings):
        sft = original_trainer(model, tokenizer, bf16, rows, settings)
        collate = sft.data_collator
        digits = torch.tensor([tokenizer.convert_tokens_to_ids(str(i)) for i in range(10)])
        mask_id = tokenizer.convert_tokens_to_ids("?")
        assert mask_id != tokenizer.unk_token_id and len(set(digits.tolist())) == 10

        def mask_history(batch):
            tensors = collate(batch)
            digit_positions = torch.isin(tensors["labels"], digits)
            # Drop earlier teacher-forced digits on some rows. Targets, expression and EOS stay intact.
            earlier = digit_positions & torch.roll(digit_positions, shifts=-1, dims=1)
            selected = torch.rand((len(batch), 1)) < settings.digit_dropout
            tensors["input_ids"].masked_fill_(selected & earlier, mask_id)
            return tensors

        sft.data_collator = mask_history
        return sft

    original.tokenize_sft = encode
    original.make_sft = trainer


def configure_work_reward():
    build_trainer = original.make_grpo

    def make(model, tokenizer, bf16, rows, settings, stream):
        outcome = settings.reward
        # The unmodified observer records raw official reward and training-only generated text.
        settings.reward = "starter"
        try:
            trainer, observer = build_trainer(model, tokenizer, bf16, rows, settings, stream)
        finally:
            settings.reward = outcome
        expressions = {r["id"]: r["expression"] for r in rows}

        @torch.no_grad()
        def gold_prob(contexts, answers):
            labels = [tokenizer.encode(str(a), add_special_tokens=False) for a in answers]
            ids = [tokenizer.encode(c, add_special_tokens=False) + y for c,y in zip(contexts,labels)]
            inputs = tokenizer.pad({"input_ids":ids},padding=True,return_tensors="pt").to(model.device)
            position_ids = inputs.attention_mask.cumsum(-1).sub(1).clamp_min(0)
            width = max(map(len, labels)) + 1
            logits = model(**inputs,position_ids=position_ids,logits_to_keep=width,use_cache=False).logits.float()
            return [logits[i,-len(y)-1:-1].log_softmax(-1).gather(
                1,torch.tensor(y,device=logits.device)[:,None]).mean().exp().item() for i,y in enumerate(labels)]

        def work_reward(completions, answer, row_id, form, completion_ids, **kwargs):
            # TRL includes the fixed assistant prefill in reward text. The official parser consumes new tokens only.
            texts = [c[0]["content"].removeprefix("Work:") for c in completions]
            raw = observer(texts,answer,row_id,form,completion_ids)
            if outcome == "starter":
                return raw
            stems = [rendered(tokenizer,"work",expressions[key]) for key in row_id]
            traces = [re.split(r"(?im)^\s*FINAL\s*:",t,maxsplit=1)[0].rstrip() for t in texts]
            mode = model.training
            model.eval()
            try:
                with_work = gold_prob([s+t+"\nFINAL: " for s,t in zip(stems,traces)],answer)
                without = gold_prob([s+"\nFINAL: " for s in stems],answer)
            finally:
                model.train(mode)
            rewards = [1.0 if r == 1 else r + 0.25*(p-q) for r,p,q in zip(raw,with_work,without)]
            with (settings.output/"likelihood_reward.jsonl").open("a",encoding="utf-8") as f:
                for key,r,p,q,new in zip(row_id,raw,with_work,without,rewards):
                    f.write(json.dumps(dict(id=key,batch=observer.calls,outcome=r,
                                            gold_with_work=p,gold_without_work=q,reward=new))+"\n")
            return rewards

        trainer.reward_funcs = [work_reward]
        trainer.reward_func_names = [outcome+"_on_work"]
        return trainer, observer

    original.make_grpo = make


def subset(rows, per_form):
    chosen = set()
    for (_, form), group in group_families(rows).items():
        ordered = sorted(group, key=lambda r: hashlib.sha256(("round2|" + r["id"]).encode()).digest())
        chosen.update(row["id"] for row in ordered[:per_form(form)])
    return [r for r in rows if r["id"] in chosen]


def evaluate(args):
    model, tokenizer, _ = load_base()
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.config.use_cache = True
    _, rows = read_split(args.split)
    if args.per_form:
        rows = subset(rows, lambda _: args.per_form)
    args.output.mkdir(parents=True, exist_ok=True)
    for prompt in args.prompts:
        for cap in args.caps:
            folder = args.output / f"{prompt}_{cap}"
            folder.mkdir(exist_ok=False)
            records = []
            sizes = []
            clipped = 0
            eos = model.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos)
            start = time.monotonic()
            with torch.inference_mode():
                for i in range(0, len(rows), 8):
                    batch = rows[i:i+8]
                    prompts = [rendered(tokenizer, prompt, r["expression"]) for r in batch]
                    inputs = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
                    ids = model.generate(**inputs, do_sample=False, max_new_tokens=cap, use_cache=True,
                                         pad_token_id=tokenizer.pad_token_id)[:, inputs.input_ids.shape[1]:]
                    tokens = ids.cpu().tolist()
                    texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
                    for row, text, sequence in zip(batch, texts, tokens, strict=True):
                        end = next((j for j, token in enumerate(sequence) if token in eos), None)
                        sizes.append(len(sequence) if end is None else end + 1)
                        clipped += end is None
                        records.append(dict(id=row["id"], completion=text, prediction=parse_answer(text)))
            with (folder / "validation.jsonl").open("w", encoding="utf-8") as fp:
                for rec in records:
                    fp.write(json.dumps(rec) + "\n")
            with (folder / "validation.csv").open("w", encoding="utf-8", newline="") as fp:
                out = csv.DictWriter(fp, fieldnames=["id", "answer"])
                out.writeheader()
                out.writerows(dict(id=r["id"], answer=r["prediction"]) for r in records)
            scores = {}
            for row, rec in zip(rows, records, strict=True):
                form = original.family(row)
                for key in ["all", form, row["difficulty"], "compound" if form.count("N")==3 else "single"]:
                    scores.setdefault(key, Counter()).update(n=1, correct=rec["prediction"]==int(row["answer"]),
                                                            valid=rec["prediction"]!=INVALID)
            metrics = dict(split=args.split, adapter=str(args.adapter), prompt=prompt, cap=cap,
                           per_form=args.per_form, seconds=time.monotonic()-start, mean_length=sum(sizes)/len(rows),
                           clipped=clipped, scores=scores)
            original.write_json(folder / "metrics.json", metrics)
            print(folder, scores["all"], scores["compound"], "cap hits", clipped, flush=True)


def train(args):
    _, all_rows = read_split("train")
    rows = all_rows if args.mix == "uniform" else subset(all_rows, lambda form: 300 if form.count("N")==3 else 100)
    # Preserve the previous round's exact trainer source. Only the data view and prompt change.
    original.read_split = lambda name: (list(rows[0]), rows) if name == "train" else read_split(name)
    original.messages = PROMPTS[args.prompt]
    if args.method == "sft" and args.prompt == "places":
        configure_place_training(args)
    if args.prompt == "work" and args.method == "grpo":
        configure_work_reward()
    if args.reward == "likelihood" and (args.method != "grpo" or args.prompt != "work"):
        raise ValueError("The working-text reward requires GRPO with the work prompt.")
    original.train(args)
    manifest = args.output / "config.json"
    cfg = json.loads(manifest.read_text())
    cfg.update(round2_source_sha256=original.file_hash(__file__), eligible_rows=len(rows),
               eligible_ids_sha256=hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest())
    original.write_json(manifest, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    ev = modes.add_parser("eval")
    ev.add_argument("--adapter", type=Path)
    ev.add_argument("--split", choices=["train", "validation"], default="validation")
    ev.add_argument("--per-form", type=int, default=0)
    ev.add_argument("--prompts", nargs="+", choices=PROMPTS, default=["starter"])
    ev.add_argument("--caps", type=int, nargs="+", choices=[32,64,96,128], default=[64])
    ev.add_argument("--output", type=Path, required=True)
    tr = modes.add_parser("train")
    tr.add_argument("method", choices=["grpo","sft"])
    tr.add_argument("--mix", choices=["uniform","compound75"], default="uniform")
    tr.add_argument("--prompt", choices=PROMPTS, default="starter")
    tr.add_argument("--init", type=Path)
    tr.add_argument("--output", type=Path, required=True)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--steps", type=int, default=150)
    tr.add_argument("--epochs", type=float, default=3)
    tr.add_argument("--rank", type=int, default=14)
    tr.add_argument("--targets", nargs="+", default=["q_proj","v_proj"])
    tr.add_argument("--lr", type=float, default=2e-5)
    tr.add_argument("--beta", type=float, default=0.005)
    tr.add_argument("--group-size", type=int, choices=[4,8], default=4)
    tr.add_argument("--completion-length", type=int, choices=[64,96,128], default=64)
    tr.add_argument("--temperature", type=float, default=0.9)
    tr.add_argument("--reward", choices=["starter","digits","exact","likelihood"], default="starter")
    tr.add_argument("--digit-dropout", type=float, default=0.35)
    tr.add_argument("--save-steps", type=int, default=0)
    args = parser.parse_args()
    evaluate(args) if args.mode == "eval" else train(args)
