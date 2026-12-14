"""Shared model, trace and probability utilities. All training prompts take the raw expression only."""
import hashlib
import json
import os
from pathlib import Path
import re

os.environ.update(HF_HOME=str(Path(".local/hf").resolve()), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                  USE_TF="0", TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1",
                  OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TRANSFORMERS_VERBOSITY="error")

import torch
from peft import PeftModel
from baseline import load_base
from experiments.round2 import work
from research.profile_data import family, read_split
from reward import parse_answer


ROOT = Path("round3")
START = Path("round2/models/hard50_plain/adapter")
TARGET = "N * N - N"
CUES = {"plain":"", "first":"\nFirst,", "product":"\nFirst, compute the product:",
        "multiply":"\nMultiplication:", "equation":"\nThe first calculation is",
        "distribute":"\nUsing the distributive property,"}
FINAL = re.compile(r"(?im)^\s*FINAL\s*:")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_model(adapter, train=False):
    model, tok, bf16 = load_base()
    assert model.config._commit_hash == json.loads(Path("research/environment.json").read_text())["revision"]
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=train)
    if train:
        active = {n:p for n,p in model.named_parameters() if p.requires_grad}
        assert sum(p.numel() for p in active.values()) == 995328 and all(".lora_" in k for k in active)
    model.eval()
    return model, tok


def prompt(tok, expression, cue):
    dialogue = work(expression)
    dialogue[-1]["content"] += CUES[cue]
    return tok.apply_chat_template(dialogue, tokenize=False, continue_final_message=True)


def trace_parts(text):
    return FINAL.split(text, maxsplit=1)[0].strip()


def equation(text):
    return "=" in text and bool(re.search(r"\d",text))


def censor(trace, gold):
    return re.sub(r"(?<!\d)"+re.escape(str(gold))+r"(?!\d)", "[hidden]", trace)


@torch.no_grad()
def probability(model, tok, stems, traces, answers):
    contexts=[s+t+"\nFINAL: " for s,t in zip(stems,traces,strict=True)]
    labels=[tok.encode(str(y),add_special_tokens=False) for y in answers]
    ids=[tok.encode(c,add_special_tokens=False)+y for c,y in zip(contexts,labels,strict=True)]
    xy=tok.pad({"input_ids":ids},padding=True,return_tensors="pt").to(model.device)
    positions=xy.attention_mask.cumsum(-1).sub(1).clamp_min(0)
    logits=model(**xy,position_ids=positions,use_cache=False,logits_to_keep=max(map(len,labels))+1).logits.float()
    return [logits[i,-len(y)-1:-1].log_softmax(-1).gather(1,torch.tensor(y,device=model.device)[:,None]).mean().exp().item()
            for i,y in enumerate(labels)]


@torch.no_grad()
def generate(model,tok,stems,sample=False,cap=128):
    xy=tok(stems,padding=True,return_tensors="pt",add_special_tokens=False).to(model.device)
    opts=dict(temperature=.9,top_k=0,top_p=1.) if sample else {}
    out=model.generate(**xy,do_sample=sample,max_new_tokens=cap,use_cache=True,
                       pad_token_id=tok.pad_token_id,**opts)[:,xy.input_ids.shape[1]:]
    return tok.batch_decode(out,skip_special_tokens=True)


def ranked(rows, salt):
    return sorted(rows,key=lambda r:hashlib.sha256((salt+r["id"]).encode()).digest())


def train_rows():
    assert digest(Path("train.csv")) == json.loads(Path("research/data_profile.json").read_text(encoding="utf-8-sig"))["sha256"]["train.csv"]
    return read_split("train")[1]
