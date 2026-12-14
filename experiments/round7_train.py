"""Matched-budget ablations of offline preference learning, site replay and retention."""
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

from experiments.round7_bank import BANK, FORMS, PARENT, PARENT_HASH, ROOT, TARGET
from experiments.round3_common import digest, get_model, prompt, write
from experiments.round5_lab import family, partitions
from experiments.round6_data import read_json, read_jsonl
from reward import parse_answer
from transformers import set_seed
import torch
import torch.nn.functional as F


ARMS = {"joint": (1, 1, 1), "uniform_pair": (0, 1, 1), "uniform_site": (1, 0, 1),
        "no_kl": (1, 1, 0), "plain": (0, 0, 0)}
STEPS, LR, KL = 48, 9e-6, 1.5
SEEDS = (733, 751)
SLOTS = FORMS[:-1] + ["partial", "subtract", "joint_work"]


def fixed_logits(policy, contexts, tok, width):
    x = tok.pad({"input_ids": contexts}, padding="max_length", max_length=width, return_tensors="pt").to("cuda")
    assert x.input_ids.shape == (len(contexts), width)
    pos = x.attention_mask.cumsum(1).sub(1).clamp_min(0)
    return policy(**x, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def prepare(tok):
    source = read_json(BANK/"manifest.json")
    assert source["parent_sha256"] == PARENT_HASH == digest(PARENT/"adapter_model.safetensors")
    assert source["train_sha256"] == digest(Path("train.csv"))
    for name, expected in source["files"].items():
        assert digest(BANK/name) == expected
    rows = {r["id"]:r for r in partitions()[0]}
    cases = read_jsonl(BANK/"branches.jsonl")
    decks, anchors = defaultdict(list), defaultdict(list)
    for i, c in enumerate(cases):
        correct = [parse_answer(s) == int(rows[c["id"]]["answer"]) for s in c["completions"]]
        assert correct == c["correct"]
        if all(correct) or not any(correct):
            continue
        if c["form"] == TARGET:
            decks["joint_work"].append(i)
            if c["field"] in ("ones","tens"):
                decks["partial"].append(i)
            if c["field"] == "subtract":
                decks["subtract"].append(i)
        else:
            decks[c["form"]].append(i)
        good = max(v for v, yes in zip(c["logits"],correct) if yes)
        bad = max(v for v, yes in zip(c["logits"],correct) if not yes)
        c["risk"] = min(10., max(-10., bad-good)) + (2. if not c["natural_correct"] else 0.)
    for item in read_jsonl(BANK/"natural.jsonl"):
        row = rows[item["id"]]
        assert item["correct"] == (parse_answer(item["completion"]) == int(row["answer"]))
        if not item["correct"]:
            continue
        stem = tok.encode(prompt(tok,row["expression"],"first"),add_special_tokens=False)
        enc = tok(item["completion"],add_special_tokens=False)
        positions = [i for i,t in enumerate(tok.convert_ids_to_tokens(enc.input_ids)) if t in list("0123456789")]
        anchors[family(row)].append((row["id"],stem,enc.input_ids,positions))
    width = 8*math.ceil(max([len(c["context"]) for c in cases]+
                          [len(s)+len(b) for group in anchors.values() for _,s,b,_ in group])/8)
    if any(not decks[s] for s in SLOTS) or any(not anchors[f] for f in FORMS):
        raise ValueError(f"Missing groups: {[(s,len(decks[s])) for s in SLOTS]}")
    return cases, decks, anchors, width, source


def train(arm, seed):
    hard, risk, retain = ARMS[arm]
    name = f"{arm}_s{seed}"
    out = ROOT/"models"/name
    set_seed(seed)
    model,tok = get_model(PARENT,train=True)
    cases,decks,anchors,width,source = prepare(tok)
    high = {s:sorted(ids,key=lambda i:-cases[i]["risk"])[:max(1,(len(ids)+3)//4)] for s,ids in decks.items()}
    # Independent streams keep anchors exactly paired across ablations.
    site_rng, pair_rng, anchor_rng = [random.Random(seed+n) for n in (0,1000,2000)]
    schedule = []
    for t in range(STEPS):
        batch = []
        for j, slot in enumerate(SLOTS):
            # Half of all slots are uniform even when targeted replay is active.
            pool = high[slot] if risk and (t+j)%2==0 else decks[slot]
            i = site_rng.choice(pool)
            c = cases[i]
            good = [k for k, y in enumerate(c["correct"]) if y]
            bad = [k for k, y in enumerate(c["correct"]) if not y]
            pair = (pair_rng.choice(good),pair_rng.choice(bad))
            pos, neg = (min(good),min(bad)) if hard else pair
            form = slot if slot in FORMS else TARGET
            aid,stem,body,digits = anchor_rng.choice(anchors[form])
            # Include FINAL syntax and termination among natural-success retention contexts.
            apos = anchor_rng.choice(digits) if digits and (j+t)%3 else anchor_rng.randrange(max(0,len(body)-10),len(body)+1)
            batch.append(dict(case=i,id=c["id"],pos=pos,neg=neg,slot=slot,anchor=aid,
                              apos=apos,actx=stem+body[:apos]))
        schedule.append(batch)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"config.json",dict(arm=arm,seed=seed,steps=STEPS,lr=LR,kl=retain*KL,padding_width=width,
        method="offline outcome-labelled branch preference with optional Guard distribution KL",
        flags=dict(hard_pair=hard,risk_site=risk,retention=retain),init_sha256=PARENT_HASH,
        bank=source["files"],source_sha256=digest(Path(__file__)),slots=SLOTS,
        trainable=995328,positions_per_step=8,optimizer="AdamW, weight decay zero, clip 1, cosine to 0.2"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    # Reference is an immutable copy of the actual starting LoRA tensors, sharing the frozen base.
    ref_params = {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    def reference(**kwargs):
        return torch.func.functional_call(model,ref_params,(),kwargs,strict=False)
    hist = []
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (out/"updates.jsonl").open("x",encoding="utf8") as log:
        for step,batch in enumerate(schedule,1):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"]=LR*(.2+.8*(1+math.cos(math.pi*(step-1)/STEPS))/2)
            pref_value=kl_value=win_rate=0.
            for k in range(0,len(batch),2):
                sub=batch[k:k+2]
                selected=[cases[d["case"]] for d in sub]
                logits=fixed_logits(model,[c["context"] for c in selected],tok,width)
                ix=torch.arange(2,device="cuda")
                yes=[c["tokens"][d["pos"]] for c,d in zip(selected,sub)]
                no=[c["tokens"][d["neg"]] for c,d in zip(selected,sub)]
                margin=logits[ix,yes]-logits[ix,no]
                pref=F.softplus(2.5-margin).sum()/8
                pref.backward()
                pref_value+=pref.item()
                win_rate+=(margin.detach()>0).sum().item()/8
                ac=[d["actx"] for d in sub]
                with torch.no_grad():
                    target=fixed_logits(reference,ac,tok,width).softmax(-1)
                student=fixed_logits(model,ac,tok,width).log_softmax(-1)
                kl=F.kl_div(student,target,reduction="sum")/8
                (retain*KL*kl).backward()
                kl_value+=kl.item()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite gradient")
            opt.step()
            for d in batch:
                log.write(json.dumps({"step":step,**{k:v for k,v in d.items() if k!="actx"}})+"\n")
            hist.append(dict(step=step,preference=pref_value,anchor_kl=kl_value,
                             loss=pref_value+retain*KL*kl_value,winning_margin_rate=win_rate,
                             grad_norm=norm.item(),seconds=time.monotonic()-start))
            if step%12==0:
                write(out/"history.json",hist)
                log.flush()
                print(name,step,flush=True)
    model.save_pretrained(out/"adapter")
    tok.save_pretrained(out/"adapter")
    write(out/"stats.json",dict(seconds=time.monotonic()-start, steps=STEPS, preference_slots=STEPS*8,
          anchor_slots=STEPS*8, padded_forward_tokens=STEPS*8*width*3, padded_backward_tokens=STEPS*8*width*2,
          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30, gpu=torch.cuda.get_device_name(),
          adapter_sha256=digest(out/"adapter"/"adapter_model.safetensors")))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    train(a.arm,a.seed)
