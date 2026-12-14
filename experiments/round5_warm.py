"""Official one-step answers and a numerical-label-free working layout for original compound rows."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import time

from experiments.round5_lab import ROOT,START,TARGET,partitions
from experiments.round3_common import digest,family,generate,get_model,prompt,ranked,write
from reward import parse_answer
import torch
import torch.nn.functional as F
from transformers import set_seed


def bank(init):
    rows=[r for r in partitions()[0] if family(r)==TARGET]
    out=ROOT/"layout_bank";out.mkdir(exist_ok=False)
    model,tok=get_model(init);start=time.monotonic();stats=Counter()
    with (out/"rows.jsonl").open("x",encoding="utf8") as f:
        for i in range(0,len(rows),16):
            batch=rows[i:i+16]
            stems=[prompt(tok,r["expression"],"first") for r in batch]
            operands=[re.findall(r"\d+",r["expression"]) for r in batch]
            suffix=[" split the multiplier."]*len(batch);values=[{} for _ in batch]; raws=[{} for _ in batch]
            # Original operand characters and verbatim previous proposals are the only variable numeric inputs.
            # Each RHS is sampled from the model (greedy), including the shift and the sum.
            for field in ("tens","shift","ones","product","subtract"):
                prefixes=[]
                for (a,b,z),v in zip(operands,values):
                    if field=="tens":s=f"\nTens: {a} * {b[0]} = "
                    elif field=="shift":s=f"\nShift: {v['tens']} * 10 = "
                    elif field=="ones":s=f"\nOnes: {a} * {b[-1]} = "
                    elif field=="product":s=f"\nProduct: {v['shift']} + {v['ones']} = "
                    else:s=f"\nSubtract: {v['product']} - {z} = "
                    prefixes.append(s)
                texts=generate(model,tok,[s+t+p for s,t,p in zip(stems,suffix,prefixes)],cap=10)
                for j,t in enumerate(texts):
                    m=re.match(r"^\s*([-+]?\d{1,7})(?![\d,])",t)
                    val=m[1] if m else "?"
                    values[j][field]=val;raws[j][field]=t
                    suffix[j]+=prefixes[j]+val
            final=generate(model,tok,[s+t+"\nFINAL: " for s,t in zip(stems,suffix)],cap=12)
            for r,w,v,raw,t in zip(batch,suffix,values,raws,final):
                text=w+"\nFINAL: "+t
                good=parse_answer(text)==int(r["answer"])
                stats["n"]+=1;stats["model_final_correct"]+=good
                f.write(json.dumps(dict(id=r["id"],work=w,values=v,raw=raw,final_raw=t,correct=good))+"\n")
            f.flush()
    write(out/"manifest.json",dict(init=str(init),init_sha256=digest(init/"adapter_model.safetensors"),
        seconds=time.monotonic()-start,counts=stats,source_sha256=digest(__file__ if isinstance(__file__,Path) else Path(__file__))))


def make_data(mode,tok):
    eligible,_,_=partitions()
    rowmap={r["id"]:r for r in eligible}
    data=[]
    def add(row,parts,tag):
        prefix=prompt(tok,row["expression"],"first");txt=prefix;spans=[]
        for segment,kind in parts:
            a=len(txt);txt+=segment;spans.append((a,len(txt),kind))
        enc=tok(txt,return_offsets_mapping=True,add_special_tokens=False)
        labels=[]
        for token,(lo,hi) in zip(enc.input_ids,enc.offset_mapping):
            kind=next((k for a,b,k in spans if a<=lo<hi<=b),None)
            visible=kind=="final" or (kind=="syntax" and not re.search(r"\d",txt[lo:hi]))
            labels.append(token if visible else -100)
        ids=enc.input_ids.copy()
        if parts[-1][1]=="final":
            ids.append(tok.eos_token_id);labels.append(tok.eos_token_id)
        assert any(v!=-100 for v in labels)
        data.append(dict(id=row["id"],ids=ids,labels=labels,tag=tag))
    for r in eligible:
        if family(r)!="N * N":continue
        add(r,[(" multiply:\n"+r["expression"]+" = ","syntax"),(r["answer"],"final"),
               ("\nFINAL: ","syntax"),(r["answer"],"final")],"official_single_multiply")
    archived=Path("round4/models/fixed_focus/rollouts.jsonl")
    replay={}
    for rec in map(json.loads,archived.read_text().splitlines()):
        key=rec["id"]
        if key not in rowmap or not rec["correct"] or key in replay:continue
        line=re.search(r"(?im)^\s*FINAL\s*:",rec["completion"])
        if line and parse_answer(rec["completion"])==int(rowmap[key]["answer"]):
            replay[key]=rec["completion"][:line.start()].rstrip()
    for key,work in replay.items():
        r=rowmap[key]
        add(r,[(work,None),("\nFINAL: ","syntax"),(r["answer"],"final")],"terminal_rehearsal")
    if mode=="layout":
        for rec in map(json.loads,(ROOT/"layout_bank/rows.jsonl").read_text().splitlines()):
            r=rowmap[rec["id"]];parts=[(rec["work"]+"\nFINAL: ","syntax")]
            if rec["correct"]:parts.append((r["answer"],"final"))
            add(r,parts,"masked_layout")
    return data


def warm(name,mode,init,seed,epochs):
    out=ROOT/"models"/name;out.mkdir(parents=True,exist_ok=False)
    set_seed(seed);model,tok=get_model(init,train=True)
    params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    data=make_data(mode,tok);rng=random.Random(seed)
    lr=1.5e-5 if mode=="single" else 5e-5
    cfg=dict(method="SFT",mode=mode,init=str(init),init_sha256=digest(init/"adapter_model.safetensors"),
        epochs=epochs,seed=seed,lr=lr,batch=8,source_sha256=digest(Path(__file__)),
        train_sha256=digest(Path("train.csv")),eligible_examples=len(data),counts=Counter(d["tag"] for d in data),
        examples=[(d["id"],d["tag"]) for d in data],trainable_parameters=sum(p.numel() for p in params))
    if mode=="layout":cfg["bank_sha256"]=digest(ROOT/"layout_bank/rows.jsonl")
    write(out/"config.json",cfg)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    hist=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        deck=rng.sample(data,len(data))
        for j in range(0,len(deck),8):
            b=deck[j:j+8];length=max(len(d["ids"]) for d in b)
            ids=torch.tensor([d["ids"]+[tok.pad_token_id]*(length-len(d["ids"])) for d in b],device="cuda")
            y=torch.tensor([d["labels"]+[-100]*(length-len(d["ids"])) for d in b],device="cuda")
            mask=torch.tensor([[1]*len(d["ids"])+[0]*(length-len(d["ids"])) for d in b],device="cuda")
            # Project only supervised states, avoiding a full sequence-by-vocabulary FP32 allocation.
            core=model.get_base_model()
            hs=core.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[:,:-1]
            targets=y[:,1:];keep=targets!=-100
            loss=F.cross_entropy(core.lm_head(hs[keep]).float(),targets[keep])
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("non-finite SFT update")
            opt.step()
            hist.append(dict(step=len(hist)+1,epoch=ep+1,loss=loss.item(),seconds=time.monotonic()-start))
        print(name,ep+1,len(hist),flush=True)
    model.save_pretrained(out/"adapter");tok.save_pretrained(out/"adapter")
    write(out/"history.json",hist);write(out/"stats.json",dict(steps=len(hist),seconds=time.monotonic()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu=torch.cuda.get_device_name(),trainable_parameters=sum(p.numel() for p in params)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["single","layout","bank"]);p.add_argument("name",nargs="?",default="single")
    p.add_argument("--init",type=Path,default=START);p.add_argument("--seed",type=int,default=211);p.add_argument("--epochs",type=int,default=1)
    a=p.parse_args()
    bank(a.init) if a.mode=="bank" else warm(a.name,a.mode,a.init,a.seed,a.epochs)
