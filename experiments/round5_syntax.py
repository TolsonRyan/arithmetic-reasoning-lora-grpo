"""Teach when to emit digits without specifying which digit belongs in any working cell."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest,family,get_model,prompt,ranked,write
from experiments.round5_lab import ROOT,TARGET,partitions
from reward import parse_answer
import torch
import torch.nn.functional as F
from transformers import set_seed


def build(tok):
    allowed={r["id"]:r for r in partitions()[0]};items=[]
    def add(r,work,gold,tag):
        parent=prompt(tok,r["expression"],"first")
        text=parent+work+"\nFINAL: ";boundary=len(text)
        if gold:text+=r["answer"]
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        ids=enc.input_ids.copy();labels=[];classes=[]
        for token,(a,b) in zip(ids,enc.offset_mapping,strict=True):
            is_work_digit=len(parent)<=a<b<=boundary and bool(re.search(r"\d",text[a:b]))
            # At work-digit positions the sole target is membership in the ten-token class.
            # The identity of the supplied or proposed digit is never used as a numerical CE target.
            labels.append(token if a>=len(parent) and not is_work_digit else -100)
            classes.append(is_work_digit)
        if gold:ids.append(tok.eos_token_id);labels.append(tok.eos_token_id);classes.append(False)
        items.append(dict(id=r["id"],ids=ids,labels=labels,classes=classes,tag=tag))
    for d in map(json.loads,(ROOT/"layout_bank/rows.jsonl").read_text().splitlines()):
        r=allowed[d["id"]]
        add(r,d["work"],d["correct"],"layout")
    archive=Path("round4/models/fixed_focus/rollouts.jsonl")
    # Additional archived trajectories *from allowed official training IDs only*. Use a matched First cue.
    archives=[archive,Path("round4/models/fixed_full/rollouts.jsonl"),Path("round3/models/retention/rollouts.jsonl")]
    replay=defaultdict(dict)
    for src in archives:
        for d in map(json.loads,src.read_text().splitlines()):
            k=d["id"]
            if k not in allowed:continue
            r=allowed[k];form=family(r)
            if form==TARGET or k in replay[form] or parse_answer(d["completion"])!=int(r["answer"]):continue
            m=re.search(r"(?im)^\s*FINAL\s*:",d["completion"])
            if m:replay[form][k]=d["completion"][:m.start()].rstrip()
    for form,group in replay.items():
        for k,w in group.items():add(allowed[k],w,True,"rehearsal")
    # For additional simple rows the only explicit numeric cross-entropy is the actual row's official answer.
    for form in ["N + N","N - N","N * N"]:
        for r in ranked([r for r in allowed.values() if family(r)==form and r["id"] not in replay[form]],"r5-normal")[:110]:
            add(r," calculate:\n"+r["expression"]+" = "+r["answer"],True,"single")
    return items,archives


def train(name,init,epochs,seed):
    dest=ROOT/"models"/name;dest.mkdir(parents=True,exist_ok=False)
    set_seed(seed);rng=random.Random(seed)
    model,tok=get_model(init,train=True)
    params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    items,archives=build(tok);digits=[tok.convert_tokens_to_ids(str(i)) for i in range(10)]
    cfg=dict(method="class-only SFT",init=str(init),init_sha256=digest(init/"adapter_model.safetensors"),
             source_sha256=digest(Path(__file__)),bank_sha256=digest(ROOT/"layout_bank/rows.jsonl"),
             train_sha256=digest(Path("train.csv")),archives={str(f):digest(f) for f in archives},
             seed=seed,epochs=epochs,batch=8,lr=4e-5,trainable_parameters=sum(p.numel() for p in params),
             counts=Counter(x["tag"] for x in items),examples=[(x["id"],x["tag"]) for x in items])
    write(dest/"config.json",cfg)
    opt=torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=0)
    start=time.monotonic();hist=[];torch.cuda.reset_peak_memory_stats()
    for epoch in range(epochs):
        deck=rng.sample(items,len(items))
        for j in range(0,len(deck),8):
            b=deck[j:j+8];width=max(len(d["ids"]) for d in b)
            def padded(k,pad):
                return torch.tensor([d[k]+[pad]*(width-len(d[k])) for d in b],device="cuda")
            ids=padded("ids",tok.pad_token_id);y=padded("labels",-100)[:,1:];c=padded("classes",False)[:,1:]
            mask=(torch.arange(width,device="cuda")[None,:]<torch.tensor([len(d["ids"]) for d in b],device="cuda")[:,None]).long()
            core=model.get_base_model()
            hs=core.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[:,:-1]
            chosen=(y!=-100)|c
            logits=core.lm_head(hs[chosen]).float()
            denom=logits.logsumexp(1);is_class=c[chosen]
            if is_class.any():
                classloss=(denom[is_class]-logits[is_class][:,digits].logsumexp(1)).sum()
            else:classloss=denom.new_zeros(())
            label=y[chosen][~is_class]
            identity=F.cross_entropy(logits[~is_class],label,reduction="sum")
            loss=(identity+classloss)/len(logits)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("non-finite class loss")
            opt.step();hist.append(dict(step=len(hist)+1,epoch=epoch+1,loss=loss.item(),
                                  digit_class_loss=classloss.item()/max(1,int(is_class.sum())),seconds=time.monotonic()-start))
        print(name,epoch+1,len(hist),flush=True)
    model.save_pretrained(dest/"adapter");tok.save_pretrained(dest/"adapter");write(dest/"history.json",hist)
    write(dest/"stats.json",dict(steps=len(hist),seconds=time.monotonic()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,gpu=torch.cuda.get_device_name(),trainable_parameters=sum(p.numel() for p in params)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--init",type=Path,default=ROOT/"models/single/adapter")
    p.add_argument("--epochs",type=int,default=2);p.add_argument("--seed",type=int,default=233)
    a=p.parse_args();train(a.name,a.init,a.epochs,a.seed)
