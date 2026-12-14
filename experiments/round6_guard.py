"""Rehearse previously successful choices whose margin has fallen on official training prefixes."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

from experiments.round3_common import digest,get_model,write
from experiments.round6_data import FORMS,ROOT,PROBE,read_json,read_jsonl,training_data
from experiments.round6_forks import BANK
from experiments.round6_reference import FrozenSplit
from experiments.round6_replay import last_logits
from transformers import set_seed
import torch
import torch.nn.functional as F


def margins(logits,sites):
    ix=torch.arange(len(sites),device=logits.device)
    return logits[ix,[s["tokens"][s["correct"].index(True)] for s in sites]]-logits[ix,[s["tokens"][s["correct"].index(False)] for s in sites]]


def train(a):
    set_seed(a.seed);rng=random.Random(a.seed)
    model,tok=get_model(a.init,train=True);old=FrozenSplit(model)
    rows,_=training_data();eligible={r["id"] for r in rows}
    cases=read_jsonl(BANK/"branches.jsonl")
    ids=[i for i,c in enumerate(cases) if sum(c["correct"])==1]
    decks=defaultdict(list);info={}
    tic=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for j in range(0,len(ids),8):
            indices=ids[j:j+8];sites=[cases[i] for i in indices];ctx=[s["context"] for s in sites]
            start=margins(last_logits(model,ctx,tok),sites).tolist()
            before=margins(last_logits(old,ctx,tok),sites).tolist()
            for i,prior,current in zip(indices,before,start):
                s=cases[i];assert s["id"] in eligible
                # Current near-boundary choices get priority; old-correct choices get extra priority when weakened.
                risk=-max(-5,min(8,current))+.75*max(0,min(5,prior-current))*(prior>0)
                info[i]=dict(old=prior,initial=current,risk=risk);decks[s["form"]].append(i)
    high={f:sorted(items,key=lambda i:-info[i]["risk"])[:max(8,len(items)//3)] for f,items in decks.items()}
    dest=ROOT/"models"/a.name;dest.mkdir(parents=True,exist_ok=False)
    write(dest/"margin_survey.json",info)
    write(dest/"config.json",dict(method="drift rehearsal",seed=a.seed,init=str(a.init),init_sha256=digest(a.init/"adapter_model.safetensors"),
           trainable=995328,lr=a.lr,steps=a.steps,source_sha256=digest(Path(__file__)),bank_sha256=digest(PROBE/"manifest.json"),
           fork_sha256=digest(BANK/"branches.jsonl"),train_sha256=digest(Path("train.csv")),anchor_weight=.8))
    params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    hist=[]
    with (dest/"updates.jsonl").open("x",encoding="utf8") as fp:
        for step in range(1,a.steps+1):
            opt.zero_grad(set_to_none=True);pl=kl_sum=0.
            opt.param_groups[0]["lr"]=a.lr*(.20+.80*(1+math.cos(math.pi*(step-1)/a.steps))/2)
            for forms in (FORMS[:3],FORMS[3:]):
                focus=[rng.choice(high[f]) for f in forms]
                sites=[cases[i] for i in focus];ctx=[s["context"] for s in sites]
                student=margins(last_logits(model,ctx,tok),sites)
                target=student.new_tensor([min(3.5,max(1.3,info[i]["old"],info[i]["initial"])) for i in focus])
                pref=F.softplus(target-student).sum()/6;pref.backward();pl+=pref.item()
                # Distribution retention uses training prefixes where frozen split favored the successful digit.
                anchor_ids=[rng.choice([i for i in decks[f] if info[i]["old"]>0]) for f in forms]
                anchors=[cases[i]["context"] for i in anchor_ids]
                teacher=last_logits(old,anchors,tok).softmax(-1)
                student_logp=last_logits(model,anchors,tok).log_softmax(-1)
                kl=F.kl_div(student_logp,teacher,reduction="batchmean")/2;(.8*kl).backward();kl_sum+=kl.item()
                for kind,ixs in [("fork",focus),("anchor",anchor_ids)]:
                    for i in ixs:fp.write(json.dumps(dict(step=step,kind=kind,case=i,id=cases[i]["id"]))+"\n")
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("nonfinite guard gradient")
            opt.step();hist.append(dict(step=step,loss=pl+.8*kl_sum,preference=pl,anchor_kl=kl_sum,seconds=time.monotonic()-tic))
            if step%12==0 or step==a.steps:
                fp.flush();write(dest/"history.json",hist);print(a.name,step,flush=True)
    model.save_pretrained(dest/"adapter");tok.save_pretrained(dest/"adapter")
    write(dest/"stats.json",dict(steps=a.steps,rollouts=0,seconds=time.monotonic()-tic,gpu=torch.cuda.get_device_name(),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,trainable=995328))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--init",type=Path,default=ROOT/"models/replay/adapter")
    p.add_argument("--seed",type=int,default=719);p.add_argument("--steps",type=int,default=72)
    p.add_argument("--lr",type=float,default=1.4e-5);train(p.parse_args())
