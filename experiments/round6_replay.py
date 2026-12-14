"""Outcome preferences, official terminal-answer rehearsal, and frozen-parent retention."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest,get_model,prompt,write
from experiments.round6_data import FORMS,PROBE,ROOT,START,TARGET,family,read_jsonl,training_data
from experiments.round6_reference import FrozenSplit
from reward import parse_answer
import torch
import torch.nn.functional as F
from transformers import set_seed

ARCHIVE=Path("round5/models/split/rollouts.jsonl")
FINAL=re.compile(r"(?im)^\s*FINAL\s*:")


def decks(tok):
    rows,traces=training_data()
    allowed={r["id"]:r for r in rows}
    for arc in read_jsonl(ARCHIVE):
        row=allowed[arc["id"]]
        assert parse_answer(arc["completion"])==arc["prediction"]
        traces[row["id"]].append(arc)
    sources={kind:defaultdict(list) for kind in ("answer","branch","anchor")}
    evidence=[]
    for row in rows:
        k=row["id"];f=family(row);y=str(int(row["answer"]))
        stem=prompt(tok,row["expression"],"first")
        stem_ids=tok.encode(stem,add_special_tokens=False)
        candidates=list(dict.fromkeys(t["completion"] for t in traces[k]))
        good=[t for t in candidates if parse_answer(t)==int(y)]
        bad=[t for t in candidates if parse_answer(t)!=int(y)]
        examples=[]
        def add(kind,context,pos,neg=-1):
            item=(kind,k,context,pos,neg)
            sources[kind][f].append(item)
        # The only exact numerical labels used by this objective are digits of this row's official FINAL.
        contexts=[]
        for t in good:
            marker=FINAL.search(t)
            if not marker:continue
            work=t[:marker.start()]
            eq=re.search(r"=\s*("+re.escape(y)+r")(?!\d)[^\d=]*$",work)
            if eq:
                contexts.append(work[:eq.start(1)])
            if not contexts:
                contexts.append(t[:marker.end()]+" ")
        if f in FORMS[:3]:
            contexts.append(" calculate:\n"+row["expression"]+" = ")
        for prefix in list(dict.fromkeys(contexts))[:4]:
            prefix_ids=tok.encode(prefix,add_special_tokens=False)
            digits=tok.encode(y,add_special_tokens=False)
            for i,token in enumerate(digits):
                add("answer",stem_ids+prefix_ids+digits[:i],token)
        good_ids=[tok.encode(t,add_special_tokens=False) for t in good[:12]]
        bad_ids=[tok.encode(t,add_special_tokens=False) for t in bad[:16]]
        seen=set()
        for hi in good_ids:
            for low in bad_ids:
                j=next((ix for ix,(a,b) in enumerate(zip(hi,low)) if a!=b),None)
                if j is None:continue
                a,b=tok.convert_ids_to_tokens([hi[j],low[j]])
                if not (a.isascii() and a.isdigit() and b.isascii() and b.isdigit()):continue
                pair=(tuple(hi[:j]),hi[j],low[j])
                if pair not in seen:
                    seen.add(pair);add("branch",stem_ids+hi[:j],hi[j],low[j])
        if good_ids and traces[k][0]["correct"]:
            enc=tok(good[0],add_special_tokens=False,return_offsets_mapping=True)
            digits=[i for i,(lo,hi) in enumerate(enc.offset_mapping) if good[0][lo:hi].strip().isdigit()]
            selected=set(digits[::max(1,len(digits)//5)][:6]+[max(0,len(enc.input_ids)-2),0])
            for j in sorted(selected):
                add("anchor",stem_ids+enc.input_ids[:j],-1)
        evidence.append(dict(id=k,form=f,success=len(good),failure=len(bad),branch_pairs=len(seen),terminal_contexts=len(contexts)))
    return sources,evidence


def last_logits(model,contexts,tok):
    x=tok.pad({"input_ids":contexts},padding=True,return_tensors="pt").to("cuda")
    pos=x.attention_mask.cumsum(1).sub(1).clamp_min(0)
    return model(**x,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,-1].float()


def train(a):
    set_seed(a.seed);rng=random.Random(a.seed)
    model,tok=get_model(a.init,train=True);teacher=FrozenSplit(model)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    source,evidence=decks(tok)
    out=ROOT/"models"/a.name;out.mkdir(parents=True,exist_ok=False)
    write(out/"evidence.json",evidence)
    sizes={k:{f:len(v) for f,v in fs.items()} for k,fs in source.items()}
    write(out/"config.json",dict(method="outcome preference and terminal replay",seed=a.seed,init=str(a.init),
          init_sha256=digest(a.init/"adapter_model.safetensors"),trainable=995328,lr=a.lr,steps=a.steps,
          anchor_weight=a.anchor,branch_weight=.6,source_sha256=digest(Path(__file__)),sizes=sizes,
          bank_sha256=digest(PROBE/"manifest.json"),train_sha256=digest(Path("train.csv")),
          archive_sha256=digest(ARCHIVE),reference=str(START)))
    history=[];tic=time.monotonic();torch.cuda.reset_peak_memory_stats()
    rotation=[TARGET,"N * N",TARGET,"(N - N) * N","N + N * N","N - N","N + N"]
    with (out/"updates.jsonl").open("x",encoding="utf8") as log:
        for step in range(1,a.steps+1):
            batch=[]
            for kind in ("answer","branch","anchor"):
                for j in range(7):
                    form=rotation[(step+j)%7]
                    if not source[kind][form]:
                        form=rng.choice([f for f,items in source[kind].items() if items])
                    batch.append(rng.choice(source[kind][form]))
            contexts=[item[2] for item in batch]
            with torch.no_grad():
                ref=last_logits(teacher,contexts,tok)
            logits=last_logits(model,contexts,tok)
            gold=torch.tensor([x[3] for x in batch[:7]],device="cuda")
            terminal=F.cross_entropy(logits[:7],gold)
            ix=torch.arange(7,14,device="cuda")
            good=[x[3] for x in batch[7:14]];bad=[x[4] for x in batch[7:14]]
            margin=(logits[ix,good]-logits[ix,bad])-(ref[ix,good]-ref[ix,bad])
            pref=F.softplus(-margin).mean()
            anchor=F.kl_div(logits[14:].log_softmax(-1),ref[14:].softmax(-1),reduction="batchmean")
            loss=terminal+.6*pref+a.anchor*anchor
            opt.param_groups[0]["lr"]=a.lr*(.20+.80*(1+math.cos(math.pi*(step-1)/a.steps))/2)
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("nonfinite replay gradient")
            opt.step()
            for kind,k,ctx,p,n in batch:
                log.write(json.dumps(dict(step=step,kind=kind,id=k,context=ctx,positive=p,negative=n))+"\n")
            history.append(dict(step=step,loss=loss.item(),terminal=terminal.item(),preference=pref.item(),
                                anchor_kl=anchor.item(),seconds=time.monotonic()-tic))
            if step%12==0 or step==a.steps:
                log.flush();write(out/"history.json",history);print(a.name,step,flush=True)
    model.save_pretrained(out/"adapter");tok.save_pretrained(out/"adapter")
    write(out/"stats.json",dict(steps=a.steps,rollouts=0,seconds=time.monotonic()-tic,
          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
          gpu=torch.cuda.get_device_name(),trainable=995328))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--init",type=Path,default=START)
    p.add_argument("--steps",type=int,default=84);p.add_argument("--seed",type=int,default=631)
    p.add_argument("--lr",type=float,default=2.4e-5);p.add_argument("--anchor",type=float,default=2.0)
    train(p.parse_args())
