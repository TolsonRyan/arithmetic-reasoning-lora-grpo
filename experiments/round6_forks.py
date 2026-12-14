"""Mine two policy-proposed work digits at uncertain positions of genuine train trajectories."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest,get_model,prompt,ranked,write
from experiments.round6_data import FORMS,PROBE,ROOT,START,TARGET,family,read_json,read_jsonl,training_data
from experiments.round6_reference import FrozenSplit
from experiments.round6_replay import FINAL,last_logits
from reward import parse_answer
from transformers import set_seed
import torch
import torch.nn.functional as F

BANK=ROOT/"fork_bank"


@torch.no_grad()
def mine():
    rows,traces=training_data()
    model,tok=get_model(START);set_seed(683)
    rows_to_probe=[]
    for form,quota in zip(FORMS,[32,32,88,48,72,125]):
        available=[r for r in rows if family(r)==form]
        ordered=ranked(available,"r6-fork")
        ordered.sort(key=lambda r:not any(not t["correct"] for t in traces[r["id"]]))
        rows_to_probe.extend(ordered[:quota])
    BANK.mkdir(parents=True,exist_ok=False)
    digits=tok.convert_tokens_to_ids(list("0123456789"))
    core=model.get_base_model()
    digit_weights=core.lm_head.weight[digits]
    tic=time.monotonic();torch.cuda.reset_peak_memory_stats();summary=Counter()
    with (BANK/"branches.jsonl").open("x",encoding="utf8") as output:
        for start in range(0,len(rows_to_probe),12):
            batch=rows_to_probe[start:start+12];encoded=[];metadata=[]
            for r in batch:
                text=traces[r["id"]][0]["completion"];stem=tok.encode(prompt(tok,r["expression"],"first"),add_special_tokens=False)
                enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
                encoded.append(stem+enc.input_ids);options=defaultdict(list)
                work=FINAL.split(text,maxsplit=1)[0]
                for m in re.finditer(r"=\s*([0-9]+)",work):
                    line=work[work.rfind("\n",0,m.start())+1:m.start()].strip()
                    field=line.split(":",1)[0].lower() if ":" in line else "equation"
                    key=("partial" if field in ("tens","ones") else "end" if field in ("subtract","product")
                         else "other")
                    if field=="shift":continue
                    for j,(lo,hi) in enumerate(enc.offset_mapping):
                        if m.start(1)<=lo<hi<=m.end(1) and enc.input_ids[j] in digits:
                            options[key].append((j,field))
                metadata.append((r,stem,enc.input_ids,options))
            xy=tok.pad({"input_ids":encoded},padding=True,return_tensors="pt").to("cuda")
            pos=xy.attention_mask.cumsum(1).sub(1).clamp_min(0)
            hidden=core.model(input_ids=xy.input_ids,attention_mask=xy.attention_mask,position_ids=pos,use_cache=False).last_hidden_state
            scores=F.linear(hidden,digit_weights).float()
            cases=[]
            for idx,(r,stem,tail,options) in enumerate(metadata):
                offset=xy.input_ids.shape[1]-len(encoded[idx])+len(stem)-1
                for category,places in options.items():
                    indices=[j+offset for j,field in places]
                    top=scores[idx,indices].topk(2)
                    gaps=top.values[:,0]-top.values[:,1];selected=int(gaps.argmin())
                    j,field=places[selected]
                    case=dict(id=r["id"],form=family(r),category=category,field=field,
                        stem_length=len(stem),context=stem+tail[:j],gap=float(gaps[selected]),
                        tokens=[digits[i] for i in top.indices[selected].tolist()])
                    cases.append(case)
            inputs=[c["context"]+[t] for c in cases for t in c["tokens"]]
            tails=[]
            for p in range(0,len(inputs),24):
                chunks=inputs[p:p+24];xy=tok.pad({"input_ids":chunks},padding=True,return_tensors="pt").to("cuda")
                remaining=max(1,max(128-(len(x)-cases[(p+i)//2]["stem_length"]) for i,x in enumerate(chunks)))
                seq=model.generate(**xy,do_sample=False,max_new_tokens=remaining,pad_token_id=tok.pad_token_id,use_cache=True)
                tails.extend(seq[:,xy.input_ids.shape[1]:].tolist())
            lookup={r["id"]:int(r["answer"]) for r in batch}
            for i,case in enumerate(cases):
                completions=[tok.decode((inputs[2*i+h][case["stem_length"]:]+tails[2*i+h])[:128],skip_special_tokens=True) for h in (0,1)]
                preds=[parse_answer(t) for t in completions]
                good=[p==lookup[case["id"]] for p in preds]
                case.update(completions=completions,predictions=preds,correct=good)
                output.write(json.dumps(case)+"\n");summary[case["form"]+"/sites"]+=1
                if sum(good)==1:summary[case["form"]+"/mixed"]+=1
            output.flush()
    write(BANK/"manifest.json",dict(stats=summary,official_rows=len(rows_to_probe),ids=[r["id"] for r in rows_to_probe],
          train_sha256=digest(Path("train.csv")),parent_sha256=digest(START/"adapter_model.safetensors"),
          source_sha256=digest(Path(__file__)),branches_sha256=digest(BANK/"branches.jsonl"),
          seconds=time.monotonic()-tic,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))


def train(a):
    set_seed(a.seed);rng=random.Random(a.seed);model,tok=get_model(a.init,train=True);ref=FrozenSplit(model)
    rows,traces=training_data();by={r["id"]:r for r in rows};decks=defaultdict(list);anchors=defaultdict(list)
    bank=read_json(BANK/"manifest.json")
    assert digest(BANK/"branches.jsonl")==bank["branches_sha256"]
    cases=read_jsonl(BANK/"branches.jsonl")
    for i,c in enumerate(cases):
        r=by[c["id"]]
        ok=[parse_answer(t)==int(r["answer"]) for t in c["completions"]]
        assert ok==c["correct"] and family(r)==c["form"]
        if sum(ok)==1:decks[c["form"]].append(i)
    for r in rows:
        k=r["id"];t=traces[k][0]
        if not t["correct"]:continue
        stem=tok.encode(prompt(tok,r["expression"],"first"),add_special_tokens=False)
        ids=tok.encode(t["completion"],add_special_tokens=False)
        digit_positions=[j for j,x in enumerate(tok.convert_ids_to_tokens(ids)) if x.isascii() and x.isdigit()]
        anchors[family(r)].append((k,stem,ids,digit_positions+[0,max(0,len(ids)-2)]))
    params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    out=ROOT/"models"/a.name;out.mkdir(parents=True,exist_ok=False)
    write(out/"config.json",dict(method="fork outcome preference",seed=a.seed,init=str(a.init),init_sha256=digest(a.init/"adapter_model.safetensors"),
        trainable=995328,lr=a.lr,steps=a.steps,source_sha256=digest(Path(__file__)),bank_sha256=digest(PROBE/"manifest.json"),
        fork_sha256=bank["branches_sha256"],train_sha256=digest(Path("train.csv")),anchor_weight=1.5))
    tic=time.monotonic();torch.cuda.reset_peak_memory_stats();hist=[]
    with (out/"updates.jsonl").open("x",encoding="utf8") as f:
        for step in range(1,a.steps+1):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"]=a.lr*(.2+.8*(1+math.cos(math.pi*(step-1)/a.steps))/2)
            pg=reg=0.
            # Two independent small microbatches for identical effective coverage at lower VRAM.
            for forms in [FORMS[:3],FORMS[3:]]:
                indices=[];anchor_ctx=[]
                for form in forms:
                    if decks[form]:indices.append(rng.choice(decks[form]))
                    k,stem,body,positions=rng.choice(anchors[form]);j=rng.choice(positions);anchor_ctx.append(stem+body[:j])
                    f.write(json.dumps(dict(step=step,kind="anchor",id=k,position=j))+"\n")
                if indices:
                    chosen=[cases[i] for i in indices];contexts=[c["context"] for c in chosen]
                    idx=torch.arange(len(chosen),device="cuda")
                    yes=[c["tokens"][c["correct"].index(True)] for c in chosen]
                    no=[c["tokens"][c["correct"].index(False)] for c in chosen]
                    teacher=last_logits(ref,contexts,tok)
                    student=last_logits(model,contexts,tok)
                    margin=student[idx,yes]-student[idx,no]
                    old=teacher[idx,yes]-teacher[idx,no]
                    # Give fewer updates to choices the frozen reference already separates confidently.
                    weight=.3+torch.sigmoid(-old/2)
                    contrast=(weight*F.softplus(-.65*(margin-old))).sum()/6
                    contrast.backward();pg+=contrast.item()
                    for i in indices:f.write(json.dumps(dict(step=step,kind="fork",case=i,id=cases[i]["id"]))+"\n")
                teacher=last_logits(ref,anchor_ctx,tok).softmax(-1)
                student=last_logits(model,anchor_ctx,tok).log_softmax(-1)
                kl=F.kl_div(student,teacher,reduction="batchmean")/2
                (1.5*kl).backward();reg+=kl.item()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("nonfinite fork gradient")
            opt.step();hist.append(dict(step=step,loss=pg+1.5*reg,preference=pg,anchor_kl=reg,seconds=time.monotonic()-tic))
            if step%12==0 or step==a.steps:
                f.flush();write(out/"history.json",hist);print(a.name,step,flush=True)
    model.save_pretrained(out/"adapter");tok.save_pretrained(out/"adapter")
    write(out/"stats.json",dict(steps=a.steps,rollouts=0,seconds=time.monotonic()-tic,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        gpu=torch.cuda.get_device_name(),trainable=995328))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["mine","train"]);p.add_argument("name",nargs="?")
    p.add_argument("--init",type=Path,default=ROOT/"models/replay/adapter");p.add_argument("--seed",type=int,default=691)
    p.add_argument("--steps",type=int,default=72);p.add_argument("--lr",type=float,default=1.7e-5)
    a=p.parse_args();mine() if a.mode=="mine" else train(a)
