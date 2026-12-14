"""GRPO on the supplied final labels. Apply additional credit at the tens place and in partial rows."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest,get_model,prompt,write
from experiments.round4_data import TARGET,family,nonzero,proposal
from experiments.round4_train import first_digit_positions,token_logps,digit_overlap
from experiments.round5_lab import ROOT,START,partitions
from reward import INVALID,parse_answer
import torch
from transformers import set_seed


def plan(rows,steps,seed):
    rng=random.Random(seed);pools=defaultdict(list)
    lookup={r["id"]:r for r in rows}
    noisy=set()
    for line in Path("round4/models/fixed_focus/rollouts.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r["id"] in lookup and not r["correct"]:noisy.add(r["id"])
    for r in rows:
        form=family(r);key=("nz" if nonzero(r) else "zero") if form==TARGET else form
        pools[key].append(r)
        if form!=TARGET and r["id"] in noisy:pools["noisy"].append(r)
    decks={}
    def take(k):
        if not decks.get(k):decks[k]=rng.sample(pools[k],len(pools[k]))
        return decks[k].pop()
    others=sorted({family(r) for r in rows}-{TARGET})
    for i in range(steps):
        yield [take("nz"),take("nz"),take("zero" if i%6==0 else "nz"),
               take("noisy" if i%4==3 and pools["noisy"] else others[i%5])]


FIELD=re.compile(r"(?im)^\s*(Tens|Ones|Shift|Product|Subtract):[^\r\n=]{1,40}=\s*([-+]?\d+)\b")


def focus_positions(row,text,tok,token_ids):
    if family(row)!=TARGET:return []
    matches=list(FIELD.finditer(text))
    m=proposal(row,text)
    if not matches and m:
        locs=first_digit_positions(tok,token_ids,text,m)
        return [(i,.12 if j==len(locs)-1 else 3. if j==len(locs)-2 else 1.) for j,i in enumerate(locs)]
    if not matches:return []
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    if token_ids[:len(enc.input_ids)]!=enc.input_ids:return []
    weights=[]
    for hit in matches:
        lo,hi=hit.span(2)
        positions=[i for i,(a,b) in enumerate(enc.offset_mapping) if lo<=a<b<=hi and text[a:b].isdigit()]
        scale={"tens":1.5,"ones":1.2,"shift":.8,"product":2.,"subtract":.5}[hit[1].lower()]
        for j,pos in enumerate(positions):
            weights.append((pos,scale*(2.4 if j==len(positions)-2 else .3 if j==len(positions)-1 else 1.)/len(positions)))
    return weights


def reward_for(pred,label):
    if pred==label:return 1.
    if pred==INVALID:return 0.
    overlap=digit_overlap(pred,label)
    closeness=1/(1+abs(pred-label)/35)
    return .12+.20*overlap+.24*closeness


def fit(a):
    rows,monitor,confirm=partitions();batches=list(plan(rows,a.steps,a.data_seed))
    out=ROOT/"models"/a.name;out.mkdir(parents=True,exist_ok=False)
    set_seed(a.seed);model,tok=get_model(a.init,train=True);params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    cfg=dict(method="GRPO",init=str(a.init),init_sha256=digest(a.init/"adapter_model.safetensors"),
       train_sha256=digest(Path("train.csv")),source_sha256=digest(Path(__file__)),seed=a.seed,data_seed=a.data_seed,
       lr=a.lr,steps=a.steps,group=a.group,beta=.003,focus=.78,cap=128,temperature=1,clip=.2,
       trainable_parameters=sum(p.numel() for p in params),schedule=[[r["id"] for r in b] for b in batches],
       monitor_ids=[r["id"] for r in monitor],confirm_ids=[r["id"] for r in confirm])
    write(out/"config.json",cfg)
    eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
    start=time.monotonic();hist=[];torch.cuda.reset_peak_memory_stats()
    with (out/"rollouts.jsonl").open("x",encoding="utf8") as f:
        for step,b in enumerate(batches,1):
            batch=[r for r in b for _ in range(a.group)]
            inputs=tok([prompt(tok,r["expression"],"first") for r in batch],padding=True,add_special_tokens=False,
                       return_tensors="pt").to("cuda")
            with torch.no_grad():
                seq=model.generate(**inputs,do_sample=True,temperature=1.,top_k=0,top_p=1.,max_new_tokens=128,
                                   use_cache=True,pad_token_id=tok.pad_token_id)
            resp=seq[:,inputs.input_ids.shape[1]:];ends=torch.isin(resp,resp.new_tensor(eos))
            valid=ends.cumsum(1)-ends.long()==0
            mask=torch.cat([inputs.attention_mask,valid.long()],1)
            texts=tok.batch_decode(resp,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            weight=valid.float();weight/=weight.sum(1,keepdim=True)
            rewards=[];goods=[]
            for j,(r,t,ids) in enumerate(zip(batch,texts,resp.tolist())):
                y=int(r["answer"]);pred=parse_answer(t);reward=reward_for(pred,y);rewards.append(reward);goods.append(pred==y)
                pos=focus_positions(r,t,tok,ids)
                if pos:
                    weight[j]*=.22
                    ix,ws=zip(*pos);ws=weight.new_tensor(ws);weight[j,list(ix)]+=.78*ws/ws.sum()
                f.write(json.dumps(dict(id=r["id"],step=step,completion=t,prediction=pred,correct=pred==y,reward=reward,
                                        focus_positions=pos,clipped=not bool(ends[j].any())))+"\n")
            f.flush()
            rv=weight.new_tensor(rewards).reshape(-1,a.group)
            adv=((rv-rv.mean(1,keepdim=True))/(rv.std(1,keepdim=True)+1e-4)).flatten()
            lr=a.lr*(.25+.75*(1+math.cos(math.pi*(step-1)/a.steps))/2)
            opt.param_groups[0]["lr"]=lr;opt.zero_grad(set_to_none=True)
            kl_sum=0.;loss_sum=0.
            for j in range(0,len(batch),3):
                s=slice(j,j+3)
                with torch.no_grad(),model.disable_adapter():
                    ref=token_logps(model,seq[s],mask[s],resp.shape[1])
                lp=token_logps(model,seq[s],mask[s],resp.shape[1]);d=ref-lp
                kl=((d.exp()-d-1)*valid[s]).sum(1)/valid[s].sum(1)
                ratio=(lp-lp.detach()).exp();ad=adv[s,None]
                pg=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad)
                loss=((weight[s]*pg).sum()+.003*kl.sum())/len(batch)
                loss.backward();kl_sum+=kl.sum().item()/len(batch);loss_sum+=loss.item()
                del lp,ref,d,kl,ratio,pg,loss
            gn=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(gn):raise FloatingPointError("non-finite GRPO gradient")
            opt.step()
            hist.append(dict(step=step,lr=lr,reward=rv.mean().item(),exact=sum(goods)/len(goods),
                mixed=sum(0<sum(goods[j:j+a.group])<a.group for j in range(0,len(goods),a.group)),
                kl=kl_sum,loss=loss_sum,grad_norm=float(gn),seconds=time.monotonic()-start))
            if step%6==0 or step==a.steps:
                write(out/"history.json",hist);print(a.name,step,round(hist[-1]["seconds"],1),flush=True)
    model.save_pretrained(out/"adapter");tok.save_pretrained(out/"adapter")
    write(out/"stats.json",dict(steps=a.steps,rollouts=a.steps*4*a.group,seconds=time.monotonic()-start,
      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
      trainable_parameters=sum(p.numel() for p in params),gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--init",type=Path,default=START)
    p.add_argument("--steps",type=int,default=30);p.add_argument("--seed",type=int,default=223)
    p.add_argument("--data-seed",type=int,default=227);p.add_argument("--group",type=int,default=6)
    p.add_argument("--lr",type=float,default=2.4e-5);fit(p.parse_args())
