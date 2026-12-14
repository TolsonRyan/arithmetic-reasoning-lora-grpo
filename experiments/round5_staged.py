"""Scaffold fading with string-copy consistency and final-outcome GRPO, only on official train rows."""
import argparse
import json
import math
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest,family,get_model,prompt,write
from experiments.round4_train import token_logps
from experiments.round5_lab import ROOT,TARGET,partitions
from experiments.round5_train import plan,reward_for,focus_positions
from reward import INVALID,parse_answer
import torch
from transformers import set_seed

PAT=re.compile(r"(?im)^\s*(Tens|Shift|Ones|Product|Subtract):\s*(\d+)\s*([*×+\-])\s*(\d+)\s*=\s*([-+]?\d+)\b")


def copy_reward(row,text):
    # Compare strings copied from the question / previous model outputs; never compute an RHS.
    if family(row)!=TARGET:return 0.
    a,b,z=re.findall(r"\d+",row["expression"])
    seen={};hits=0
    for field,lhs,op,rhs,value in PAT.findall(text):
        key=field.lower()
        if key in seen:continue
        expected={"tens":(a,"*",b[0]),"shift":(seen.get("tens"),"*","10"),
                  "ones":(a,"*",b[-1]),"product":(seen.get("shift"),"+",seen.get("ones")),
                  "subtract":(seen.get("product"),"-",z)}[key]
        hits+=((lhs,op.replace("×","*"),rhs)==expected)
        seen[key]=value
    pred=parse_answer(text)
    hits+=pred!=INVALID and str(pred)==seen.get("subtract")
    return hits/6


def train(a):
    out=ROOT/"models"/a.name;out.mkdir(parents=True,exist_ok=False)
    rows,_,_=partitions();schedule=list(plan(rows,a.steps,a.data_seed))
    bankpath=ROOT/"layout_bank/rows.jsonl"
    bank={r["id"]:r["work"] for r in map(json.loads,bankpath.read_text().splitlines())}
    assert set(bank)=={r["id"] for r in rows if family(r)==TARGET}
    set_seed(a.seed);rng=random.Random(a.data_seed+5)
    model,tok=get_model(a.init,train=True);params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    cfg=dict(method="GRPO copy and fade",init=str(a.init),init_sha256=digest(a.init/"adapter_model.safetensors"),
       train_sha256=digest(Path("train.csv")),source_sha256=digest(Path(__file__)),bank_sha256=digest(bankpath),
       seed=a.seed,data_seed=a.data_seed,steps=a.steps,group=6,lr=a.lr,beta=.003,cap=128,
       trainable_parameters=sum(p.numel() for p in params),schedule=[[r["id"] for r in b] for b in schedule])
    write(out/"config.json",cfg);hist=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
    with (out/"rollouts.jsonl").open("x",encoding="utf8") as f:
        for step,b in enumerate(schedule,1):
            rows2=[];prefixes=[]
            for idx,r in enumerate(b):
                guide=""
                if idx!=0 and family(r)==TARGET and rng.random()<max(0.,1-(step-1)/(.72*a.steps)):
                    work=bank[r["id"]];key=rng.choice(["Tens:","Shift:","Ones:","Product:"])
                    guide=work[:work.index(key)+len(key)]+" "
                rows2.extend([r]*6);prefixes.extend([guide]*6)
            inp=tok([prompt(tok,r["expression"],"first")+g for r,g in zip(rows2,prefixes)],padding=True,
                    add_special_tokens=False,return_tensors="pt").to("cuda")
            with torch.no_grad():
                seq=model.generate(**inp,do_sample=True,temperature=1.,top_k=0,top_p=1.,max_new_tokens=128,
                                   use_cache=True,pad_token_id=tok.pad_token_id)
            resp=seq[:,inp.input_ids.shape[1]:];end=torch.isin(resp,resp.new_tensor(eos))
            valid=end.cumsum(1)-end.long()==0;attn=torch.cat([inp.attention_mask,valid.long()],1)
            texts=tok.batch_decode(resp,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            w=valid.float();w/=w.sum(1,keepdim=True);rr=[];ok=[];copy=[]
            for j,(r,g,t,ids) in enumerate(zip(rows2,prefixes,texts,resp.tolist())):
                p=parse_answer(g+t);y=int(r["answer"]);c=copy_reward(r,g+t)
                reward=reward_for(p,y)+.3*c
                pos=focus_positions(r,t,tok,ids)
                if pos:
                    ix,v=zip(*pos);v=w.new_tensor(v);w[j]*=.6;w[j,list(ix)]+=.4*v/v.sum()
                rr.append(reward);ok.append(p==y);copy.append(c)
                f.write(json.dumps(dict(id=r["id"],step=step,guide=g,generated=t,completion=g+t,prediction=p,
                                        correct=p==y,copy=c,reward=reward))+"\n")
            f.flush()
            rv=w.new_tensor(rr).view(-1,6);adv=((rv-rv.mean(1,keepdim=True))/(rv.std(1,keepdim=True)+1e-4)).flatten()
            opt.param_groups[0]["lr"]=a.lr*(.25+.75*(1+math.cos(math.pi*(step-1)/a.steps))/2)
            opt.zero_grad(set_to_none=True);kls=0.
            for j in range(0,len(rr),2):
                s=slice(j,j+2)
                with torch.no_grad(),model.disable_adapter():ref=token_logps(model,seq[s],attn[s],resp.shape[1])
                lp=token_logps(model,seq[s],attn[s],resp.shape[1]);ratio=(lp-lp.detach()).exp();ad=adv[s,None]
                pg=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad)
                d=ref-lp;kl=((d.exp()-d-1)*valid[s]).sum(1)/valid[s].sum(1)
                loss=((pg*w[s]).sum()+.003*kl.sum())/len(rr);loss.backward();kls+=kl.sum().item()/len(rr)
                del ratio,ad,pg,lp,d,kl,loss
            gn=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(gn):raise FloatingPointError("non-finite GRPO gradient")
            opt.step();hist.append(dict(step=step,reward=rv.mean().item(),copy=sum(copy)/len(copy),exact=sum(ok)/len(ok),
                               kl=kls,guided=sum(bool(g) for g in prefixes),seconds=time.monotonic()-start))
            if step%6==0 or step==a.steps:write(out/"history.json",hist);print(a.name,step,round(hist[-1]["seconds"],1),flush=True)
    model.save_pretrained(out/"adapter");tok.save_pretrained(out/"adapter")
    write(out/"stats.json",dict(steps=a.steps,rollouts=24*a.steps,seconds=time.monotonic()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
        trainable_parameters=sum(p.numel() for p in params),gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--init",type=Path,default=ROOT/"models/syntax/adapter")
    p.add_argument("--seed",type=int,default=241);p.add_argument("--data-seed",type=int,default=227)
    p.add_argument("--steps",type=int,default=24);p.add_argument("--lr",type=float,default=2.5e-5)
    train(p.parse_args())
