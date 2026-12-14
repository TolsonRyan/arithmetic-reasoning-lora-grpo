"""Score the supplied final answer before the policy writes its own last subtraction result."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean
import time

from experiments.round3_common import censor,digest,get_model,probability,prompt,write
from experiments.round4_data import family,proposal,TARGET
from experiments.round4_train import token_logps
from experiments.round5_lab import ROOT,START,partitions
from experiments.round5_train import plan,focus_positions,reward_for
from reward import parse_answer
import torch
from transformers import set_seed


def contexts(tok,row,text):
    p=proposal(row,text)
    if not p:return None
    work=re.split(r"(?im)^\s*FINAL\s*:",text,maxsplit=1)[0]
    prod=p[3].replace(",","")
    sub=re.findall(r"\d+",row["expression"])[-1]
    pat=r"(?<!\d)([\d,]+)\s*[-−]\s*(\d+)\s*=\s*"
    hit=next((m for m in re.finditer(pat,work[p.end():]) if m[1].replace(",","")==prod and m[2]==sub),None)
    if not hit:return None
    stem=prompt(tok,row["expression"],"first")
    boundary=work[:p.end()+hit.end()].rstrip()+" "
    y=int(row["answer"])
    # The scoring string ends immediately after the equals sign (and space); no generated result is retained.
    return stem+censor(boundary,y),stem,censor(work[:p.end()],y)


@torch.no_grad()
def final_prob(model,tok,pairs):
    cache={}
    for j in range(0,len(pairs),16):
        b=pairs[j:j+16];labels=[tok.encode(str(y),add_special_tokens=False) for _,y in b]
        ids=[tok.encode(c,add_special_tokens=False)+v for (c,_),v in zip(b,labels)]
        x=tok.pad({"input_ids":ids},padding=True,return_tensors="pt").to(model.device)
        pos=x.attention_mask.cumsum(1).sub(1).clamp_min(0)
        logits=model(**x,position_ids=pos,use_cache=False,logits_to_keep=max(map(len,labels))+1).logits.float()
        for i,v in enumerate(labels):
            logp=logits[i,-len(v)-1:-1].log_softmax(-1).gather(1,torch.tensor(v,device=model.device)[:,None]).squeeze(1)
            cache[b[i]]=(logp.mean().exp().item(),logp.cumsum(0).exp().mean().item())
    return cache


def probe():
    rows={r["id"]:r for r in partitions()[0]};model,tok=get_model(START)
    source=START.parent/"rollouts.jsonl";out=ROOT/"reward_probe";out.mkdir(exist_ok=False)
    entries=[]
    for r in map(json.loads,source.read_text().splitlines()):
        if r["id"] not in rows:continue
        row=rows[r["id"]]
        if family(row)!=TARGET:continue
        c=contexts(tok,row,r["completion"])
        if c:entries.append((r,c,int(row["answer"])))
    keys=list(dict.fromkeys((c[0],y) for r,c,y in entries));cache=final_prob(model,tok,keys)
    early_keys=list(dict.fromkeys((c[1],c[2],y) for r,c,y in entries));early={}
    for j in range(0,len(early_keys),16):
        b=early_keys[j:j+16];early.update(zip(b,probability(model,tok,*zip(*b)),strict=True))
    groups=defaultdict(lambda:defaultdict(list));counts=Counter()
    with (out/"scores.jsonl").open("x",encoding="utf8") as f:
        for r,c,y in entries:
            val,pre=cache[c[0],y];ep=early[c[1],c[2],y];p=r["proposal"]
            groups[(r["step"],r["id"])][p].append((ep,val,pre))
            f.write(json.dumps(dict(step=r["step"],id=r["id"],proposal=p,boundary=val,prefix=pre,early=ep))+"\n")
    # Audit only. The true product is never read by the trainer.
    for (_,k),vals in groups.items():
        a,b,_=map(int,re.findall(r"\d+",rows[k]["expression"]))
        right=str(a*b)
        if right not in vals:continue
        for v,z in vals.items():
            if v==right:continue
            for col,n in enumerate(["early","boundary","prefix"]):
                d=mean(x[col] for x in vals[right])-mean(x[col] for x in z)
                counts[n+("/win" if d>1e-7 else "/loss" if d< -1e-7 else "/tie")]+=1
    write(out/"summary.json",dict(trajectories=len(entries),groups=len(groups),rank=counts,source_sha256=digest(source),scorer=str(START)))
    print(counts,flush=True)


def train(a):
    out=ROOT/"models"/a.name;out.mkdir(parents=True,exist_ok=False)
    rows,_,_=partitions();batches=list(plan(rows,a.steps,227));set_seed(a.seed)
    model,tok=get_model(a.init,train=True);params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=2.4e-5,weight_decay=0.)
    write(out/"config.json",dict(method="boundary-GRPO",source_sha256=digest(Path(__file__)),train_sha256=digest(Path("train.csv")),
          init=str(a.init),init_sha256=digest(a.init/"adapter_model.safetensors"),seed=a.seed,data_seed=227,steps=a.steps,
          group=6,lr=2.4e-5,beta=.003,focus=.78,cap=128,trainable_parameters=sum(p.numel() for p in params),
          schedule=[[r["id"] for r in group] for group in batches]))
    eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
    start=time.monotonic();hist=[];torch.cuda.reset_peak_memory_stats()
    with (out/"rollouts.jsonl").open("x",encoding="utf8") as f:
        for step,grp in enumerate(batches,1):
            batch=[r for r in grp for _ in range(6)]
            inp=tok([prompt(tok,r["expression"],"first") for r in batch],padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
            with torch.no_grad():
                seq=model.generate(**inp,do_sample=True,top_p=1.,top_k=0,temperature=1.,max_new_tokens=128,use_cache=True,pad_token_id=tok.pad_token_id)
            resp=seq[:,inp.input_ids.shape[1]:];texts=tok.batch_decode(resp,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            ctx=[contexts(tok,r,t) if family(r)==TARGET else None for r,t in zip(batch,texts)]
            vals=final_prob(model,tok,list(dict.fromkeys((c[0],int(r["answer"])) for c,r in zip(ctx,batch) if c)))
            eos_mask=torch.isin(resp,resp.new_tensor(eos));valid=eos_mask.cumsum(1)-eos_mask.long()==0
            mask=torch.cat([inp.attention_mask,valid.long()],1);weight=valid.float();weight/=weight.sum(1,keepdim=True)
            rewards=[];correct=[]
            for j,(r,t,ids,c) in enumerate(zip(batch,texts,resp.tolist(),ctx)):
                p=parse_answer(t);y=int(r["answer"])
                bval,pval=vals[(c[0],y)] if c else (0.,0.)
                base=reward_for(p,y);rew=base if p==y else base+.28*bval+.08*pval
                rewards.append(rew);correct.append(p==y)
                places=focus_positions(r,t,tok,ids)
                if places:
                    ix,w=zip(*places);w=weight.new_tensor(w);weight[j]*=.22;weight[j,list(ix)]+=.78*w/w.sum()
                f.write(json.dumps(dict(step=step,id=r["id"],completion=t,prediction=p,correct=p==y,reward=rew,
                                        boundary=bval,prefix_probability=pval,matched=c is not None))+"\n")
            f.flush();rv=weight.new_tensor(rewards).view(-1,6);adv=((rv-rv.mean(1,keepdim=True))/(rv.std(1,keepdim=True)+1e-4)).flatten()
            opt.param_groups[0]["lr"]=2.4e-5*(.25+.75*(1+math.cos(math.pi*(step-1)/a.steps))/2);opt.zero_grad(set_to_none=True)
            kls=0.
            for j in range(0,len(batch),3):
                s=slice(j,j+3)
                with torch.no_grad(),model.disable_adapter():ref=token_logps(model,seq[s],mask[s],resp.shape[1])
                lp=token_logps(model,seq[s],mask[s],resp.shape[1]);d=ref-lp;ratio=(lp-lp.detach()).exp();ad=adv[s,None]
                pg=-torch.minimum(ratio*ad,ratio.clamp(.8,1.2)*ad)
                kl=((d.exp()-d-1)*valid[s]).sum(1)/valid[s].sum(1)
                loss=((weight[s]*pg).sum()+.003*kl.sum())/len(batch);loss.backward()
                kls+=kl.sum().item()/len(batch);del lp,ref,d,ratio,pg,kl,loss
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("non-finite boundary update")
            opt.step();hist.append(dict(step=step,reward=rv.mean().item(),exact=sum(correct)/len(correct),kl=kls,seconds=time.monotonic()-start))
            if step%6==0 or step==a.steps:write(out/"history.json",hist);print(a.name,step,round(hist[-1]["seconds"],1),flush=True)
    model.save_pretrained(out/"adapter");tok.save_pretrained(out/"adapter");write(out/"stats.json",dict(steps=a.steps,
       rollouts=24*a.steps,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),trainable_parameters=sum(p.numel() for p in params),
       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["probe","train"]);p.add_argument("name",nargs="?",default="boundary")
    p.add_argument("--init",type=Path,default=ROOT/"models/single/adapter");p.add_argument("--steps",type=int,default=30)
    p.add_argument("--seed",type=int,default=223);a=p.parse_args()
    probe() if a.mode=="probe" else train(a)
