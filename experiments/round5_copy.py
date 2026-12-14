"""Train operand copying using group rewards on sampled left-hand sides in the *original* question.

No reward inspects a newly calculated right-hand-side value. All allowed digit strings come
verbatim from the input expression, a constant in the layout, or the model's earlier work.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest,get_model,prompt,write
from experiments.round4_train import token_logps
from experiments.round5_lab import ROOT,TARGET,family,partitions
from experiments.round5_staged import PAT
import torch
from transformers import set_seed

NAMES=["Tens","Shift","Ones","Product","Subtract"]


def tasks():
    rows={r["id"]:r for r in partitions()[0] if family(r)==TARGET}
    bank=ROOT/"layout_bank/rows.jsonl";examples=[]
    for rec in map(json.loads,bank.read_text().splitlines()):
        r=rows[rec["id"]];a,b,z=re.findall(r"\d+",r["expression"]);seen={}
        for m in PAT.finditer(rec["work"]):
            field,left,op,right,value=m.groups()
            expected={"Tens":(a,"*",b[0]),"Shift":(seen.get("Tens"),"*","10"),
                      "Ones":(a,"*",b[-1]),"Product":(seen.get("Shift"),"+",seen.get("Ones")),
                      "Subtract":(seen.get("Product"),"-",z)}[field]
            if None not in expected:
                assert (left,op,right)==expected
                prefix=rec["work"][:m.start(2)]
                examples.append((r,prefix,field,expected))
            seen[field]=value
    return examples,bank


def copy_score(text,expected):
    lhs=text.split("=",1)[0]
    match=re.match(r"^\s*(\d+)\s*([*×+\-])\s*(\d+)\s*$",lhs)
    if not match or "=" not in text:return 0.
    left,op,right=match.groups()
    eq=[left==expected[0],op.replace("×","*")==expected[1],right==expected[2]]
    return .10+.30*eq[0]+.14*eq[1]+.30*eq[2]+.16*all(eq)


def train(a):
    dest=ROOT/"models"/a.name;dest.mkdir(parents=True,exist_ok=False)
    items,bank=tasks();by=defaultdict(list)
    for e in items:by[e[2]].append(e)
    set_seed(a.seed);rng=random.Random(a.seed)
    model,tok=get_model(a.init,train=True);params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.)
    write(dest/"config.json",dict(method="copy-GRPO",init=str(a.init),init_sha256=digest(a.init/"adapter_model.safetensors"),
          bank_sha256=digest(bank),source_sha256=digest(Path(__file__)),train_sha256=digest(Path("train.csv")),
          steps=a.steps,seed=a.seed,group=8,groups_per_step=6,cap=17,lr=a.lr,temperature=1.,beta=.003,
          trainable_parameters=sum(p.numel() for p in params)))
    start=time.monotonic();hist=[];torch.cuda.reset_peak_memory_stats()
    with (dest/"rollouts.jsonl").open("x",encoding="utf8") as f:
        for step in range(1,a.steps+1):
            groups=[rng.choice(by[k]) for k in (*NAMES,rng.choice(["Tens","Ones","Product"]))]
            batch=[x for x in groups for _ in range(8)]
            contexts=[prompt(tok,r["expression"],"first")+p for r,p,k,e in batch]
            inputs=tok(contexts,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
            with torch.no_grad():
                seq=model.generate(**inputs,do_sample=True,temperature=1.,top_p=1.,top_k=0,max_new_tokens=17,
                                   use_cache=True,pad_token_id=tok.pad_token_id)
            resp=seq[:,inputs.input_ids.shape[1]:];texts=tok.batch_decode(resp,skip_special_tokens=True)
            mask=torch.zeros_like(resp);scores=[];all_ids=resp.tolist()
            for i,((row,prefix,key,expected),t) in enumerate(zip(batch,texts)):
                n=0
                for token in tok.convert_ids_to_tokens(all_ids[i]):
                    if token in tok.all_special_tokens:break
                    n+=1
                    if "=" in token:break
                mask[i,:max(1,n)]=1
                val=copy_score(t,expected);scores.append(val)
                f.write(json.dumps(dict(step=step,id=row["id"],field=key,prefix=prefix,generated=t,
                                      expected_source_strings=expected,reward=val,active_tokens=max(1,n)))+"\n")
            f.flush()
            attn=torch.cat([inputs.attention_mask,mask],1);rv=mask.new_tensor(scores,dtype=torch.float).view(-1,8)
            adv=((rv-rv.mean(1,keepdim=True))/(rv.std(1,keepdim=True)+1e-4)).flatten()
            opt.param_groups[0]["lr"]=a.lr*(.3+.7*(1+math.cos(math.pi*(step-1)/a.steps))/2);opt.zero_grad(set_to_none=True)
            kls=0.
            for j in range(0,len(batch),6):
                s=slice(j,j+6)
                with torch.no_grad(),model.disable_adapter():ref=token_logps(model,seq[s],attn[s],resp.shape[1])
                lp=token_logps(model,seq[s],attn[s],resp.shape[1]);d=ref-lp;rat=(lp-lp.detach()).exp()
                kl=d.exp()-d-1;pg=-torch.minimum(rat*adv[s,None],rat.clamp(.8,1.2)*adv[s,None])
                weights=mask[s]/mask[s].sum(1,keepdim=True)
                loss=((pg+.003*kl)*weights).sum()/len(batch);loss.backward()
                kls+=(kl*weights).sum().item()/len(batch);del lp,kl,pg,rat,loss,d
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("non-finite copy update")
            opt.step();hist.append(dict(step=step,reward=rv.mean().item(),exact=sum(abs(x-1)<1e-5 for x in scores)/len(scores),
                                          kl=kls,seconds=time.monotonic()-start))
            if step%6==0 or step==a.steps:write(dest/"history.json",hist);print(a.name,step,round(hist[-1]["seconds"],1),flush=True)
    model.save_pretrained(dest/"adapter");tok.save_pretrained(dest/"adapter")
    write(dest/"stats.json",dict(steps=a.steps,rollouts=len(batch)*a.steps,seconds=time.monotonic()-start,
         gpu=torch.cuda.get_device_name(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
         peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,trainable_parameters=sum(p.numel() for p in params)))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--init",type=Path,default=ROOT/"models/syntax/adapter")
    p.add_argument("--seed",type=int,default=251);p.add_argument("--steps",type=int,default=48)
    p.add_argument("--lr",type=float,default=7e-5);train(p.parse_args())
