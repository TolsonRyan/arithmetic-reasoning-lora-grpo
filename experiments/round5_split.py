"""Two outcome-derived GRPO advantages: before the model writes its difference, and after it."""
import argparse
import json
import math
from pathlib import Path
import re
import time

from experiments.round3_common import censor,digest,get_model,prompt,write
from experiments.round4_train import token_logps
from experiments.round5_boundary import final_prob
from experiments.round5_lab import ROOT,TARGET,family,partitions
from experiments.round5_staged import PAT,copy_reward
from experiments.round5_train import focus_positions,plan,reward_for
from reward import parse_answer
import torch
from transformers import set_seed


def split_point(row,text):
    if family(row)!=TARGET:return None
    work=re.split(r"(?im)^\s*FINAL\s*:",text,maxsplit=1)[0]
    # A generated sum must precede a subtraction using that very sum and the literal last input operand.
    product=None;z=re.findall(r"\d+",row["expression"])[-1]
    for m in PAT.finditer(work):
        field,l,op,r,out=m.groups()
        if field.lower()=="product" and op=="+":product=out
        if field.lower()=="subtract" and op=="-" and l==product and r==z:return m.start(5)
    return None


def normalize(reward):
    grouped=reward.view(-1,6)
    return ((grouped-grouped.mean(1,keepdim=True))/(grouped.std(1,keepdim=True)+1e-4)).flatten()


def train(a):
    dest=ROOT/"models"/a.name;dest.mkdir(parents=True,exist_ok=False)
    schedule=list(plan(partitions()[0],a.steps,307))
    set_seed(a.seed);model,tok=get_model(a.init,train=True);params=[p for p in model.parameters() if p.requires_grad]
    for p in params:p.data=p.data.float()
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0)
    write(dest/"config.json",dict(method="split-outcome-GRPO",init=str(a.init),init_sha256=digest(a.init/"adapter_model.safetensors"),
          source_sha256=digest(Path(__file__)),train_sha256=digest(Path("train.csv")),seed=a.seed,data_seed=307,steps=a.steps,
          group=6,lr=a.lr,cap=128,temperature=1.,beta=.003,trainable_parameters=sum(p.numel() for p in params),
          schedule=[[r["id"] for r in g] for g in schedule]))
    eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos
    start=time.monotonic();hist=[];torch.cuda.reset_peak_memory_stats()
    with (dest/"rollouts.jsonl").open("x",encoding="utf8") as f:
        for step,group in enumerate(schedule,1):
            batch=[r for r in group for _ in range(6)]
            stems=[prompt(tok,r["expression"],"first") for r in batch]
            inp=tok(stems,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
            with torch.no_grad():
                seq=model.generate(**inp,do_sample=True,top_p=1.,top_k=0,temperature=1.,max_new_tokens=128,use_cache=True,pad_token_id=tok.pad_token_id)
            resp=seq[:,inp.input_ids.shape[1]:];end=torch.isin(resp,resp.new_tensor(eos));valid=end.cumsum(1)-end.long()==0
            attn=torch.cat([inp.attention_mask,valid.long()],1)
            texts=tok.batch_decode(resp,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            cuts=[split_point(r,t) for r,t in zip(batch,texts)]
            keys=[(s+censor(t[:cut].rstrip()+" ",int(r["answer"])),int(r["answer"])) if cut else None for s,t,cut,r in zip(stems,texts,cuts,batch)]
            cache=final_prob(model,tok,list(dict.fromkeys(k for k in keys if k)))
            early=torch.zeros_like(resp,dtype=torch.float);late=valid.float();late/=late.sum(1,keepdim=True)
            workings=[];outcomes=[];exact=[];ids=resp.tolist()
            for i,(r,t,k,cut) in enumerate(zip(batch,texts,keys,cuts)):
                pred=parse_answer(t);gold=int(r["answer"]);rv=reward_for(pred,gold)
                pv=cache[k][0] if k else 0.;copy=copy_reward(r,t)
                work=.68*pv+.20*rv+.12*copy
                enc=tok(t,add_special_tokens=False,return_offsets_mapping=True) if cut else None
                aligned=bool(enc and ids[i][:len(enc.input_ids)]==enc.input_ids)
                if aligned:
                    last=next((j for j,(l,h) in enumerate(enc.offset_mapping) if h>cut),len(enc.input_ids))
                    if 0<last<int(valid[i].sum()):
                        early[i,:last]=.25/last
                        pos=[(j,w) for j,w in focus_positions(r,t,tok,ids[i]) if j<last]
                        if pos:
                            ix,w=zip(*pos);w=early.new_tensor(w);early[i,list(ix)]+=.75*w/w.sum()
                        else:early[i,:last]=1/last
                        late[i,:last]=0;late[i]/=late[i].sum()
                        early[i]*=.62;late[i]*=.38
                workings.append(work);outcomes.append(rv);exact.append(pred==gold)
                f.write(json.dumps(dict(id=r["id"],step=step,completion=t,prediction=pred,correct=pred==gold,reward=rv,
                         work_reward=work,boundary_probability=pv,copy=copy,boundary_found=bool(cut),split_applied=bool(early[i].sum())))+"\n")
            f.flush();wf=normalize(early.new_tensor(workings))[:,None];tf=normalize(late.new_tensor(outcomes))[:,None]
            token_adv=early*wf+late*tf
            opt.param_groups[0]["lr"]=a.lr*(.25+.75*(1+math.cos(math.pi*(step-1)/a.steps))/2)
            opt.zero_grad(set_to_none=True);kls=0.
            for j in range(0,len(batch),2):
                s=slice(j,j+2)
                with torch.no_grad(),model.disable_adapter():ref=token_logps(model,seq[s],attn[s],resp.shape[1])
                lp=token_logps(model,seq[s],attn[s],resp.shape[1]);rat=(lp-lp.detach()).exp();adv=token_adv[s]
                pg=-torch.minimum(rat*adv,rat.clamp(.8,1.2)*adv)
                d=ref-lp;kl=((d.exp()-d-1)*valid[s]).sum(1)/valid[s].sum(1)
                loss=(pg.sum()+.003*kl.sum())/len(batch);loss.backward()
                kls+=kl.sum().item()/len(batch);del lp,ref,rat,pg,d,kl,loss
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):raise FloatingPointError("non-finite split update")
            opt.step();hist.append(dict(step=step,reward=sum(outcomes)/len(batch),work_reward=sum(workings)/len(batch),
                       exact=sum(exact)/len(batch),kl=kls,seconds=time.monotonic()-start))
            if step%6==0 or step==a.steps:write(dest/"history.json",hist);print(a.name,step,round(hist[-1]["seconds"],1),flush=True)
    model.save_pretrained(dest/"adapter");tok.save_pretrained(dest/"adapter")
    write(dest/"stats.json",dict(steps=a.steps,rollouts=24*a.steps,seconds=time.monotonic()-start,
           peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
           trainable_parameters=sum(p.numel() for p in params),gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--init",type=Path,required=True)
    p.add_argument("--seed",type=int,default=311);p.add_argument("--steps",type=int,default=36);p.add_argument("--lr",type=float,default=1.8e-5)
    train(p.parse_args())
