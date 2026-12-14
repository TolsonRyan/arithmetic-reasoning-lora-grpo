"""Independent on-policy GRPO comparator using the original course scalar reward."""
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

from experiments.round3_common import digest,get_model,prompt,write
from experiments.round4_train import token_logps
from experiments.round5_lab import family,partitions
from experiments.round6_data import read_jsonl
from experiments.round7_bank import BANK,FORMS,PARENT,PARENT_HASH,ROOT,TARGET
from reward import arithmetic_reward,parse_answer
from transformers import set_seed
import torch


def online(seed):
    assert digest(PARENT/"adapter_model.safetensors")==PARENT_HASH
    allowed={r["id"]:r for r in partitions()[0]}
    originals=read_jsonl(BANK/"natural.jsonl")
    pools=defaultdict(list)
    for item in originals:
        row=allowed[item["id"]]
        assert item["correct"]==(parse_answer(item["completion"])==int(row["answer"]))
        pools[family(row)].append(row)
        if not item["correct"] and family(row)==TARGET:
            pools["miss"].append(row)
    # Rotate through the actual mistakes without replacement. Also include uniform target and routine rehearsal.
    rng=random.Random(787)
    hard=pools["miss"].copy()
    rng.shuffle(hard)
    schedule=[]
    for step in range(18):
        first=hard[step%len(hard)] if hard else rng.choice(pools[TARGET])
        second=rng.choice([r for r in pools[TARGET] if r["id"]!=first["id"]])
        schedule.append([first,second,rng.choice(pools[FORMS[step%5]])])
    set_seed(seed)
    model,tok=get_model(PARENT,train=True)
    params=[p for p in model.parameters() if p.requires_grad]
    teacher={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    def reference(**kwargs):
        return torch.func.functional_call(model,teacher,(),kwargs,strict=False)
    dest=ROOT/"models"/f"online_s{seed}"
    dest.mkdir(parents=True,exist_ok=False)
    count,beta,lr=6,.04,8e-6
    write(dest/"config.json",dict(seed=seed,steps=len(schedule),lr=lr,group=count,beta=beta,temperature=1.,
         init_sha256=PARENT_HASH,source_sha256=digest(Path(__file__)),bank_sha256=digest(BANK/"manifest.json"),
         reward_sha256=digest(Path("reward.py")),logps_source=digest(Path("experiments/round4_train.py")),
         schedule=[[r["id"] for r in rows] for rows in schedule],trainable=995328,
         method="on-policy GRPO, one update per batch, original course final reward, frozen guard reference"))
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    eos=model.generation_config.eos_token_id
    endings=torch.tensor([eos] if isinstance(eos,int) else eos,device=model.device)
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    hist=[]
    with (dest/"rollouts.jsonl").open("x",encoding="utf8") as fp:
        for step,rows in enumerate(schedule,1):
            batch=[r for r in rows for _ in range(count)]
            x=tok([prompt(tok,r["expression"],"first") for r in batch],return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
            with torch.no_grad():
                seq=model.generate(**x,do_sample=True,temperature=1.,top_p=1.,top_k=0,max_new_tokens=128,
                                   use_cache=True,pad_token_id=tok.pad_token_id)
            gen=seq[:,x.input_ids.shape[1]:]
            end=torch.isin(gen,endings)
            valid=(end.cumsum(1)-end.long())==0
            mask=torch.cat((x.attention_mask,valid.long()),1)
            texts=tok.batch_decode(gen,skip_special_tokens=True)
            rewards=arithmetic_reward(texts,[r["answer"] for r in batch])
            rv=torch.tensor(rewards,device=model.device).reshape(-1,count)
            adv=((rv-rv.mean(1,keepdim=True))/(rv.std(1,keepdim=True)+1e-4)).flatten()
            for row,t,reward,a in zip(batch,texts,rewards,adv.tolist(),strict=True):
                fp.write(json.dumps(dict(step=step,id=row["id"],completion=t,reward=reward,advantage=a))+"\n")
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"]=lr*(.2+.8*(1+math.cos(math.pi*(step-1)/len(schedule)))/2)
            kl_sum=loss_sum=0.
            for j in range(0,len(batch),2):
                sl=slice(j,j+2)
                with torch.no_grad():
                    ref=token_logps(reference,seq[sl],mask[sl],gen.shape[1])
                logp=token_logps(model,seq[sl],mask[sl],gen.shape[1])
                ratio=(logp-logp.detach()).exp()
                gain=adv[sl,None]
                pg=-torch.minimum(ratio*gain,ratio.clamp(.8,1.2)*gain)
                delta=ref-logp
                kl=delta.exp()-delta-1
                weight=valid[sl]/valid[sl].sum(1,keepdim=True)/len(batch)
                loss=((pg+beta*kl)*weight).sum()
                loss.backward()
                kl_sum+=(kl.detach()*weight).sum().item()
                loss_sum+=loss.item()
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite online gradient")
            opt.step()
            hist.append(dict(step=step,reward=rv.mean().item(),exact=(rv==1.).float().mean().item(),
                             mixed_groups=int((rv.std(1)>0).sum()),kl=kl_sum,loss=loss_sum,seconds=time.monotonic()-start))
            write(dest/"history.json",hist)
            fp.flush()
            if step%3==0:
                print(dest.name,step,flush=True)
    model.save_pretrained(dest/"adapter")
    tok.save_pretrained(dest/"adapter")
    write(dest/"stats.json",dict(steps=len(hist),rollouts=len(hist)*3*count,seconds=time.monotonic()-start,
         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,gpu=torch.cuda.get_device_name(),
         adapter_sha256=digest(dest/"adapter/adapter_model.safetensors")))
