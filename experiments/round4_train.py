"""Single-update, on-policy GRPO. Optionally concentrate policy credit on self-sampled product digits."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

from experiments.round3_common import censor, digest, get_model, probability, prompt, write
from experiments.round4_data import PARENTS, ROOT, TARGET, family, pools, proposal, schedule
from reward import INVALID, parse_answer
import torch
from transformers import set_seed


def digit_overlap(pred, gold):
    if pred == INVALID or (pred < 0) != (gold < 0):
        return 0.
    p, g = str(abs(pred)), str(abs(gold))
    width = max(len(p),len(g))
    p,g = p.rjust(width,"?"),g.rjust(width,"!")
    # The unit is usually already correct. Higher final-answer digits supply partial credit.
    weights = [1.] * (width-1) + [.15]
    return sum(w*(a==b) for w,a,b in zip(weights,p,g))/sum(weights)


def first_digit_positions(tok, ids, text, hit):
    if hit is None:
        return []
    encoded = tok(text,return_offsets_mapping=True,add_special_tokens=False)
    start,end = hit.span(3)
    if ids[:len(encoded.input_ids)] == encoded.input_ids:
        return [i for i,(a,b) in enumerate(encoded.offset_mapping)
                if a>=start and b<=end and text[a:b].isdigit()]
    # Byte-level tokenization can have multiple equivalent encodings. Map the original generated pieces.
    pieces = tok.convert_ids_to_tokens(ids)
    offset=0
    positions=[]
    for i,piece in enumerate(pieces):
        if piece in tok.all_special_tokens: break
        # ASCII digits tokenize separately in Qwen. Count UTF-8 bytes for the original byte-level BPE.
        n=len(piece)
        if piece.isascii() and piece.isdigit() and offset>=len(text[:start].encode()) and offset+n<=len(text[:end].encode()):
            positions.append(i)
        offset+=n
    return positions


def token_logps(model, ids, mask, completion_width):
    pos=mask.cumsum(-1).sub(1).clamp_min(0)
    logits=model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,
                 logits_to_keep=completion_width+1).logits[:,:-1,:]
    # Only convert one row of vocabulary logits to float at a time.
    return torch.stack([torch.log_softmax(x.float(),dim=-1).gather(-1,y[:,None]).squeeze(-1)
                        for x,y in zip(logits,ids[:,-completion_width:])])


def fit(a):
    init=Path("round3/models")/PARENTS[a.parent][0]/"adapter" if a.init is None else a.init
    cue=PARENTS[a.parent][1]
    out=ROOT/"models"/a.name
    rows,screen=pools()
    out.mkdir(parents=True,exist_ok=False)
    set_seed(a.seed)
    model,tok=get_model(init,train=True)
    params=[p for p in model.parameters() if p.requires_grad]
    for p in params: p.data=p.data.float()
    model.eval()  # No dropout. Gradients are explicitly enabled in the policy update.
    model.config.use_cache=False
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.)
    batches=list(schedule(rows,a.steps,a.data_seed))
    write(out/"config.json",dict(vars(a),init=str(init),cue=cue,train_sha256=digest(Path("train.csv")),
          init_sha256=digest(init/"adapter_model.safetensors"),trainable_parameters=sum(p.numel() for p in params),
          base_revision=model.config._commit_hash,group_size=a.group,groups_per_step=4,beta=a.beta,
          cap=a.cap,temperature=1.,top_p=1.,top_k=0,screen_ids=[r["id"] for r in screen],
          schedule=[[r["id"] for r in b] for b in batches],source={n:digest(Path("experiments")/n)
            for n in ["round4_data.py","round4_train.py","round3_common.py"]}))
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else eos
    history=[]
    with (out/"rollouts.jsonl").open("w",encoding="utf8") as fp:
        for step,groups in enumerate(batches,1):
            batch=[r for r in groups for _ in range(a.group)]
            stems=[prompt(tok,r["expression"],cue) for r in batch]
            inputs=tok(stems,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
            with torch.no_grad():
                seq=model.generate(**inputs,do_sample=True,temperature=1.,top_k=0,top_p=1.,
                                   max_new_tokens=a.cap,use_cache=True,pad_token_id=tok.pad_token_id)
            resp=seq[:,inputs.input_ids.shape[1]:]
            end=torch.isin(resp,torch.tensor(eos,device=resp.device))
            valid=(end.cumsum(1)-end.long())==0
            attention=torch.cat([inputs.attention_mask,valid.long()],dim=1)
            texts=tok.batch_decode(resp,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            gold=[int(r["answer"]) for r in batch]
            pred=[parse_answer(t) for t in texts]
            matches=[proposal(r,t) for r,t in zip(batch,texts)]
            traces=[censor(t[:m.end()],y) if m is not None else "" for t,m,y in zip(texts,matches,gold)]
            # Compare only original expressions, generated first equations and the supplied final answers.
            # Repeated samples with identical prefixes share an evaluation.
            inputs_p=list(dict.fromkeys((s,t,y) for s,t,y in zip(stems,traces,gold) if t))
            blanks=list(dict.fromkeys((s,"",y) for s,t,y in inputs_p))
            keys=blanks+inputs_p
            probs={}
            for k in range(0,len(keys),16):
                chunk=keys[k:k+16]
                probs.update(zip(chunk,probability(model,tok,*zip(*chunk)),strict=True))
            rewards=[]
            weight=valid.float()
            weight/=weight.sum(1,keepdim=True)
            raw_ids=resp.tolist()
            for i,(r,s,t,m,tr,y,p) in enumerate(zip(batch,stems,texts,matches,traces,gold,pred)):
                delta=probs[(s,tr,y)]-probs[(s,"",y)] if tr else 0.
                partial=digit_overlap(p,y)
                reward=1. if p==y else (.08*(p!=INVALID)+.26*partial+.26*delta)
                rewards.append(reward)
                locs=first_digit_positions(tok,raw_ids[i],t,m)
                if a.focus and locs:
                    digit_weights=weight.new_ones(len(locs))
                    if len(locs)>1: digit_weights[-1]=.15
                    digit_weights/=digit_weights.sum()
                    weight[i]*=1.-a.focus
                    weight[i,locs]+=a.focus*digit_weights
                fp.write(json.dumps(dict(step=step,id=r["id"],completion=t,prediction=p,correct=p==y,
                      proposal=m[3] if m else None,digit_tokens=locs,
                      clipped=not bool(end[i].any()),partial=partial,p_delta=delta,reward=reward))+"\n")
            fp.flush()
            rv=weight.new_tensor(rewards).view(-1,a.group)
            adv=((rv-rv.mean(1,keepdim=True))/(rv.std(1,keepdim=True)+1e-4)).flatten()
            lr=a.lr*(.25+.75*(1+math.cos(math.pi*(step-1)/a.steps))/2)
            for g in opt.param_groups: g["lr"]=lr
            opt.zero_grad(set_to_none=True)
            losses=[]; kls=[]
            for j in range(0,len(batch),a.micro):
                sl=slice(j,j+a.micro)
                x,mask=seq[sl],attention[sl]
                with torch.no_grad(),model.disable_adapter():
                    ref=token_logps(model,x,mask,resp.shape[1])
                logp=token_logps(model,x,mask,resp.shape[1])
                # One on-policy epoch per group. Ratio equals one at this update; its gradient carries the advantage.
                ratio=(logp-logp.detach()).exp()
                adv_chunk=adv[sl,None]
                pg=-torch.minimum(ratio*adv_chunk,ratio.clamp(.8,1.2)*adv_chunk)
                d=ref-logp
                kl=d.exp()-d-1
                kl_mean=((kl*valid[sl]).sum(1)/valid[sl].sum(1)).sum()/len(batch)
                loss=(pg*weight[sl]).sum()/len(batch)+a.beta*kl_mean
                loss.backward()
                losses.append(loss.item()); kls.append(kl_mean.item())
                del logp,loss,kl,pg,ratio,ref,d
            gn=torch.nn.utils.clip_grad_norm_(params,1.)
            if not torch.isfinite(gn): raise FloatingPointError("Non-finite policy gradient")
            opt.step()
            h=dict(step=step,reward=rv.mean().item(),exact=sum(p==y for p,y in zip(pred,gold))/len(batch),
                   mixed_groups=sum(0<sum(x==y for x,y in zip(pred[j:j+a.group],gold[j:j+a.group]))<a.group
                                    for j in range(0,len(batch),a.group)),
                   diverse_product_groups=sum(len({m[3] for m in matches[j:j+a.group] if m})>1
                                              for j in range(0,len(batch),a.group)),
                   loss=sum(losses),kl=sum(kls),lr=lr,grad_norm=float(gn),seconds=time.monotonic()-start)
            history.append(h)
            if step%6==0 or step==a.steps:
                write(out/"history.json",history)
                print(a.name,step,round(h["seconds"],1),round(h["reward"],3),flush=True)
    model.save_pretrained(out/"adapter"); tok.save_pretrained(out/"adapter")
    write(out/"stats.json",dict(steps=a.steps,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),
          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
          trainable_parameters=sum(p.numel() for p in params),rollouts=a.steps*4*a.group))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name"); p.add_argument("--parent",choices=PARENTS,default="fixed")
    p.add_argument("--init",type=Path); p.add_argument("--focus",type=float,default=.8)
    p.add_argument("--steps",type=int,default=60); p.add_argument("--seed",type=int,default=101)
    p.add_argument("--data-seed",type=int,default=109); p.add_argument("--group",type=int,default=6)
    p.add_argument("--cap",type=int,default=80); p.add_argument("--lr",type=float,default=4e-5)
    p.add_argument("--beta",type=float,default=.003); p.add_argument("--micro",type=int,default=4)
    fit(p.parse_args())
