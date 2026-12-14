"""Training-only partitions, precision controls, and isolated greedy evaluation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest, generate, get_model, prompt, ranked, write
from experiments.round4_data import TARGET, family, pair, pools, proposal
from research.profile_data import read_split
from reward import INVALID,parse_answer
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer

ROOT=Path("round5")
START=Path("round4/models/fixed_focus/adapter")
MODEL="Qwen/Qwen2.5-0.5B-Instruct"
REV="7ae557604adf67be50417f59c2c2f167def9a775"


def partitions():
    eligible,monitor=pools()
    target_pairs=sorted({pair(r) for r in eligible if family(r)==TARGET},
        key=lambda k:hashlib.sha256(("round5-confirm|"+"/".join(k)).encode()).digest())
    excluded=set(target_pairs[:38])
    confirm=[r for r in eligible if family(r)==TARGET and pair(r) in excluded]
    for form in sorted({family(r) for r in eligible}-{TARGET}):
        confirm.extend(ranked([r for r in eligible if family(r)==form],"r5-confirm")[:10])
    ids={r["id"] for r in confirm}
    train=[r for r in eligible if r["id"] not in ids]
    assert not {pair(r) for r in train if family(r)==TARGET}&{pair(r) for r in monitor+confirm if family(r)==TARGET}
    return train,monitor,confirm


def model_for(adapter,dtype):
    if dtype=="bf16":return get_model(adapter)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True,padding_side="left")
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.float32,
             attn_implementation="sdpa",local_files_only=True).to("cuda")
    model=PeftModel.from_pretrained(base,str(adapter)).eval()
    assert {p.dtype for p in model.parameters()}=={torch.float32}
    return model,tok


def measured_product(row,text):
    if family(row)!=TARGET:return None
    m=proposal(row,text)
    if m:return int(m[3].replace(",",""))
    work=re.split(r"(?im)^\s*FINAL\s*:",text,maxsplit=1)[0]
    m=re.search(r"(?im)^\s*Product:\s*\d+\s*\+\s*\d+\s*=\s*(\d+)\b",work)
    return int(m[1]) if m else None


def scores(rows,records):
    rec={r["id"]:r for r in records}
    assert len(rows)==len(rec)==len(records) and set(rec)=={r["id"] for r in rows}
    c=Counter()
    for row in rows:
        r=rec[row["id"]]; pred=parse_answer(r["completion"]);assert pred==r["prediction"]
        ok=pred==int(row["answer"])
        for group in ("all",family(row),row["difficulty"]):
            c[group+"/n"]+=1;c[group+"/correct"]+=ok;c[group+"/invalid"]+=pred==INVALID
        if family(row)==TARGET:
            # Labels for intermediate quantities are calculated here solely for *post-generation* diagnostics.
            a,b,z=map(int,re.findall(r"\d+",row["expression"]))
            p=measured_product(row,r["completion"]);good=p==a*b
            strata=["target","both_nonzero" if a%10 and b%10 else "zero",
                    "units_carry" if (a%10)*(b%10)>=10 else "no_units_carry"]
            for g in strata:
                c[g+"/n"]+=1;c[g+"/product"]+=good;c[g+"/final"]+=ok;c[g+"/found"]+=p is not None
                c[g+"/joint"]+=good and ok
                if p is not None and not good:
                    c[g+"/wrong_right_unit_wrong_tens"]+=p%10==(a*b)%10 and p//10%10!=(a*b)//10%10
                    c[g+"/correct_subtraction_on_wrong"]+=pred!=INVALID and pred==p-z
    return c


def evaluate(name,adapter,split,dtype="bf16",order="original",batch=8,root=None):
    folder=(root or ROOT/"eval")/name/(split+"_"+dtype+"_"+order+str(batch))
    dest=folder/"metrics.json"
    if dest.exists():
        m=json.loads(dest.read_text());assert m["adapter_sha256"]==digest(adapter/"adapter_model.safetensors")
        return m
    if split=="validation":rows=read_split("validation")[1]
    else:rows=partitions()[{"monitor":1,"confirm":2}[split]]
    sequence=list(rows)
    if order=="permuted":random.Random(503).shuffle(sequence)
    folder.mkdir(parents=True,exist_ok=False)
    model,tok=model_for(adapter,dtype)
    torch.cuda.reset_peak_memory_stats();tic=time.monotonic(); rec=[]
    with (folder/"records.jsonl").open("x",encoding="utf8") as f:
        for j in range(0,len(sequence),batch):
            chunk=sequence[j:j+batch]
            texts=generate(model,tok,[prompt(tok,r["expression"],"first") for r in chunk])
            for r,t in zip(chunk,texts,strict=True):
                entry=dict(id=r["id"],completion=t,prediction=parse_answer(t))
                rec.append(entry);f.write(json.dumps(entry)+"\n")
            f.flush()
    m=dict(adapter=str(adapter),adapter_sha256=digest(adapter/"adapter_model.safetensors"),split=split,
           dtype=dtype,order=order,batch=batch,cap=128,scores=scores(rows,rec),seconds=time.monotonic()-tic,
           peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,records_sha256=digest(folder/"records.jsonl"))
    write(dest,m);print(name,split,dtype,order,batch,[m["scores"][k] for k in ("all/correct","target/product","target/final")],flush=True)
    return m


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("adapter",type=Path)
    p.add_argument("--split",choices=["monitor","confirm","validation"],default="monitor")
    p.add_argument("--precision",choices=["bf16","fp32"],default="bf16")
    p.add_argument("--order",choices=["original","permuted"],default="original")
    p.add_argument("--batch",type=int,default=8)
    a=p.parse_args();evaluate(a.name,a.adapter,a.split,a.precision,a.order,a.batch)
