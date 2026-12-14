"""Verify second-round predictions and training provenance; keep round-one evidence immutable."""
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open

from experiments.compare import counts, paired, read_predictions
from research.profile_data import family, read_split
from reward import parse_answer


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint(path):
    weights=path/"adapter_model.safetensors"
    with safe_open(weights,framework="np") as store:
        tensors=[store.get_tensor(k) for k in store.keys()]
        assert all((".lora_A." in k or ".lora_B." in k) for k in store.keys())
        assert all(np.isfinite(t).all() for t in tensors)
        params=sum(t.size for t in tensors)
        assert 0<params<=1_000_000
    cfg=read(path/"adapter_config.json")
    assert cfg["base_model_name_or_path"]=="Qwen/Qwen2.5-0.5B-Instruct"
    return dict(parameters=params,sha256=sha(weights),rank=cfg["r"],targets=sorted(cfg["target_modules"]))


def rollouts(run, training):
    path=run/"rollouts.jsonl"
    if not path.is_file():
        return None
    cfg=read(run/"config.json")
    mix=cfg["mix"]
    eligible=set()
    if mix=="uniform":
        eligible=set(training)
    else:
        by_form=defaultdict(list)
        for key,row in training.items():
            by_form[family(row)].append(key)
        for form,ids in by_form.items():
            ids.sort(key=lambda key:hashlib.sha256(("round2|"+key).encode()).digest())
            if mix=="compound75":
                take=300 if form.count("N")==3 else 100
            elif mix=="hard50":
                take=300 if form=="N * N - N" else (100 if form.count("N")==3 else 34)
            else:
                raise ValueError(f"Unknown training mix {mix}")
            eligible.update(ids[:take])
    assert len(eligible)==cfg["eligible_rows"]
    assert hashlib.sha256("\n".join(k for k in training if k in eligible).encode()).hexdigest()==cfg["eligible_ids_sha256"]
    actual=run/"likelihood_reward.jsonl"
    records=[json.loads(s) for s in path.read_text().splitlines()]
    if actual.is_file():
        shaped=[json.loads(s) for s in actual.read_text().splitlines()]
        for r,t in zip(records,shaped,strict=True):
            assert (r["batch"],r["id"],r["reward"])==(t["batch"],t["id"],t["outcome"])
            expect=1. if r["correct"] else r["reward"]+0.25*(t["gold_with_work"]-t["gold_without_work"])
            assert np.isclose(expect,t["reward"])
            r["reward"]=t["reward"]
    totals=defaultdict(Counter)
    ids=[]
    for (_,row_id),group in itertools.groupby(records,key=lambda r:(r["batch"],r["id"])):
        ids.append(row_id)
        assert row_id in eligible
        entries=list(group)
        assert len(entries)==cfg["group_size"]
        ref=training[row_id]
        for r in entries:
            assert r["correct"]==(parse_answer(r["completion"])==int(ref["answer"]))
        c=sum(r["correct"] for r in entries)
        varied=len({r["reward"] for r in entries})>1
        form=family(ref)
        for key in ("all",form,"compound" if form.count("N")==3 else "single"):
            totals[key].update(groups=1,samples=len(entries),correct=c,any_correct=c>0,
                mixed=0<c<len(entries),varied=varied,all_wrong_varied=c==0 and varied,
                tokens=sum(r["tokens"] for r in entries))
    stats=read(run/"stats.json")
    assert len(ids)==stats["prompt_groups"] and len(set(ids))==stats["unique_train_prompts"]
    return dict(by_form=totals,order_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest())


def main():
    _,rows=read_split("validation")
    _,training=read_split("train")
    training={r["id"]:r for r in training}
    prev=Path("runs/sft3_r14_grpo_150_s42")
    def preds(directory):
        return read_predictions(directory/"validation.csv",directory/"validation.jsonl",rows)
    old=preds(prev)
    assert checkpoint(prev/"adapter")["sha256"]==read(Path("runs/audit.json"))["runs"][prev.name]["adapter_sha256"]
    result={}
    refs={}
    for name in ["qv14","mlp4"]:
        run=Path("runs")/f"r2_{name}_9ep"
        refs[run.name]=(run,run/"adapter",run,None)
    for mp in sorted(Path("round2/eval").glob("*/*/metrics.json")):
        m=read(mp)
        assert m["split"]=="validation" and m["per_form"]==0
        key=mp.parent.parent.name
        parent=Path("round2/models")/key
        refs[key]=(mp.parent,Path(m["adapter"]),parent if parent.is_dir() else None,m)
    for key,(folder,adapter,run,m) in refs.items():
        candidate=preds(folder)
        score=counts(rows,candidate,old)
        worked=Counter()
        for row,(pred,text) in zip(rows,candidate,strict=True):
            work=re.split(r"(?im)^\s*FINAL\s*:",text,maxsplit=1)[0]
            if re.search(r"\d",work) and re.search(r"[+*×=−-]",work):
                worked.update(with_equation=1,correct_with_equation=pred==int(row["answer"]))
        if m:
            for form,counters in score.items():
                assert counters["correct"]==m["scores"][form]["correct"]
        entry=dict(scores=score,checkpoint=checkpoint(adapter),validation=str(folder),
                   prompt=m["prompt"] if m else "starter",cap=m["cap"] if m else 64,
                   visible_work=worked,paired_previous=paired(rows,old,candidate))
        if run:
            cfg=read(run/"config.json")
            entry.update(config=cfg,stats=read(run/"stats.json"),rollouts=rollouts(run,training))
            assert cfg["train_sha256"]==sha(Path("train.csv"))
            if cfg.get("init"):
                src=Path(cfg["init"])
                assert sha(src/"adapter_model.safetensors")==cfg["init_adapter_sha256"]
                parent_key=next((k for k,v in refs.items()
                            if v[1]==src and ((v[3] or {}).get("prompt","starter")==entry["prompt"])),None)
                if parent_key:
                    entry["paired_parent"]=paired(rows,preds(refs[parent_key][0]),candidate)
                    entry["reference"]=parent_key
        result[key]=entry
    (Path("round2")/"comparison.json").write_text(json.dumps(result,indent=2))
    contrasts={}
    for left,right in [("r2_qv14_9ep","r2_mlp4_9ep"),("r2_mlp4_9ep","weighted_direct"),
                       ("weighted_direct","weighted_places"),("reason_outcome","reason_likelihood"),
                       ("weighted_g4","uniform_g4"),("weighted_g4","weighted_g8"),
                       ("weighted_g4","weighted_beta02"),("weighted_g4","weighted_seed73"),
                       ("hard50_plain","hard50_guided"),("hard50_plain","hard50_columns")]:
        if left not in result or right not in result:
            continue
        a,b=result[left],result[right]
        contrast=paired(rows,preds(Path(a["validation"])),preds(Path(b["validation"])))
        if a.get("rollouts") and b.get("rollouts"):
            contrast["same_prompt_id_sequence"]=a["rollouts"]["order_sha256"]==b["rollouts"]["order_sha256"]
        contrasts[f"{left} to {right}"]=contrast
    (Path("round2")/"contrasts.json").write_text(json.dumps(contrasts,indent=2))
    for k,e in result.items():
        print(k,*[e["scores"][s]["correct"] for s in ["all","easy","medium","hard","compound"]],
              "valid",e["scores"]["all"]["valid"])


if __name__=="__main__":
    main()
