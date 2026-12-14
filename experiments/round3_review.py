"""Post-hoc review only. Arithmetic checks here never feed training, selection or inference."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median

from experiments.compare import counts, paired, read_predictions
from experiments.round2_summary import checkpoint, sha
from research.profile_data import family, read_split
from reward import INVALID, parse_answer


ROOT=Path("round3")
START=Path("round2/models/hard50_plain/adapter")
HARD="N * N - N"
ALL_RUNS=["parent","curriculum","fade","robust","dynamic","fixed_full","fixed_early"]
PRODUCT=re.compile(r"(?<![\d.])(\d+)\s*(?:\*|×|\\times|\\cdot|[xX])\s*(\d+)\s*=\s*"
                   r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+))(?!\d|\.\d)")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,indent=2),encoding="utf8")


def equations(row,text):
    # Match the first literal multiplication using the actual two operands, in either order.
    # Only diagnostic booleans are returned. An unrecognized derivation falls in 'not_found'.
    a,b,_=map(int,re.findall(r"\d+",row["expression"]))
    before=re.split(r"(?im)^\s*FINAL\s*:",text,maxsplit=1)[0]
    for left,right,value in PRODUCT.findall(before):
        if sorted((a,b))==sorted((int(left),int(right))):
            return "correct_product" if int(value.replace(",",""))==a*b else "incorrect_product"
    return "not_found"


def pred(folder,rows):
    return read_predictions(folder/"validation.csv",folder/"validation.jsonl",rows)


def quality(rows,preds):
    c=Counter()
    for r,(p,text) in zip(rows,preds,strict=True):
        if family(r)==HARD:
            kind=equations(r,text); ok=p==int(r["answer"])
            c[kind]+=1
            if ok: c[kind+"_final_correct"]+=1
    return c


def time_windows(run):
    intervals=[]; last_step=0; last_t=0.
    for h in read(run/"history.json"):
        if h["step"]<=last_step:continue
        elapsed=h["elapsed_seconds"]-last_t
        intervals.append(dict(end_step=h["step"],steps=h["step"]-last_step,seconds=elapsed))
        last_step,last_t=h["step"],h["elapsed_seconds"]
    return dict(median_seconds_per_step=median(i["seconds"]/i["steps"] for i in intervals),
                gaps_over_300s=[i for i in intervals if i["seconds"]>300])


def audit_run(run,train):
    cfg=read(run/"config.json"); stats=read(run/"stats.json"); ck=checkpoint(run/"adapter")
    assert ck["parameters"]==cfg["trainable_parameters"]==995328
    assert cfg["train_sha256"]==sha(Path("train.csv"))
    assert cfg["init_adapter_sha256"]==sha(Path(cfg["init"])/"adapter_model.safetensors")
    assert all(sha(Path("experiments")/n)==h for n,h in cfg["round3_sources"].items())
    assert all(sha(Path(n))==h for n,h in cfg["curriculum_sources"].items())
    if cfg["method"]=="sft":
        ids=cfg["train_manifest"]
        assert len(ids)==len(set(ids))==660 and all(key in train for key in ids)
        return dict(config=cfg,stats=stats,checkpoint=ck,timing=time_windows(run))
    roll=list(map(json.loads,(run/"rollouts.jsonl").read_text().splitlines()))
    shaping=list(map(json.loads,(run/"shaping.jsonl").read_text().splitlines()))
    assert len(roll)==len(shaping)==cfg["steps"]*8
    groups=defaultdict(Counter); phases=defaultdict(Counter); bonuses=defaultdict(list); order=[]
    for i in range(0,len(roll),4):
        batch=roll[i:i+4]; group=shaping[i:i+4]
        rid=batch[0]["id"]; row=train[rid]; key="target" if family(row)==HARD else "other"
        num=0; differed=set(); worked=0; goodproduct=0
        for a,b in zip(batch,group,strict=True):
            assert (a["id"],a["batch"])==(b["id"],b["step"])==(rid,i//8+1)
            p=parse_answer(a["completion"]); good=p==int(row["answer"])
            assert a["prediction"]==p and a["correct"]==good
            raw=1.0 if good else (0.0 if p==INVALID else .1)
            assert a["reward"]==b["outcome"]==raw
            if cfg["robust"]:
                trace=re.split(r"(?im)^\s*FINAL\s*:",a["completion"],maxsplit=1)[0]
                delta=b["censored"]-max(b["p_empty"],b["numbers_only"]) if "=" in trace and re.search(r"\d",trace) else 0
            else:
                delta=b["p_raw"]-b["p_empty"]
            assert abs((1. if good else raw+.25*delta)-b["score"])<1e-6
            if key=="target" and not good:
                before=re.split(r"(?im)^\s*FINAL\s*:",a["completion"],maxsplit=1)[0]
                copy=bool(re.search(r"(?<!\d)"+re.escape(row["answer"])+r"(?!\d)",before))
                bonuses["gold_seen" if copy else "gold_absent"].append(
                    (b["score"]-raw,.25*(b["p_raw"]-b["p_empty"])))
            num+=good; differed.add(b["score"])
            if key=="target" and good:
                has=equations(row,a["completion"])
                worked+=has!="not_found"; goodproduct+=has=="correct_product"
        c=groups[key]
        c.update(groups=1,correct=num,samples=4,mixed=int(0<num<4),varied=int(len(differed)>1),
                 worked_correct=worked,correct_product_and_final=goodproduct,
                 guided=int(group[0]["cue"]=="product"),mixed_retry=int(group[0]["origin"]=="retry_mixed"))
        if key=="target":
            stage="after_fade" if (group[0]["step"]-1)/cfg["steps"]>=.7 else "before_fade"
            phases[stage+"/"+group[0]["cue"]].update(groups=1,samples=4,correct=num,
                       correct_product_and_final=goodproduct)
        order.append(rid)
    assert len(set(order))==stats["unique_train_prompts"]
    bonus={k:dict(n=len(v),actual_mean=sum(a for a,_ in v)/len(v),
                  archived_formula_on_logged_input=sum(b for _,b in v)/len(v)) for k,v in bonuses.items()}
    return dict(config=cfg,stats=stats,checkpoint=ck,groups=groups,order=order,
                target_phases=phases,wrong_target_bonus=bonus,timing=time_windows(run))


def main(partial=False,primary=False):
    _,rows=read_split("validation"); _,trainrows=read_split("train")
    train={r["id"]:r for r in trainrows}
    old_path=Path("round2/eval/hard50_plain/work_96")
    old=pred(old_path,rows); baseline=counts(rows,old,old)
    assert checkpoint(START)==read(Path("round2/verification.json"))["checkpoint"]
    runs={}; candidates={}
    for name in (ALL_RUNS if primary else [*ALL_RUNS,"retention","format_warm","self_start","self_seed73"]):
        run=ROOT/"models"/name
        if name!="parent":
            if not (run/"stats.json").is_file():
                if partial: continue
                raise FileNotFoundError(run)
            runs[name]=audit_run(run,train)
        folders=sorted((ROOT/"eval"/name).glob("*/metrics.json"))
        if not partial: assert len(folders)==(1 if name=="self_seed73" else 2)
        for path in folders:
            m=read(path); f=path.parent; assert m["split"]=="validation" and m["per_form"]==0
            preds=pred(f,rows); scores=counts(rows,preds,old)
            assert all(s["correct"]==m["scores"][k]["correct"] for k,s in scores.items())
            protected=[k for k in scores if k.count("N")>=2 and k!=HARD]
            delta={k:scores[k]["correct"]-baseline[k]["correct"] for k in protected}
            candidates[name+"/"+m["prompt"]]=dict(metrics=m,folder=str(f),scores=scores,
                other=scores["all"]["correct"]-scores[HARD]["correct"],delta_other=delta,
                protected=all(v>=0 for v in delta.values()),quality=quality(rows,preds))
    if not candidates:return
    rank=lambda k:(candidates[k]["scores"]["all"]["correct"],candidates[k]["scores"][HARD]["correct"])
    winners={}
    trained=[k for k in candidates if not k.startswith("format_warm/")]
    for key,eligible in (("overall",trained),("aggregate",[k for k in trained if candidates[k]["other"]>=240]),
                         ("protected",[k for k in trained if candidates[k]["protected"]])):
        if eligible:winners[key]=max(eligible,key=rank)
    pairs={}
    for k in set(winners.values()):
        x=candidates[k]; pp=pred(Path(x["folder"]),rows)
        pairs[k]=dict(previous=paired(rows,old,pp))
        parent="parent/"+x["metrics"]["prompt"]
        if parent in candidates:
            pairs[k]["same_prompt_parent"]=paired(rows,pred(Path(candidates[parent]["folder"]),rows),pp)
    contrasts={}
    for l,r in [("curriculum","fade"),("fade","robust"),("robust","dynamic"),("fixed_full","fixed_early")]:
        if l not in runs or r not in runs:continue
        for cue in ["plain","first"]:
            left,right=l+"/"+cue,r+"/"+cue
            if left not in candidates or right not in candidates:continue
            contrasts[left+" to "+right]=dict(same_order=runs[l]["order"]==runs[r]["order"],
                paired=paired(rows,pred(Path(candidates[left]["folder"]),rows),pred(Path(candidates[right]["folder"]),rows)))
    file=ROOT/("partial.json" if partial else ("primary_comparison.json" if primary else "comparison.json"))
    write(file,dict(winners=winners,candidates=candidates,runs=runs,paired=pairs,contrasts=contrasts))
    for k,c in candidates.items():
        print(k,rank(k),c["other"],c["protected"])
    print("selection",winners)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--partial",action="store_true")
    parser.add_argument("--primary",action="store_true"); a=parser.parse_args()
    main(a.partial,a.primary)
