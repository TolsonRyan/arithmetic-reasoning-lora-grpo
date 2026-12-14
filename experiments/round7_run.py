"""Run matched experiments and freeze candidate hashes before official evaluation."""
import gc
from pathlib import Path
import shutil

from experiments.round3_common import digest, write
from experiments.round5_lab import evaluate
from experiments.round6_data import read_json
from experiments.round7_train import ARMS, BANK, PARENT, PARENT_HASH, ROOT, SEEDS, train
import torch


def directory(name):
    return PARENT if name=="guard" else ROOT/"models"/name/"adapter"


def metrics(name,fold):
    root=Path("round6") if name=="guard" else ROOT
    return read_json(root/"eval"/name/(fold+"_bf16_original8")/"metrics.json")


def vector(name,fold):
    s=metrics(name,fold)["scores"]
    return [s[k] for k in ("all/correct","target/product","target/final")]+[s["all/correct"]-s["target/final"]]


def profile(name):
    changes=[[x-y for x,y in zip(vector(name,f),vector("guard",f))] for f in ("monitor","confirm")]
    totals,products,finals,other=map(list,zip(*changes))
    qualify=(min(totals)>=0 and min(other)>=-1 and min(products)>=-1 and min(finals)>=0
             and sum(products)>=0 and sum(finals)>0)
    rank=(qualify,min(totals),sum(finals),sum(products),sum(other))
    return dict(name=name,changes=changes,eligible=qualify,rank=rank)


def fit(arm,seed):
    name=f"{arm}_s{seed}"
    if not (ROOT/"models"/name/"stats.json").exists():
        if arm=="online":
            from experiments.round7_online import online
            online(seed)
        else:
            train(arm,seed)
    gc.collect()
    torch.cuda.empty_cache()
    for fold in ("monitor","confirm"):
        evaluate(name,directory(name),fold,root=ROOT/"eval")
        gc.collect()
        torch.cuda.empty_cache()
    return name


def run():
    seal=ROOT/"selection.json"
    if not seal.exists():
        primary=[fit(a,SEEDS[0]) for a in ARMS]
        # One independent on-policy comparator shares the parent and input bank, outside the matched suite.
        primary.append(fit("online",SEEDS[0]))
        first=max(primary,key=lambda name:profile(name)["rank"])
        family=first.rsplit("_s",1)[0]
        replicas=[fit("joint",SEEDS[1])]
        if family!="joint" and profile(first)["eligible"]:
            replicas.append(fit(family,SEEDS[1]))
        panel=primary+replicas
        elig=[a for a in [*ARMS,"online"] if all(f"{a}_s{s}" in panel and profile(f"{a}_s{s}")["eligible"] for s in SEEDS)]
        write(seal,dict(panel=panel,profiles={n:profile(n) for n in panel},replicated_families=elig,
            sha256={n:digest(directory(n)/"adapter_model.safetensors") for n in ["guard"]+panel},
            code_sha256=digest(Path(__file__)),bank_sha256=digest(BANK/"manifest.json"),
            selection="Both seeds pass monitor gate; both val >=298 and primary >298 OR primary ties 298 with strictly positive monitor totals on both folds on both seeds; retain guard on remaining ties. Order by primary official total then min monitor total gain, then combined final gain."))
    plan=read_json(seal)
    for name in plan["panel"]:
        assert digest(directory(name)/"adapter_model.safetensors")==plan["sha256"][name]
        evaluate(name,directory(name),"validation",root=ROOT/"eval")
        gc.collect()
        torch.cuda.empty_cache()
    choice="guard"
    candidates=[]
    for arm in plan["replicated_families"]:
        n,m=[f"{arm}_s{s}" for s in SEEDS]
        val=[vector(k,"validation")[0] for k in (n,m)]
        total_gains=[g[0] for k in (n,m) for g in profile(k)["changes"]]
        if min(val)>=298 and (val[0]>298 or min(total_gains)>0):
            candidates.append((val[0],min(total_gains),sum(g[2] for k in (n,m) for g in profile(k)["changes"]),n))
    if candidates:
        choice=max(candidates)[-1]
    best=ROOT/"best"
    if not (best/"adapter").exists():
        shutil.copytree(directory(choice),best/"adapter")
    assert digest(best/"adapter"/"adapter_model.safetensors")==plan["sha256"][choice]
    fresh=evaluate("best",best/"adapter","validation",root=ROOT/"independent_replay")
    assert fresh["records_sha256"]==metrics(choice,"validation")["records_sha256"]
    shutil.copyfile(ROOT/"independent_replay"/"best"/"validation_bf16_original8"/"records.jsonl",best/"validation.jsonl")
    cfg=read_json(PARENT.parent/"inference.json")
    cfg.update(adapter=str(best/"adapter"),adapter_sha256=plan["sha256"][choice],parent_path=str(directory(choice)),
               replay_command=".local/venv/Scripts/python.exe -m experiments.round7_run")
    write(best/"inference.json",cfg)
    write(ROOT/"winner.json",dict(winner=choice,selected_adapter_sha256=plan["sha256"][choice],
          fresh_records_sha256=fresh["records_sha256"],selection_sha256=digest(seal),parent_sha256=PARENT_HASH))


if __name__=="__main__":
    run()
