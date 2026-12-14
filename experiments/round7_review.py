"""Verify closed R7 runs. Numeric diagnostics below are evaluation-only."""
from collections import Counter
import csv
from pathlib import Path
import re
from statistics import mean

from experiments.round3_common import digest, prompt, write
from experiments.round4_data import family, pair
from experiments.round5_lab import measured_product, partitions, scores
from experiments.round6_data import read_json, read_jsonl
from experiments.round7_bank import BANK, FORMS, PARENT_HASH, ROOT, TARGET
from experiments.round7_baselines import WEIGHTS
from experiments.round7_run import metrics
from experiments.round7_submit import MODEL, REV, AutoTokenizer, audit
from experiments.round7_train import STEPS
from research.profile_data import read_split
from reward import arithmetic_reward, parse_answer
from safetensors.torch import load_file
import torch


def load_records(name, fold):
    folder = Path("round6") if name=="guard" else ROOT
    return read_jsonl(folder/"eval"/name/(fold+"_bf16_original8")/"records.jsonl")


def outcomes(rows, records, parent):
    c=Counter()
    fields=Counter()
    for row, r, old in zip(rows, records, parent, strict=True):
        assert row["id"]==r["id"]==old["id"]
        ok=r["prediction"]==int(row["answer"])
        before=old["prediction"]==int(row["answer"])
        c["gain"]+=ok and not before
        c["loss"]+=before and not ok
        c["retained"]+=before and ok
        c["strict_format"]+=bool(re.search(r"(?:^|\n)FINAL: -?\d+\s*\Z",r["completion"])) and len(re.findall(r"(?im)^\s*FINAL\s*:",r["completion"]))==1
        if family(row)!=TARGET:
            continue
        a,b,z=map(int,re.findall(r"\d+",row["expression"]))
        # Conventional decimal subtraction of the true product minus the supplied subtrahend.
        u,v=a*b,z
        borrow=0
        while u or v:
            borrow_now=(u%10-borrow)<v%10
            if borrow_now:
                break
            borrow=int(borrow_now)
            u//=10
            v//=10
        else:
            borrow_now=False
        key="borrow" if borrow_now else "no_borrow"
        product=measured_product(row,r["completion"])==a*b
        for label,test in (("n",True),("product",product),("final",ok),("product_ok_final_wrong",product and not ok)):
            c[key+"/"+label]+=test
        for label,exp in (("tens",a*(b//10)),("ones",a*(b%10)),("subtract",a*b-z)):
            m=re.search(r"(?im)^\s*"+label+r":\s*[^=\n]+?=\s*(\d+)\b",r["completion"])
            if m:
                fields[label+"/found"]+=1
                fields[label+"/matches_reference"]+=int(m[1])==exp
    return dict(c,fields=dict(fields))


def bank_audit(allowed):
    manifest=read_json(BANK/"manifest.json")
    assert all(digest(BANK/p)==v for p,v in manifest["files"].items())
    assert manifest["parent_sha256"]==PARENT_HASH and manifest["source_sha256"]==digest(Path("experiments/round7_bank.py"))
    assert len(manifest["ids"])==len(set(manifest["ids"]))==505 and set(manifest["ids"])<=set(allowed)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True,padding_side="left")
    natural=read_jsonl(BANK/"natural.jsonl")
    assert [r["id"] for r in natural]==manifest["ids"]
    cases=read_jsonl(BANK/"branches.jsonl")
    tally=Counter()
    subgroups=Counter()
    mixed_ids=set()
    stems={i:tok.encode(prompt(tok,allowed[i]["expression"],"first"),add_special_tokens=False) for i in manifest["ids"]}
    for case in cases:
        i=case["id"]
        stem=stems[i]
        assert case["context"][:len(stem)]==stem and case["stem_length"]==len(stem)
        assert len(set(case["tokens"]))==3 and len(case["completions"])==3
        ok=[parse_answer(t)==int(allowed[i]["answer"]) for t in case["completions"]]
        assert ok==case["correct"] and case["form"]==family(allowed[i])
        if 0<sum(ok)<3:
            tally["mixed_sites"]+=1
            mixed_ids.add(i)
            tally["outcome_pairs"]+=sum(ok)*(3-sum(ok))
            subgroups[case["form"]+"/"+case["field"]]+=1
            tally["new_from_third"]+=ok[0]==ok[1]
            tally["parent_preferred_digit_wins"]+=ok[0]
            tally["only_third_wins"]+=not ok[0] and not ok[1] and ok[2]
            tally["natural_failed_at_mixed_site"]+=not case["natural_correct"]
        # Post-hoc audit of the model's *written* operands, isolated from all training and selection.
        field=case["field"]
        if case["form"]==TARGET and field in ("tens","ones","subtract"):
            for complete,win in zip(case["completions"],ok):
                eq=re.search(r"(?im)^\s*"+field+r":\s*(\d+)\s*([*×-])\s*(\d+)\s*=\s*(\d+)\b",complete)
                if eq:
                    a,b,value=int(eq[1]),int(eq[3]),int(eq[4])
                    correct_here=(a-b if eq[2]=="-" else a*b)==value
                    prefix=field+("/winning" if win else "/losing")
                    subgroups[prefix+"/parsed"]+=1
                    subgroups[prefix+"/local_correct"]+=correct_here
    tally.update(dict(originals=len(natural), natural_correct=sum(r["correct"] for r in natural),
                      sites=len(cases), continuations=3*len(cases), mixed_originals=len(mixed_ids)))
    return cases,dict(tally,groups=dict(subgroups))


def review():
    winner=read_json(ROOT/"winner.json")
    plan=read_json(ROOT/"selection.json")
    design=read_json(ROOT/"replication/design.json")
    extension=read_json(ROOT/"replication/selection.json")
    done=read_json(ROOT/"replication/complete.json")
    assert done["primary_winner_sha256"]==digest(ROOT/"winner.json") and done["primary_selection_sha256"]==digest(ROOT/"selection.json")
    assert done["design_sha256"]==extension["design_sha256"]==digest(ROOT/"replication/design.json")
    assert done["seal_sha256"]==digest(ROOT/"replication/selection.json")
    assert set(plan["panel"]).isdisjoint(extension["names"]) and set(plan["panel"]+extension["names"])==set(design["all_cells"])
    hashes={**plan["sha256"],**extension["hashes"]}
    assert winner["selection_sha256"]==digest(ROOT/"selection.json")
    assert plan["code_sha256"]==digest(Path("experiments/round7_run.py"))
    official=read_json("round6/verification.json")["official_hashes"]
    for p,h in official.items():
        assert digest(Path(p))==h
    train,mon,confirm=partitions()
    groups=[train,mon,confirm]
    allowed={r["id"]:r for r in train}
    for i,group in enumerate(groups):
        for other in groups[:i]:
            assert not {r["id"] for r in group}&{r["id"] for r in other}
            assert not {pair(r) for r in group if family(r)==TARGET}&{pair(r) for r in other if family(r)==TARGET}
    cases,bank=bank_audit(allowed)
    validation=read_split("validation")[1]
    used_ids={c["id"] for c in cases}|{r["id"] for r in read_jsonl(BANK/"natural.jsonl")}
    val_ids={r["id"] for r in validation}
    val_expressions={r["expression"] for r in validation}
    isolation=dict(update_pool_ids=len(allowed),sampled_originals=len(used_ids),
        validation_id_overlap=len(used_ids&val_ids),
        validation_expression_overlap=len({allowed[k]["expression"] for k in used_ids}&val_expressions),
        monitor_pair_counts=[len({pair(r) for r in group if family(r)==TARGET}) for group in groups])
    assert not isolation["validation_id_overlap"] and used_ids<=set(allowed)
    data=dict(monitor=mon,confirm=confirm,validation=validation)
    baseline={f:load_records("guard",f) for f in data}
    report={}
    logs={}
    costs={}
    for name in ["guard"]+design["all_cells"]:
        info={}
        for f,rows in data.items():
            rec=load_records(name,f)
            m=metrics(name,f)
            assert scores(rows,rec)==m["scores"] and m["adapter_sha256"]==hashes[name]
            assert m["records_sha256"]==digest((Path("round6") if name=="guard" else ROOT)/"eval"/name/(f+"_bf16_original8")/"records.jsonl")
            info[f]=dict(scores=m["scores"],diagnostics=outcomes(rows,rec,baseline[f]),seconds=m["seconds"],raw_sha256=m["records_sha256"])
        report[name]=info
        if name=="guard":
            continue
        dest=ROOT/"models"/name
        opts=read_json(dest/"config.json")
        if name.startswith("online_"):
            assert opts["source_sha256"]==digest(Path("experiments/round7_online.py"))
            rollouts=read_jsonl(dest/"rollouts.jsonl")
            stats=read_json(dest/"stats.json")
            assert len(rollouts)==stats["rollouts"]==opts["steps"]*3*opts["group"]
            assert stats["adapter_sha256"]==hashes[name]
            for j in range(0,len(rollouts),opts["group"]):
                group=rollouts[j:j+opts["group"]]
                key=group[0]["id"]
                assert key in allowed and len({r["id"] for r in group})==1
                rewards=arithmetic_reward([r["completion"] for r in group],[allowed[key]["answer"]]*len(group))
                assert rewards==[r["reward"] for r in group]
                adv=torch.tensor(rewards)
                assert torch.allclose((adv-adv.mean())/(adv.std()+1e-4),torch.tensor([r["advantage"] for r in group]),atol=.001)
            costs[name]=stats
            continue
        logs[name]=read_jsonl(dest/"updates.jsonl")
        assert opts["source_sha256"]==digest(Path("experiments/round7_train.py"))
        assert len(logs[name])==STEPS*8 and len(read_json(dest/"history.json"))==STEPS
        for row in logs[name]:
            c=cases[row["case"]]
            assert row["id"]==c["id"] and row["anchor"] in allowed
            assert c["correct"][row["pos"]] and not c["correct"][row["neg"]]
        costs[name]=read_json(dest/"stats.json")
        assert costs[name]["adapter_sha256"]==hashes[name]
        costs[name]["unique_sites"]=len({r["case"] for r in logs[name]})
        costs[name]["unique_originals"]=len({r["id"] for r in logs[name]})
    assert len({(v["padded_forward_tokens"],v["padded_backward_tokens"],v["steps"]) for k,v in costs.items() if k in logs})==1
    contrasts={}
    for name,rows in logs.items():
        arm,seed=name.rsplit("_s",1)
        joint=logs["joint_s"+seed]
        assert all((a["anchor"],a["apos"],a["slot"])==(b["anchor"],b["apos"],b["slot"]) for a,b in zip(joint,rows,strict=True))
        site_changes=sum(a["case"]!=b["case"] for a,b in zip(joint,rows))
        pair_changes=sum((a["pos"],a["neg"])!=(b["pos"],b["neg"]) for a,b in zip(joint,rows) if a["case"]==b["case"])
        if arm in ("uniform_pair","no_kl"):
            assert site_changes==0
        if arm=="no_kl":
            assert pair_changes==0
        contrasts[name]=dict(changed_sites=site_changes,changed_pairs_same_site=pair_changes)
    best=ROOT/"best"
    state=load_file(str(best/"adapter"/"adapter_model.safetensors"))
    assert all("lora_" in k and torch.isfinite(v).all() for k,v in state.items())
    count=sum(t.numel() for t in state.values())
    assert count==995328 and digest(best/"adapter"/"adapter_model.safetensors")==winner["selected_adapter_sha256"]
    assert digest(best/"validation.jsonl")==winner["fresh_records_sha256"]==report[winner["winner"]]["validation"]["raw_sha256"]
    fresh=read_json(ROOT/"fresh_process/replay.json")
    assert fresh["hashes"]["validation.jsonl"]==digest(ROOT/"fresh_process/validation.jsonl")==winner["fresh_records_sha256"]
    assert fresh["adapter_sha256"]==winner["selected_adapter_sha256"]
    with (best/"validation.csv").open("w",encoding="utf8",newline="") as fp:
        w=csv.writer(fp)
        w.writerow(("id","answer"))
        for r in read_jsonl(best/"validation.jsonl"):
            w.writerow((r["id"],parse_answer(r["completion"])))
    audit()
    submission=read_json(ROOT/"submission_guard"/"manifest.json")
    baseline_evals={}
    for name,adapter in WEIGHTS.items():
        path=ROOT/"baselines"/name
        item=read_json(path/"metrics.json")
        assert item["scores"]==scores(validation,read_jsonl(path/"validation.jsonl"))
        assert item["selection_sha256"]==digest(ROOT/"selection.json")
        assert all(digest(path/f)==h for f,h in item["validation"]["hashes"].items())
        if adapter:
            assert digest(adapter/"adapter_model.safetensors")==item["adapter_sha256"]
        baseline_evals[name]=item
    examples={}
    demo=winner["winner"] if winner["winner"]!="guard" else "joint_s733"
    for row,old,new in zip(mon,baseline["monitor"],load_records(demo,"monitor"),strict=True):
        if family(row)!=TARGET:
            continue
        y=int(row["answer"])
        kind=("新改对" if new["prediction"]==y and old["prediction"]!=y else
              "仍答错" if new["prediction"]!=y and old["prediction"]!=y else None)
        if kind and kind not in examples:
            examples[kind]=dict(id=row["id"],expression=row["expression"],gold=y,guard=old["prediction"],
                candidate=demo,prediction=new["prediction"],raw=new["completion"])
    assert digest(best/"validation.csv")==fresh["hashes"]["validation.csv"]
    verified=dict(winner=winner,parameters=count,official=official,bank=bank,matched_controls=contrasts,independent_process=fresh,
                  replication=done,verified_runs=design["all_cells"],train_validation_isolation=isolation,
                  folds=[len(g) for g in groups],validation_csv_sha256=digest(best/"validation.csv"),
                  guard_submission=submission["test"],inference_lock=submission["lock"],
                  environment=read_json("research/environment.json"),methods_sha256=digest(Path("ROUND7_METHODS.md")),
                  split_sha256=digest(ROOT/"selection.json"),
                  sources={str(p):digest(p) for p in Path("experiments").glob("round7_*.py")})
    write(ROOT/"verification.json",verified)
    write(ROOT/"comparison.json",dict(models=report,costs=costs,bank=bank,contrasts=contrasts,
          matched_baselines=baseline_evals,monitor_examples=examples))
    plot(costs)
    print(winner["winner"],count,winner["fresh_records_sha256"])


def plot(costs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,10),layout="constrained",sharey="row")
    palette={"joint":"#136f63","uniform_pair":"#5778a4","uniform_site":"#d17e08","no_kl":"#a94959","plain":"#7464a0"}
    for name in costs:
        arm,seed=name.rsplit("_s",1)
        col=("733","751").index(seed)
        hist=read_json(ROOT/"models"/name/"history.json")
        if name.startswith("online_"):
            axes[2,col].plot([p["step"] for p in hist],[p["reward"] for p in hist],label="R7 online (course reward)",color="#136f63",marker=".",ms=4)
            continue
        for ax,key in zip(axes[:2,col],("preference","anchor_kl")):
            vals=[p[key] for p in hist]
            ax.plot([p["step"] for p in hist],[mean(vals[max(0,i-5):i+1]) for i in range(len(vals))],label=arm,linewidth=1.5,color=palette[arm])
    for ax in axes.flat:
        ax.grid(alpha=.2)
    hist=read_json("round5/models/split/history.json")
    for j,seed in enumerate(("733","751")):
        axes[0,j].set_title("R7 optimization seed "+seed)
        axes[2,j].plot([p["step"] for p in hist],[p["reward"] for p in hist],color="#536178",alpha=.8,ls="--",label="R5 split (shaped reward)")
        axes[2,j].set_xlabel("Optimizer step")
    axes[0,0].set_ylabel("Preference loss\n6-step rolling mean")
    axes[1,0].set_ylabel("Anchor KL\n6-step rolling mean")
    axes[2,0].set_ylabel("GRPO reward per step\nStage-specific objectives")
    axes[0,1].legend(fontsize=8,framealpha=.85)
    axes[2,1].legend(fontsize=8,framealpha=.85)
    fig.suptitle("Arithmetic reasoning with LoRA: two-seed training comparison",fontsize=15)
    fig.savefig(ROOT/"results.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    review()
