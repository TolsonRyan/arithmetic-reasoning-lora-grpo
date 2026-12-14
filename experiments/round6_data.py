"""Round-six training survey and evaluation. Only the survey is used by trainers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import time

from experiments.round3_common import digest, generate, get_model, prompt, ranked, write
from experiments.round5_lab import TARGET, evaluate, family, partitions
from experiments.round5_split import split_point
from reward import parse_answer
from transformers import set_seed
import torch

ROOT = Path("round6")
START = Path("round5/best/adapter")
FORMS = ["N + N","N - N","N * N","N + N * N","(N - N) * N",TARGET]
PROBE = ROOT / "survey"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def read_jsonl(path):
    return list(map(json.loads, Path(path).read_text(encoding="utf8").splitlines()))


def proposed(row, text):
    cut = split_point(row,text)
    if cut is None:
        return None
    match = re.search(r"(?i)Subtract:\s*(\d+)\s*-\s*\d+\s*=\s*$", text[:cut])
    return match[1] if match else None


def survey():
    train = partitions()[0]
    PROBE.mkdir(parents=True,exist_ok=False)
    model,tok = get_model(START)
    set_seed(601)
    started=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    traces=defaultdict(list)
    def run(items, sampled, filename):
        with (PROBE / filename).open("x",encoding="utf8") as out:
            for i in range(0,len(items),24):
                chunk=items[i:i+24]
                texts=generate(model,tok,[prompt(tok,r["expression"],"first") for r in chunk],sample=sampled)
                for row,text in zip(chunk,texts,strict=True):
                    pred=parse_answer(text)
                    record=dict(id=row["id"],completion=text,prediction=pred,correct=pred==int(row["answer"]),
                                product_string=proposed(row,text))
                    traces[row["id"]].append(record)
                    out.write(json.dumps(record)+"\n")
                out.flush()
    run(train,False,"greedy.jsonl")
    extra=set()
    for form in FORMS[:-1]:
        extra.update(r["id"] for r in ranked([r for r in train if family(r)==form],"r6-audit")[:20])
    repeat=[r for r in train if family(r)==TARGET or not traces[r["id"]][0]["correct"] or r["id"] in extra]
    run([r for r in repeat for _ in range(3)],True,"sampled.jsonl")
    info={}
    for form in FORMS:
        rows=[r for r in train if family(r)==form]
        info[form]=dict(rows=len(rows),greedy_correct=sum(traces[r["id"]][0]["correct"] for r in rows),
                        sampled_rows=sum(len(traces[r["id"]])>1 for r in rows),
                        mixed=sum(len({t["correct"] for t in traces[r["id"]]})>1 for r in rows))
    write(PROBE/"manifest.json",dict(info=info,seed=601,train_sha256=digest(Path("train.csv")),
          adapter_sha256=digest(START/"adapter_model.safetensors"),source_sha256=digest(Path(__file__)),
          files={n:digest(PROBE/n) for n in ("greedy.jsonl","sampled.jsonl")},
          seconds=time.monotonic()-started,peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print(info,flush=True)


def training_data():
    rows=partitions()[0]
    by_id={r["id"]:r for r in rows}
    manifest=read_json(PROBE/"manifest.json")
    traces=defaultdict(list)
    for filename,expected in manifest["files"].items():
        assert digest(PROBE/filename)==expected
        for t in read_jsonl(PROBE/filename):
            r=by_id[t["id"]]
            assert parse_answer(t["completion"])==t["prediction"] and (t["prediction"]==int(r["answer"]))==t["correct"]
            traces[r["id"]].append(t)
    assert set(by_id)==set(traces)
    return rows,traces


def schedule(rows,traces,steps):
    rng=random.Random(613)
    by_form={f:[r for r in rows if family(r)==f] for f in FORMS}
    difficult={f:[r for r in rs if any(not t["correct"] for t in traces[r["id"]])] for f,rs in by_form.items()}
    decks={}
    def take(form,hard):
        key=(form,hard)
        if not decks.get(key):
            pool=(difficult[form] if hard else []) or by_form[form]
            decks[key]=rng.sample(pool,len(pool))
        return decks[key].pop()
    cycle=["N * N","(N - N) * N","N + N * N","N - N","N + N"]
    for s in range(steps):
        yield [take(TARGET,True),take(TARGET,False),take(cycle[(2*s)%5],s%3!=2),
               take(cycle[(2*s+1)%5],s%3==2)]


def run_eval(name,split):
    return evaluate(name,ROOT/"models"/name/"adapter",split,root=ROOT/"eval")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["survey","monitor","confirm","validation"])
    parser.add_argument("name",nargs="?")
    args=parser.parse_args()
    if args.action=="survey":
        survey()
    else:
        run_eval(args.name,args.action)
