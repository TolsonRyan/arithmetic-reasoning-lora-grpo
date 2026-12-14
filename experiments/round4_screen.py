"""Greedy diagnostics on the fixed training monitor excluded from all round-four updates."""
import argparse
import json
from collections import Counter
from pathlib import Path

from experiments.round4_data import ROOT, TARGET, family, nonzero, pools, proposal
from experiments.round3_common import digest, generate, get_model, parse_answer, prompt, write
from experiments.round3_review import equations


def score(rows, records):
    counts = Counter()
    for row, record in zip(rows, records, strict=True):
        assert row["id"] == record["id"]
        text = record["completion"]
        correct = parse_answer(text) == int(row["answer"])
        assert parse_answer(text) == record["prediction"]
        hard = family(row) == TARGET
        groups = ["all", row["difficulty"], family(row)]
        if hard:
            groups.append("nonzero" if nonzero(row) else "zero")
        for key in groups:
            counts[key + "/n"] += 1
            counts[key + "/final"] += correct
            if hard and key in [TARGET, "nonzero", "zero"]:
                kind = equations(row, text)
                counts[key + "/" + kind] += 1
                if kind == "incorrect_product":
                    import re
                    a,b,_ = map(int, re.findall(r"\d+", row["expression"]))
                    proposed = int(proposal(row,text)[3].replace(",",""))
                    counts[key + "/wrong_with_correct_units"] += proposed % 10 == a*b % 10
                    counts[key + "/wrong_with_correct_last_two"] += proposed % 100 == a*b % 100
    return counts


def screen(name, adapter, cue):
    _, rows = pools()
    folder = ROOT/"screen"/name
    folder.mkdir(parents=True, exist_ok=False)
    model, tok = get_model(adapter)
    records = []
    with (folder/"records.jsonl").open("w",encoding="utf8") as out:
        for i in range(0,len(rows),8):
            batch = rows[i:i+8]
            texts = generate(model,tok,[prompt(tok,r["expression"],cue) for r in batch])
            for r,t in zip(batch,texts,strict=True):
                rec = dict(id=r["id"],completion=t,prediction=parse_answer(t))
                records.append(rec)
                out.write(json.dumps(rec)+"\n")
    result = dict(counts=score(rows,records),adapter=str(adapter),sha256=digest(adapter/"adapter_model.safetensors"),
                  cue=cue,cap=128,batch=8)
    write(folder/"metrics.json",result)
    print(name,result["counts"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name"); p.add_argument("adapter",type=Path); p.add_argument("cue")
    a=p.parse_args()
    screen(a.name,a.adapter,a.cue)
