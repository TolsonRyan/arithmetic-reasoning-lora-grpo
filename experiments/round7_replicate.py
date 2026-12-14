"""Post-primary, complete every missing cell of the same seed-by-method matrix."""
from pathlib import Path

from experiments.round3_common import digest,write
from experiments.round5_lab import evaluate
from experiments.round6_data import read_json
from experiments.round7_run import directory,fit,profile
from experiments.round7_train import ARMS,ROOT,SEEDS


def run():
    root=ROOT/"replication"
    root.mkdir(exist_ok=True)
    primary=read_json(ROOT/"selection.json")
    first=read_json(ROOT/"winner.json")
    full=[f"{a}_s{s}" for a in [*ARMS,"online"] for s in SEEDS]
    missing=[n for n in full if n not in primary["panel"]]
    lock=root/"design.json"
    if not lock.exists():
        assert all(not (ROOT/"models"/n).exists() for n in missing)
        write(lock,dict(primary_sha256=digest(ROOT/"selection.json"),winner=first,
              all_cells=full,new_cells=missing,source_sha256=digest(Path(__file__)),
              purpose="Complete ALL missing seed 751 controls, including online, after observing the primary results. Descriptive only. No revision of primary selection or test inference.",
              train_sources={n:digest(Path("experiments")/n) for n in ("round7_train.py","round7_online.py","round7_bank.py")}))
    design=read_json(lock)
    assert design["all_cells"]==full and design["new_cells"]==missing and all(digest(Path("experiments")/n)==h for n,h in design["train_sources"].items())
    for n in missing:
        arm,seed=n.rsplit("_s",1)
        fit(arm,int(seed))
    seal=root/"selection.json"
    if not seal.exists():
        write(seal,dict(names=missing,design_sha256=digest(lock),hashes={n:digest(directory(n)/"adapter_model.safetensors") for n in missing},
             profiles={n:profile(n) for n in missing}))
    for n in missing:
        assert digest(directory(n)/"adapter_model.safetensors")==read_json(seal)["hashes"][n]
        evaluate(n,directory(n),"validation",root=ROOT/"eval")
    write(root/"complete.json",dict(design_sha256=digest(lock),seal_sha256=digest(seal),
         primary_winner_sha256=digest(ROOT/"winner.json"),primary_selection_sha256=digest(ROOT/"selection.json")))


if __name__=="__main__":
    run()
