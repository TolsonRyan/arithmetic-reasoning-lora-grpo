"""Check executed outputs and validate that the review tree excludes restricted artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def adapter(path, expected):
    with path.open("rb") as f:
        size=struct.unpack("<Q",f.read(8))[0]
        metadata=json.loads(f.read(size))
    tensors=[(k,v) for k,v in metadata.items() if k!="__metadata__"]
    assert len(tensors)>0 and all(".lora_" in k for k,_ in tensors)
    from math import prod
    params=sum(prod(v["shape"]) for _,v in tensors)
    assert params==expected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overlay",type=Path,help="Optional local_artifacts directory")
    args=p.parse_args()
    files=[p for p in ROOT.rglob("*") if p.is_file() and not
           {".git",".venv",".local","__pycache__",".ipynb_checkpoints"}.intersection(p.relative_to(ROOT).parts)]
    forbidden={".csv",".jsonl",".safetensors",".pdf",".log",".zip",".env",".pem"}
    allowed = {ROOT/"finalists"/name/path for name in ("guard", "no_kl_s733")
               for path in ("adapter/adapter_model.safetensors", "submission.csv")}
    allowed.update(ROOT/"report"/path for path in ("report.pdf", "figures/rewards.pdf", "figures/lineage.pdf"))
    assert {p for p in files if p.suffix in forbidden} == allowed
    assert not any(p.name in {"baseline.py", "reward.py", "baseline_fall26.ipynb"} for p in files)
    assert [p for p in files if p.suffix==".ipynb"]==[ROOT/"Arithmetic_Reasoning.ipynb"]
    executed=load(ROOT/"Arithmetic_Reasoning.ipynb")
    outputs=[x for c in executed["cells"] if c["cell_type"]=="code" for x in c["outputs"]]
    assert all(c["execution_count"] for c in executed["cells"] if c["cell_type"]=="code")
    assert not any(x["output_type"]=="error" for x in outputs)
    assert any("image/png" in x.get("data",{}) for x in outputs)
    screen="\n".join("".join(x.get("text",[])) for x in outputs)
    rendered=screen+"\n"+"\n".join("".join(x.get("data",{}).get("text/html",[])) for x in outputs)
    assert "298/300" in screen and "995,328" in screen
    assert not re.search(r"(?:validation|train|test)_\d{3,}",rendered)
    assert not re.search(r"(?:official=|FINAL:\s*[+-]?\d+)",rendered)
    finalists=load(ROOT/"configs/finalists.json")
    leaderboard=load(ROOT/"results/leaderboard.json")["entries"]
    assert set(leaderboard)==set(finalists)
    for name,score in leaderboard.items():
        weights = ROOT/score["published_adapter"]
        adapter(weights/"adapter_model.safetensors", 995328)
        assert hash_file(weights/"adapter_model.safetensors") == score["adapter_sha256"]
        assert hash_file(weights/"adapter_config.json") == finalists[name]["config_sha256"] == score["config_sha256"]
        assert hash_file(ROOT/score["archived_csv"]) == score["submission_sha256"]
        assert hash_file(ROOT/score["inference_config"]) == score["inference_sha256"]
        assert score["private_score"] in rendered
        assert score["public_correct"] + score["private_correct"] == score["test_correct"]
        assert score["adapter_sha256"]==finalists[name]["adapter_sha256"]
        assert score["submission_sha256"][:12] in rendered and score["public_score"] in rendered
    for path in ROOT.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf8")):
            if "://" not in target and not target.startswith("#"):
                assert (path.parent/target.split("#",1)[0]).is_file(), (path.name,target)
    if args.overlay:
        guard=args.overlay/"guard_adapter/adapter_model.safetensors"
        fallback=args.overlay/"fallback_adapter/adapter_model.safetensors"
        adapter(guard,995328)
        adapter(fallback,946176)
        lineage=load(ROOT/"configs/lineage.json")
        assert hash_file(guard)==lineage["chosen_hash"]
        assert hash_file(args.overlay/"submission.csv")==lineage["submission_sha256"]
        artifact_root=args.overlay/"project"
        official=load(ROOT/"configs/official_inputs.json")
        for name in ("train.csv","validation.csv","test.csv","sample_submission.csv","baseline.py","reward.py",
                     "baseline_fall26.ipynb","project2.pdf","Project_2_Kaggle_Requirements.pdf"):
            assert hash_file(artifact_root/name)==official[name],name
        fallback_run=artifact_root/"runs/sft3_r14_grpo_150_s42"
        fallback_sft=artifact_root/"runs/sft_3ep_r14_s42"
        assert hash_file(fallback)==hash_file(fallback_run/"adapter/adapter_model.safetensors")
        assert hash_file(fallback_sft/"adapter/adapter_model.safetensors")==load(fallback_run/"config.json")["init_adapter_sha256"]
        for stage in lineage["guard"]:
            run=artifact_root/stage["run"]
            for key,path in {"config":"config.json","history":"history.json","weight":"adapter/adapter_model.safetensors"}.items():
                assert hash_file(run/path)==stage[key],(stage["run"],key)
        packaged=args.overlay/"finalists"
        fingerprints=load(packaged/"sha256.json")
        assert set(fingerprints)==set(finalists)=={"guard","no_kl_s733"}
        for name, hashes in fingerprints.items():
            for p,h in hashes.items():
                assert hash_file(packaged/name/p)==h,(name,p)
            choice=finalists[name]
            adapter(packaged/name/"adapter/adapter_model.safetensors",choice["lora_parameters"])
            assert hashes["adapter/adapter_model.safetensors"]==choice["adapter_sha256"]
            assert hashes["validation/validation.jsonl"]==choice["validation_sha256"]
            score=leaderboard[name]
            assert hash_file(args.overlay/score["archived_csv"])==hashes["submission.csv"]==score["submission_sha256"]
            assert hash_file(artifact_root/score["submission_csv"])==score["submission_sha256"]
    print(f"Release review passed for {len(files)} source-tree files. Executed notebook has {len(outputs)} outputs.")


if __name__=="__main__":
    main()
