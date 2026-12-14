"""Combine this checkout with an authorized artifact overlay in a new directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path, help="Path to local_artifacts/project")
    parser.add_argument("output", type=Path, help="New workspace outside the checkout and overlay")
    parser.add_argument("--mode", choices=("audit", "guard-train", "fallback-train", "guard-predict", "no-kl-predict"), default="audit")
    args = parser.parse_args()
    output, overlay = args.output.resolve(), args.overlay.resolve()
    if output.exists() or output.is_relative_to(ROOT) or output.is_relative_to(overlay):
        parser.error("Output must be a new directory outside both inputs.")
    official = json.loads((ROOT / "configs/official_inputs.json").read_text())
    required = ("train.csv", "validation.csv", "test.csv", "sample_submission.csv", "reward.py", "baseline.py")
    for name in required:
        if not (overlay / name).is_file() or digest(overlay / name) != official[name]:
            parser.error(f"Official input missing or different: {name}")
    lineage = json.loads((ROOT / "configs/lineage.json").read_text())
    exclusions = {
        "guard-train": [Path(step["run"]) for step in lineage["guard"]] + [Path(p) for p in (
            "round5/layout_bank", "round5/best", "round6/survey", "round6/fork_bank")],
        "fallback-train": [Path(p) for p in ("runs/sft_3ep_r14_s42", "runs/sft3_r14_grpo_150_s42", "runs/supplied_150_s42")],
        "guard-predict": [Path(p) for p in ("round7/submission_guard", "round7/submission_audit")],
        "no-kl-predict": [Path(p) for p in ("round7/submission_no_kl_s733", "round7/submission_no_kl_s733_validation_staging")],
        "audit": [],
    }[args.mode]
    output.mkdir(parents=True)
    for source in (ROOT, overlay):
        for p in sorted(source.rglob("*")):
            rel = p.relative_to(source)
            if any(part in {".git",".local","__pycache__",".ipynb_checkpoints"} for part in rel.parts):
                continue
            if p.is_file() and (source == ROOT or not any(rel.is_relative_to(q) for q in exclusions)):
                target = output / rel
                if target.exists():
                    if digest(target)==digest(p):
                        continue
                    if rel==Path("requirements.txt") and digest(p)==official["requirements.txt"]:
                        # The original Starter dependency list is preserved in the course archive.
                        continue
                    raise FileExistsError(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
    print(output)


if __name__ == "__main__":
    main()
