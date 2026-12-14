"""Score an official validation replay or run locked GPU validation for either finalist."""
import argparse
from pathlib import Path
import csv
import hashlib
import json
import sys

PROJECT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluate(name, mode, output=None, test=False):
    finalists = load(PROJECT / "configs/finalists.json")
    choice = finalists[name]
    inputs = load(PROJECT / "configs/official_inputs.json")
    for filename in ("validation.csv", "reward.py"):
        if not Path(filename).exists() or sha(filename) != inputs[filename]:
            raise RuntimeError(f"Place the original {filename} at the working root.")
    # Read the authenticated original parser, regardless of notebook/kernel working path.
    here = str(Path.cwd())
    if here not in sys.path:
        sys.path.insert(0, here)
    from reward import parse_answer

    record_path = Path(choice["validation_records"])
    if mode == "gpu":
        if output is None:
            raise ValueError("GPU evaluation requires a new output directory.")
        from experiments.round5_submit import (
            AutoModelForCausalLM, AutoTokenizer, MODEL, REV, TEMPLATE, PREFILL, PeftModel, execute, torch,
        )
        score = load(PROJECT / "results/leaderboard.json")["entries"][name]
        lock = load(PROJECT / score["inference_config"])
        assert lock["adapter_sha256"] == choice["adapter_sha256"]
        if test:
            for filename in ("test.csv", "sample_submission.csv"):
                assert sha(filename) == inputs[filename], filename
        protocol = dict(model=MODEL, revision=REV, template=TEMPLATE, prefill=PREFILL, dtype="bf16", attention="sdpa",
                        padding="left", order="official", batch=8, max_new_tokens=128,
                        beams=1, num_return_sequences=1, do_sample=False)
        assert all(lock[k] == v for k, v in protocol.items())
        assert lock["parser_sha256"] == inputs["reward.py"]
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A CUDA build of PyTorch and a BF16 CUDA GPU are required.")
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        adapter = PROJECT / score["published_adapter"]
        assert sha(adapter / "adapter_model.safetensors") == choice["adapter_sha256"]
        assert sha(adapter / "adapter_config.json") == choice["config_sha256"]
        snapshot = Path(".local/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots") / REV
        assert sha(snapshot / "model.safetensors") == lock["base_sha256"]
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True,
        ).to("cuda")
        assert base.config._commit_hash == REV
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
        assert not any(p.requires_grad for p in model.parameters())
        assert sum(p.numel() for n, p in model.named_parameters() if ".lora_" in n) == choice["lora_parameters"]
        execute(model, tokenizer, "validation", output)
        record_path = output / "validation.jsonl"
    assert sha(record_path) == choice["validation_sha256"], f"Validation generation drift: {record_path}"
    tally = dict.fromkeys(("all", "easy", "medium", "hard"), 0)
    with Path("validation.csv").open(encoding="utf-8-sig", newline="") as labels, record_path.open(encoding="utf8") as traces:
        for label, line in zip(csv.DictReader(labels), traces, strict=True):
            item = json.loads(line)
            assert item["id"] == label["id"]
            answer = parse_answer(item["completion"])
            assert answer == item["prediction"]
            correct = answer == int(label["answer"])
            tally["all"] += correct
            tally[label["difficulty"]] += correct
    assert tally == choice["validation_correct"]
    if test:
        generated = execute(model, tokenizer, "test", output / "test")
        if generated["hashes"]["submission.csv"] != score["submission_sha256"]:
            raise RuntimeError("Generated submission differs from the competition archive.")
    return dict(model=name, mode=mode, correct=tally, validation_sha256=sha(record_path),
                lora_parameters=choice["lora_parameters"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-inputs", action="store_true")
    p.add_argument("--test", action="store_true", help="Generate test once after verified GPU validation")
    p.add_argument("model", nargs="?", choices=("guard", "no_kl_s733"))
    p.add_argument("--mode", choices=("archive", "gpu"), default="archive")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.check_inputs:
        inputs = load(PROJECT / "configs/official_inputs.json")
        for filename in ("reward.py", "baseline.py", "train.csv", "validation.csv", "test.csv", "sample_submission.csv"):
            if sha(filename) != inputs[filename]:
                raise ValueError(filename)
        print("Verified six official input files.")
        return
    if not a.model or (a.test and a.mode != "gpu"):
        p.error("Specify a model and use --mode gpu for test generation.")
    print(json.dumps(evaluate(a.model, a.mode, a.output, a.test), indent=2))


if __name__ == "__main__":
    main()
