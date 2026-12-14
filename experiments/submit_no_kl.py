"""Replay and package no_kl_s733 with the original Guard generation loop."""
import argparse
import json
from pathlib import Path

from experiments.round5_submit import (
    MODEL, REV, TEMPLATE, PREFILL, AutoModelForCausalLM, AutoTokenizer,
    PeftModel, execute, parse_answer, rows, save, sha, torch,
)

ADAPTER = Path("round7/models/no_kl_s733/adapter")
DEST = Path("round7/submission_no_kl_s733")
PINNED = Path("round7/eval/no_kl_s733/validation_bf16_original8/metrics.json")
WEIGHT = "514f5f67c9fd585460ce863d80186d484c66f0e2f960c6f81c8505efe78eef4a"
ADAPTER_CONFIG = "976a6462fcd9a77915f29a2c05fc5088c531c22097e141a928772f744330afd1"
VALIDATION = "2e905f3735f2a9147bf9e1c82e2b9a2b8a4c8a5007a5df3558872f044258739c"
PREVIOUS = {
    "round5/submission/submission.csv": "c919574286c2f080e53ca1cead66d573989333d59c226cc8d737cc7e82d01d85",
    "round6/submission_split/submission.csv": "47944257f0556d1ae555f62594817802ce2c279bcc0efb1b44749e207efeed33",
    "round7/submission_guard/submission.csv": "786a7de39a0a015d74c9ec561481c0a89765b4090b55325680161263e6ca6d63",
}
COUNTS = dict(all=299, easy=100, medium=100, hard=99)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def score(folder):
    labels = rows("validation.csv")
    predictions = rows(folder / "validation.csv")
    tally = dict.fromkeys(COUNTS, 0)
    for label, prediction in zip(labels, predictions, strict=True):
        assert label["id"] == prediction["id"]
        correct = int(label["answer"]) == int(prediction["answer"])
        tally["all"] += correct
        tally[label["difficulty"]] += correct
    assert tally == COUNTS
    return tally


def lock():
    original = read("round6/best/inference.json")
    controls = dict(model=MODEL, revision=REV, template=TEMPLATE, prefill=PREFILL,
                    dtype="bf16", attention="sdpa", padding="left", order="official", cue="first",
                    batch=8, do_sample=False, beams=1, num_return_sequences=1, max_new_tokens=128,
                    parser_sha256=sha("reward.py"))
    assert all(original[key] == val for key, val in controls.items())
    official = read("round6/verification.json")["official_hashes"]
    assert all(sha(p) == official[p] for p in ("test.csv", "sample_submission.csv", "validation.csv", "reward.py"))
    assert all(sha(p) == expected for p, expected in PREVIOUS.items())
    assert sha(ADAPTER / "adapter_model.safetensors") == WEIGHT == read(PINNED)["adapter_sha256"]
    assert sha(ADAPTER / "adapter_config.json") == ADAPTER_CONFIG
    assert sha(PINNED.parent / "records.jsonl") == VALIDATION == read(PINNED)["records_sha256"]
    return {**controls, "model_choice":"no_kl_s733", "adapter":ADAPTER.as_posix(),
            "base_sha256":original["base_sha256"], "adapter_sha256":WEIGHT,
            "adapter_config_sha256":ADAPTER_CONFIG, "validation_jsonl_sha256":VALIDATION,
            "command":"python -m experiments.submit_no_kl predict"}


def audit(dest):
    manifest = read(dest / "manifest.json")
    assert manifest["lock"] == lock()
    assert all(sha(p) == h for p, h in manifest["code"].items())
    for section, folder in (("validation", dest / "validation"), ("test", dest)):
        assert all(sha(folder / p) == h for p, h in manifest[section]["hashes"].items())
    assert sha(dest / "validation/validation.jsonl") == VALIDATION
    assert score(dest / "validation") == manifest["validation"]["correct_by_difficulty"]
    table = rows(dest / "submission.csv")
    trace = [json.loads(line) for line in (dest / "test.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(trace) == len(table) == len({r["id"] for r in table}) == 600
    assert list(table[0]) == ["id", "answer"]
    for reference, record, prediction in zip(rows("sample_submission.csv"), trace, table, strict=True):
        assert reference["id"] == record["id"] == prediction["id"]
        assert parse_answer(record["completion"]) == record["prediction"] == int(prediction["answer"])
    print("Verified validation 299/300 and 600 test predictions:", sha(dest / "submission.csv"), flush=True)


def predict(dest, validation_only=False):
    if dest.exists():
        raise FileExistsError(dest)
    config = lock()
    base_file = Path(".local/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots") / REV / "model.safetensors"
    assert sha(base_file) == config["base_sha256"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    assert base.config._commit_hash == REV
    model = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False).eval()
    assert not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for n, p in model.named_parameters() if ".lora_" in n) == 995328
    work = dest if validation_only else dest.with_name(dest.name + "_validation_staging")
    valid = execute(model, tokenizer, "validation", work)
    assert valid["hashes"]["validation.jsonl"] == VALIDATION
    valid["correct_by_difficulty"] = score(work)
    print("Validation byte-equivalent:", valid, flush=True)
    if validation_only:
        save(work / "validation_manifest.json", valid)
        return
    test = execute(model, tokenizer, "test", dest)
    import shutil
    shutil.copytree(work, dest / "validation")
    code = {p:sha(p) for p in ("experiments/submit_no_kl.py", "experiments/round5_submit.py", "reward.py")}
    save(dest / "manifest.json", dict(lock=config, code=code, validation=valid, test=test,
         previous_submissions=PREVIOUS, gpu=torch.cuda.get_device_name(), torch=torch.__version__))
    audit(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("predict", "audit", "validate"))
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    dest = a.output or (DEST if a.mode != "validate" else Path("round7/no_kl_validation_replay"))
    if a.mode == "audit":
        audit(dest)
    else:
        predict(dest, validation_only=a.mode == "validate")
