"""Produce the locked round-six guard submission once; audit existing artifacts offline."""
import argparse
import json
from pathlib import Path

from experiments.round5_submit import (MODEL, REV, PREFILL, TEMPLATE, execute, rows, save, sha,
                                      AutoModelForCausalLM, AutoTokenizer, PeftModel, torch, parse_answer)

ROOT = Path("round7")
DEST = ROOT / "submission_guard"
AUDIT = ROOT / "submission_audit"
ADAPTER = Path("round6/best/adapter")
WEIGHT = "ee4438a6613d25ed8463b19183d6724047338cf0b3acf12df9589d1d7b0a7654"
OLD = Path("round5/submission/submission.csv")
OLD_HASH = "c919574286c2f080e53ca1cead66d573989333d59c226cc8d737cc7e82d01d85"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def audit():
    manifest = read(DEST / "manifest.json")
    assert sha(OLD) == OLD_HASH
    assert sha("round6/submission_split/submission.csv") == "47944257f0556d1ae555f62594817802ce2c279bcc0efb1b44749e207efeed33"
    assert sha(ADAPTER / "adapter_model.safetensors") == manifest["lock"]["adapter_sha256"] == WEIGHT
    assert sha("reward.py") == manifest["lock"]["parser_sha256"]
    for path, expected in manifest["code"].items():
        assert sha(path) == expected
    for filename, expected in manifest["test"]["hashes"].items():
        assert sha(DEST / filename) == expected
    records = [json.loads(line) for line in (DEST / "test.jsonl").read_text().splitlines()]
    table = rows(DEST / "submission.csv")
    assert list(table[0]) == ["id","answer"]
    assert len(records) == len(table) == len({r["id"] for r in table}) == 600
    assert all(s["id"] == r["id"] == ref["id"] and int(s["answer"]) == parse_answer(r["completion"]) == r["prediction"]
               for s, r, ref in zip(table, records, rows("sample_submission.csv"), strict=True))
    for filename, expected in manifest["validation"]["hashes"].items():
        assert sha(AUDIT / "validation" / filename) == sha(ADAPTER.parent / filename) == expected
    print("Verified 300 validation and 600 test records", sha(DEST / "submission.csv"), flush=True)


def predict():
    if DEST.exists():
        raise FileExistsError("The test generation already has an archive; use audit.")
    cfg = read("round6/best/inference.json")
    ver = read("round6/verification.json")
    assert cfg["revision"] == REV and cfg["template"] == TEMPLATE and cfg["prefill"] == PREFILL
    assert all(cfg[k] == v for k,v in dict(model=MODEL, padding="left", attention="sdpa", beams=1, do_sample=False, num_return_sequences=1, order="official", cue="first", parser_sha256=sha("reward.py")).items())
    assert cfg["batch"] == 8 and cfg["dtype"] == "bf16" and cfg["max_new_tokens"] == 128
    assert sha(ADAPTER / "adapter_model.safetensors") == cfg["adapter_sha256"] == WEIGHT
    assert sha(ADAPTER / "adapter_config.json") == "930f73e0f2c9fd7a1d0bd023fba96c9208bd5dbb51f61838c303969df92b0b4e"
    assert sha(OLD) == OLD_HASH
    assert sha("round6/submission_split/submission.csv") == "47944257f0556d1ae555f62594817802ce2c279bcc0efb1b44749e207efeed33"
    assert all(sha(path) == ver["official_hashes"][path] for path in ("test.csv","validation.csv","sample_submission.csv","reward.py"))
    base_file = Path(".local/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots") / REV / "model.safetensors"
    assert sha(base_file) == cfg["base_sha256"]
    tok = AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True,padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    assert base.config._commit_hash == REV
    model = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False).eval()
    assert not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for n,p in model.named_parameters() if ".lora_" in n) == 995328
    code = {p:sha(p) for p in ("experiments/round7_submit.py","experiments/round5_submit.py","reward.py")}
    AUDIT.mkdir(parents=True, exist_ok=True)
    save(AUDIT / "lock.json",dict(config=cfg,code=code,old_csv_sha256=OLD_HASH))
    validation = execute(model,tok,"validation",AUDIT / "validation")
    assert validation["hashes"] == {"validation.csv":ver["csv_sha256"],"validation.jsonl":ver["replay_text_sha256"]}
    save(AUDIT / "validation_replay.json",validation)
    test = execute(model,tok,"test",DEST)
    save(DEST / "manifest.json",dict(lock=cfg,code=code,validation=validation,test=test,
                                     previous_csv_sha256=OLD_HASH,gpu=torch.cuda.get_device_name(),torch=torch.__version__))
    audit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["predict","audit"])
    predict() if parser.parse_args().mode == "predict" else audit()
