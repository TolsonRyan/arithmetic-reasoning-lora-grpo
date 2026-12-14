"""Replay the archived selected adapter in a fresh process, on validation only."""
import argparse
from pathlib import Path

from experiments.round6_data import read_json
from experiments.round7_submit import (MODEL,REV,TEMPLATE,PREFILL,AutoModelForCausalLM,AutoTokenizer,
                                      PeftModel,execute,save,sha,torch)


def replay(dest):
    root=Path("round7/best")
    lock=read_json(root/"inference.json")
    expected=read_json("round7/winner.json")
    assert (lock["model"],lock["revision"],lock["template"],lock["prefill"])==(MODEL,REV,TEMPLATE,PREFILL)
    assert sha(root/"adapter/adapter_model.safetensors")==expected["selected_adapter_sha256"]==lock["adapter_sha256"]
    assert sha("reward.py")==lock["parser_sha256"]
    assert all(lock[k]==v for k,v in dict(batch=8,order="official",dtype="bf16",max_new_tokens=128,
               attention="sdpa",padding="left",do_sample=False,beams=1,num_return_sequences=1).items())
    if (dest/"replay.json").exists():
        record=read_json(dest/"replay.json")
        assert record["adapter_sha256"]==lock["adapter_sha256"]
    else:
        if dest.exists():
            raise FileExistsError(f"Use a fresh validation replay path: {dest}")
        tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True,padding_side="left")
        if tok.pad_token is None:
            tok.pad_token=tok.eos_token
        base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,
                       torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda")
        assert base.config._commit_hash==REV
        model=PeftModel.from_pretrained(base,str(root/"adapter"),is_trainable=False).eval()
        record=execute(model,tok,"validation",dest)
        record.update(adapter_sha256=lock["adapter_sha256"],
                      command=".local/venv/Scripts/python.exe -m experiments.round7_replay --output "+str(dest),
                      parser_sha256=sha("reward.py"),source_sha256=sha(__file__))
        assert record["hashes"]["validation.jsonl"]==expected["fresh_records_sha256"]
        save(dest/"replay.json",record)
    for file,fingerprint in record["hashes"].items():
        assert sha(dest/file)==fingerprint
    assert sha(dest/"validation.jsonl")==sha(root/"validation.jsonl")==expected["fresh_records_sha256"]
    print("Fresh process replay matched 300 raw generations.",record["hashes"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("round7/fresh_process"))
    replay(p.parse_args().output)
