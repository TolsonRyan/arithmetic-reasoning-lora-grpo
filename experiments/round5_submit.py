"""Locked fixed_focus inference. Run from the project root on the archived CUDA environment."""
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.update(HF_HOME=str(Path(".local/hf").resolve()), HF_HUB_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", USE_TF="0", TRANSFORMERS_VERBOSITY="error")
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from reward import parse_answer

MODEL="Qwen/Qwen2.5-0.5B-Instruct"
REV="7ae557604adf67be50417f59c2c2f167def9a775"
ADAPTER=Path("round4/models/fixed_focus/adapter")
DEST=Path("round5/submission")
TEMPLATE="Calculate {expression}. Write compact arithmetic working with no prose. Finish with a new line FINAL: followed by the integer."
PREFILL="Work:\nFirst,"


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj,indent=2),encoding="utf8")


def rows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def execute(model,tok,split,dest):
    items=[(r["id"],r["expression"]) for r in rows(split+".csv")]
    ids=[k for k,_ in items]
    assert len(ids)==len(set(ids))==({"validation":300,"test":600}[split])
    if split=="test":assert ids==[r["id"] for r in rows("sample_submission.csv")]
    dest.mkdir(parents=True,exist_ok=False)
    trace=dest/(split+".jsonl"); table=dest/("submission.csv" if split=="test" else "validation.csv")
    start=time.monotonic()
    with trace.open("x",encoding="utf8") as out,torch.inference_mode():
        for i in range(0,len(items),8):
            batch=items[i:i+8]
            stems=[tok.apply_chat_template([dict(role="user",content=TEMPLATE.format(expression=expr)),
                dict(role="assistant",content=PREFILL)],tokenize=False,continue_final_message=True) for _,expr in batch]
            x=tok(stems,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
            y=model.generate(**x,do_sample=False,num_beams=1,num_return_sequences=1,max_new_tokens=128,
                             use_cache=True,pad_token_id=tok.pad_token_id)[:,x.input_ids.shape[1]:]
            for (key,_),text in zip(batch,tok.batch_decode(y,skip_special_tokens=True),strict=True):
                out.write(json.dumps(dict(id=key,completion=text,prediction=parse_answer(text)))+"\n")
            out.flush()
    records=list(map(json.loads,trace.read_text(encoding="utf8").splitlines()))
    assert [r["id"] for r in records]==ids
    with table.open("x",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["id","answer"]);writer.writeheader()
        for r in records:
            assert r["prediction"]==parse_answer(r["completion"])
            writer.writerow(dict(id=r["id"],answer=r["prediction"]))
    assert [(r["id"],int(r["answer"])) for r in rows(table)]==[(r["id"],r["prediction"]) for r in records]
    return dict(rows=len(records),batches=(len(records)+7)//8,seconds=time.monotonic()-start,
                hashes={p.name:sha(p) for p in (trace,table)})


def main():
    old=json.loads(Path("round4/verification.json").read_text())
    for f in ["reward.py","test.csv","validation.csv","sample_submission.csv"]:
        assert sha(f)==old["official_hashes"][f]
    weights=sha(ADAPTER/"adapter_model.safetensors")
    assert weights=="30117dd05bb8325a5d926b0d0e7ff7e1326a70379c341f3267570053f0162236"
    assert sha(ADAPTER/"adapter_config.json")=="4f2d7980cc2fe43b128b6a5f41c15a000c64fdf680e82bd62f3519850bdac121"
    assert not DEST.exists(), "An inference directory already exists; verify saved records instead of regenerating."
    env=json.loads(Path("research/environment.json").read_text())
    snapshot=Path(".local/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots")/REV
    assert sha(snapshot/"model.safetensors")==env["weights_sha256"]
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,padding_side="left",local_files_only=True)
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=torch.bfloat16,
                        attn_implementation="sdpa",local_files_only=True).to("cuda")
    assert base.config._commit_hash==REV
    model=PeftModel.from_pretrained(base,str(ADAPTER),is_trainable=False).eval()
    assert not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for n,p in model.named_parameters() if ".lora_" in n)==995328
    root=DEST.parent/"submission_audit";root.mkdir(parents=True,exist_ok=True)
    lock=dict(model=MODEL,revision=REV,base_sha256=env["weights_sha256"],adapter=str(ADAPTER),adapter_sha256=weights,
              parser_sha256=sha("reward.py"),script_sha256=sha(__file__),template=TEMPLATE,prefill=PREFILL,
              dtype="bfloat16",attention="sdpa",batch=8,padding="left",beams=1,do_sample=False,
              max_new_tokens=128,num_return_sequences=1,input_order="official",gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,adapter_config_sha256=sha(ADAPTER/"adapter_config.json"))
    save(root/"lock.json",lock)
    valid=execute(model,tok,"validation",root/"validation")
    assert valid["hashes"]==old["replay"]["fixed_focus"]["predictions"]
    save(root/"validation_replay.json",valid)
    result=execute(model,tok,"test",DEST)
    save(DEST/"manifest.json",dict(lock=lock,validation=valid,test=result))
    print("Validated full replay and sealed submission",result["rows"],result["hashes"]["submission.csv"])


if __name__=="__main__":main()
