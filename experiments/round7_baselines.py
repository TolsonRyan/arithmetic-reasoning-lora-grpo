"""Post-seal comparability audit of fixed historical weights under the final prompt and cap."""
from pathlib import Path
import gc

from experiments.round3_common import digest,write
from experiments.round5_lab import scores
from experiments.round6_data import read_json,read_jsonl
from experiments.round7_submit import MODEL,REV,AutoModelForCausalLM,AutoTokenizer,PeftModel,execute,torch
from research.profile_data import read_split


WEIGHTS={"frozen":None,"supplied_grpo":Path("runs/supplied_150_s42/adapter"),
         "ancestral_sft":Path("runs/r2_mlp4_9ep/adapter"),
         "first_grpo_after_sft":Path("round2/models/reason_likelihood/adapter")}
BASE_HASH="fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def run():
    seal=Path("round7/selection.json")
    assert seal.is_file()
    data=read_split("validation")[1]
    root=Path("round7/baselines")
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,local_files_only=True,padding_side="left")
    if tok.pad_token is None:
        tok.pad_token=tok.eos_token
    assert digest(Path(".local/hf/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots")/REV/"model.safetensors")==BASE_HASH
    for name,adapter in WEIGHTS.items():
        dest=root/name
        if (dest/"metrics.json").exists():
            assert read_json(dest/"metrics.json")["validation"]["hashes"]["validation.jsonl"]==digest(dest/"validation.jsonl")
            continue
        model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,local_files_only=True,
                   torch_dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda")
        assert model.config._commit_hash==REV
        if adapter is not None:
            model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
        model=model.eval().requires_grad_(False)
        written=execute(model,tok,"validation",dest)
        results=scores(data,read_jsonl(dest/"validation.jsonl"))
        write(dest/"metrics.json",dict(name=name,adapter=str(adapter) if adapter else None,base_sha256=BASE_HASH,
              adapter_sha256=digest(adapter/"adapter_model.safetensors") if adapter else None,selection_sha256=digest(seal),
              lora_parameters=sum(p.numel() for n,p in model.named_parameters() if ".lora_" in n),
              validation=written,scores=results,prompt="first",batch=8,cap=128,dtype="bf16"))
        print(name,results["all/correct"],flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    run()
