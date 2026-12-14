"""Frozen Guard proposals on original update-train questions. Only final answers label branches."""
from collections import Counter, defaultdict
import json
import re
import time
from pathlib import Path

from experiments.round3_common import FINAL, digest, generate, get_model, prompt, ranked, write
from experiments.round5_lab import TARGET, family, partitions
from experiments.round6_data import FORMS
from reward import parse_answer
import torch
import torch.nn.functional as F

ROOT = Path("round7")
PARENT = Path("round6/best/adapter")
BANK = ROOT / "bank"
PARENT_HASH = "ee4438a6613d25ed8463b19183d6724047338cf0b3acf12df9589d1d7b0a7654"


def sites(text, enc, digits):
    work = FINAL.split(text, maxsplit=1)[0]
    groups = defaultdict(list)
    for match in re.finditer(r"=\s*(-?[0-9]+)", work):
        line = work[work.rfind("\n", 0, match.start()) + 1:match.start()].strip()
        field = line.partition(":")[0].lower() if ":" in line else "equation"
        if field == "shift":
            continue
        for j, (lo, hi) in enumerate(enc.offset_mapping):
            if match.start(1) <= lo < hi <= match.end(1) and enc.input_ids[j] in digits:
                groups[field].append(j)
    return groups


@torch.inference_mode()
def mine():
    assert digest(PARENT / "adapter_model.safetensors") == PARENT_HASH
    train, _, _ = partitions()
    rows = [row for form, count in zip(FORMS, [32, 60, 104, 40, 64, 205], strict=True)
            for row in ranked([r for r in train if family(r) == form], "round7-originals")[:count]]
    model, tok = get_model(PARENT)
    digits = tok.convert_tokens_to_ids(list("0123456789"))
    core = model.get_base_model()
    weights = core.lm_head.weight[digits]
    BANK.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    counts = Counter()
    with (BANK / "natural.jsonl").open("x", encoding="utf8") as natural, (BANK / "branches.jsonl").open("x", encoding="utf8") as branches:
        for off in range(0, len(rows), 16):
            batch = rows[off:off+16]
            prompts = [prompt(tok, r["expression"], "first") for r in batch]
            texts = generate(model, tok, prompts)
            stems = [tok.encode(p, add_special_tokens=False) for p in prompts]
            encs = [tok(t, add_special_tokens=False, return_offsets_mapping=True) for t in texts]
            seqs = [s + e.input_ids for s, e in zip(stems, encs)]
            xy = tok.pad({"input_ids": seqs}, padding=True, return_tensors="pt").to("cuda")
            pos = xy.attention_mask.cumsum(1).sub(1).clamp_min(0)
            h = core.model(**xy, position_ids=pos, use_cache=False).last_hidden_state
            scores = F.linear(h, weights).float()
            cases = []
            gold = {r["id"]:int(r["answer"]) for r in batch}
            for k, (r, stem, enc, text) in enumerate(zip(batch, stems, encs, texts, strict=True)):
                result = parse_answer(text) == gold[r["id"]]
                natural.write(json.dumps(dict(id=r["id"], completion=text, correct=result)) + "\n")
                for field, places in sites(text, enc, digits).items():
                    positions = [xy.input_ids.shape[1]-len(seqs[k])+len(stem)+j-1 for j in places]
                    vals, ix = scores[k, positions].topk(3)
                    gap = vals[:, 0] - vals[:, 1]
                    choice = int(gap.argmin())
                    j = places[choice]
                    cases.append(dict(id=r["id"], form=family(r), field=field, stem_length=len(stem),
                        context=stem+enc.input_ids[:j], tokens=[digits[x] for x in ix[choice].tolist()],
                        logits=vals[choice].tolist(), natural_correct=result))
            forks = [(case, token) for case in cases for token in case["tokens"]]
            for j in range(0, len(forks), 24):
                chunk = forks[j:j+24]
                ctx = [c["context"]+[t] for c,t in chunk]
                xy = tok.pad({"input_ids":ctx}, padding=True, return_tensors="pt").to("cuda")
                cap = max(1, max(128-len(ids)+c["stem_length"] for ids,(c,_) in zip(ctx,chunk)))
                y = model.generate(**xy, do_sample=False, max_new_tokens=cap, use_cache=True,
                                   pad_token_id=tok.pad_token_id)[:,xy.input_ids.shape[1]:].tolist()
                for ids, tail, (c, _) in zip(ctx,y,chunk,strict=True):
                    completion = tok.decode((ids[c["stem_length"]:]+tail)[:128], skip_special_tokens=True)
                    c.setdefault("completions", []).append(completion)
                    c.setdefault("correct", []).append(parse_answer(completion)==gold[c["id"]])
            for case in cases:
                branches.write(json.dumps(case)+"\n")
                key = case["form"]+"/"+case["field"]
                counts[key+"/sites"] += 1
                counts[key+"/mixed"] += 0 < sum(case["correct"]) < 3
            natural.flush()
            branches.flush()
            print("mined", min(off+16,len(rows)),len(rows),flush=True)
    write(BANK/"manifest.json", dict(originals=len(rows), ids=[r["id"] for r in rows], counts=counts,
          train_sha256=digest(Path("train.csv")), parent_sha256=PARENT_HASH, source_sha256=digest(Path(__file__)),
          files={p.name:digest(p) for p in BANK.glob("*.jsonl")}, seconds=time.monotonic()-start,
          peak_gib=torch.cuda.max_memory_allocated()/2**30, gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    mine()
