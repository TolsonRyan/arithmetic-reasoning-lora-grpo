"""Train and evaluate the hard-expression follow-up with the original gold outcome only."""
import argparse
import json
from pathlib import Path

from experiments import round2 as r


def compact(expression):
    instruction = (
        "Calculate the expression using the conventional order of operations. "
        "Write each operation and its result on its own line, using digits and equals signs. "
        "Use your first result in the next operation. Finish with a separate line FINAL: and the integer."
    )
    return [{"role": "user", "content": f"{instruction}\nExpression: {expression}"},
            {"role": "assistant", "content": "Work:"}]


def columns(expression):
    instruction = (
        "Evaluate the expression. Do parentheses first, then multiplication, then addition or subtraction. "
        "For a two-digit multiplier, split it into tens and ones, write the two partial products, "
        "and add them before continuing. Show compact equations. End on a separate line FINAL: and the integer."
    )
    return [{"role": "user", "content": f"{instruction}\nExpression: {expression}"},
            {"role": "assistant", "content": "Work:"}]


PROFILES = {"work": r.work, "compact": compact, "columns": columns}
r.PROMPTS.update(PROFILES)
SOURCE = Path("round2/models/reason_likelihood/adapter")
ROOT = Path("round2")


def evaluate(adapter, profiles, output, split="validation", per_form=0, cap=96):
    r.evaluate(argparse.Namespace(adapter=adapter, prompts=profiles, caps=[cap], split=split,
                                  per_form=per_form, output=output))


def train(name, profile):
    # The reward hook uses the same fixed prefill as generation. Alternate text stays constant across rows.
    r.PROMPTS["work"] = PROFILES[profile]
    old_subset = r.subset
    def hard_mix(rows, unused_count):
        def count(form):
            if form == "N * N - N":
                return 300
            return 100 if form.count("N") == 3 else 34
        return old_subset(rows, count)
    r.subset = hard_mix
    dest = ROOT / "models" / name
    args = argparse.Namespace(mode="train", method="grpo", mix="hard50", prompt="work", init=SOURCE,
        output=dest, seed=42, steps=140, epochs=3, rank=4, targets=["q_proj","v_proj","o_proj","down_proj"],
        lr=4e-5, beta=0.005, group_size=4, completion_length=96, temperature=0.9,
        reward="likelihood", digit_dropout=0.35, save_steps=70, fixed_profile=profile)
    try:
        r.train(args)
    finally:
        r.subset = old_subset
        r.PROMPTS["work"] = PROFILES["work"]
    manifest = dest / "config.json"
    cfg = json.loads(manifest.read_text())
    cfg["working_source_sha256"] = r.original.file_hash(__file__)
    r.original.write_json(manifest, cfg)


def pick():
    screen = ROOT / "hard_screen"
    def performance(k):
        m = json.loads((screen/f"{k}_96"/"metrics.json").read_text())["scores"]
        return (m["N * N - N"]["correct"], m["compound"]["correct"], m["all"]["correct"])
    return max(["compact", "columns"], key=performance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["screen","plain","guided","eval"])
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=["train","validation"], default="validation")
    parser.add_argument("--per-form", type=int, default=0)
    parser.add_argument("--cap", type=int, choices=[64,96,128], default=96)
    a = parser.parse_args()
    if a.mode == "screen":
        evaluate(SOURCE, list(PROFILES), ROOT/"hard_screen", split="train", per_form=25)
    elif a.mode == "eval":
        if not all([a.adapter, a.profile, a.output]):
            parser.error("eval requires --adapter, --profile and --output")
        evaluate(a.adapter, [a.profile], a.output, a.split, a.per_form, a.cap)
    else:
        name = "hard50_" + a.mode
        profile = "work" if a.mode == "plain" else pick()
        dest = ROOT/"models"/name
        if not (dest/"stats.json").is_file():
            train(name, profile)
        evaluate(dest/"adapter", [profile], ROOT/"eval"/name)
