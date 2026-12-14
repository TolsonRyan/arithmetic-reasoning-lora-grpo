"""Matched fixed-deployment-prompt GRPO arms. The early arm sees only model-written product text."""
import argparse
import json
from pathlib import Path
import re

from experiments import round3_train as train
from experiments.round3_common import ROOT, START, TARGET, censor, digest


def first_product(text):
    # Read only the model's own text. Never calculate or look up a product.
    match=re.search(r"(?is)(?:\d\s*(?:\*|×|\\times|\\cdot|\bx\b)\s*\d+[^=\n]{0,12}=\s*"
                    r"(?:\\\()?\s*[-+]?\d[\d,]*)",text)
    if match:
        return text[:match.end()]
    # With 'First, compute the product:' the first line can be just a proposed number.
    bare=re.match(r"^\s*[-+]?\d[\d,]*(?=\s*(?:\n|\.\s+[A-Za-z]|$))",text)
    return text[:bare.end()] if bare else ""


def run(args):
    policy=train.Schedule
    class FirstSchedule(policy):
        def draw(self,step,prefix,cue):
            row,selected,origin=super().draw(step,prefix,cue)
            return row,("first" if selected=="plain" else selected),origin
    train.Schedule=FirstSchedule
    prob=train.probability
    def credit(model,tok,stems,traces,answers):
        if args.credit=="early" and any(traces):
            clipped=[]
            for s,t,y in zip(stems,traces,answers,strict=True):
                if re.search(r"Calculate \d+ \* \d+ - \d+\.",s):
                    clipped.append(censor(first_product(t),y))
                else:
                    clipped.append(t)
            traces=clipped
        return prob(model,tok,stems,traces,answers)
    train.probability=credit
    args.fade=True; args.robust=False; args.adaptive=True
    args.cue=json.loads((ROOT/"probe/choice.json").read_text())["training"]
    args.method,args.reward,args.beta,args.group_size="grpo","starter",.005,4
    args.targets,args.rank,args.epochs=["q_proj","v_proj","o_proj","down_proj"],4,0
    args.completion_length,args.temperature,args.save_steps=128,.9,0
    args.output=ROOT/"models"/args.name
    args.round3_sources={n:digest(Path("experiments")/n) for n in
                         ["round3_common.py","round3_train.py","round3_product.py"]}
    args.curriculum_sources={str(x):digest(x) for x in [START.parent/"rollouts.jsonl",
        Path("round2/verification/hard50_plain/train/work_96/validation.jsonl")]}
    train.train_rows()
    train.setup(args)
    train.base.train(args)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name"); p.add_argument("--credit",choices=["full","early"],required=True)
    p.add_argument("--seed",type=int,default=47); p.add_argument("--steps",type=int,default=120)
    p.add_argument("--lr",type=float,default=3e-5); p.add_argument("--init",type=Path,default=START)
    run(p.parse_args())
