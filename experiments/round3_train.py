"""GRPO with training-only guided exploration and a curriculum over official training IDs."""
import argparse
from collections import Counter, defaultdict
import json
import random
import re

from experiments.round3_common import (CUES, ROOT, START, TARGET, censor, digest, equation, family,
    probability, prompt, trace_parts, train_rows, work, write)
from experiments import train as base


class Schedule:
    def __init__(self, rows, steps, seed, adaptive):
        self.steps, self.adaptive = steps, adaptive
        self.rng = random.Random(seed)
        self.cue_rng = random.Random(seed+1)
        self.count = 0
        self.seen = Counter()
        self.last = {}
        self.other = defaultdict(list)
        history=defaultdict(list)
        for line in (START.parent/"rollouts.jsonl").read_text().splitlines():
            r=json.loads(line)
            history[r["id"]].append(int(r["correct"]))
        parent_train=ROOT.parent/"round2/verification/hard50_plain/train/work_96/validation.jsonl"
        preds={r["id"]:r["prediction"] for r in map(json.loads,parent_train.read_text().splitlines())}
        self.hard=[]
        for r in rows:
            if family(r)==TARGET:
                self.hard.append(r)
            else:
                self.other[family(r)].append(r)
        # At the start, prefer questions for which this policy family has already found a correct outcome.
        self.rng.shuffle(self.hard)
        def readiness(row):
            vals=history[row["id"]]
            return (int(preds[row["id"]]==int(row["answer"])), sum(vals)/len(vals) if vals else 0)
        self.hard.sort(key=readiness,reverse=True)
        self.families=sorted(self.other)
        for group in self.other.values():
            self.rng.shuffle(group)
        self.replay_count=0

    def draw(self, step, prefix, cue):
        position=self.count
        self.count+=1
        frac=step/self.steps
        if position%4==3:
            key=self.families[self.replay_count%5]
            row=self.other[key][(self.replay_count//5)%len(self.other[key])]
            self.replay_count+=1
            origin="replay"
        else:
            limit=max(1,round(len(self.hard)*min(1.0,0.40+frac*1.8)))
            pool=self.hard[:limit]
            mixed=[r for r in pool if self.last.get(r["id"])=="mixed" and self.seen[r["id"]]<3]
            if self.adaptive and mixed and self.rng.random()<0.32:
                row=self.rng.choice(mixed)
                origin="retry_mixed"
            else:
                low=min(self.seen[r["id"]] for r in pool)
                row=self.rng.choice([r for r in pool if self.seen[r["id"]]==low])
                origin="coverage"
        self.seen[row["id"]]+=1
        prob=max(0,1-frac/.70)*.95 if prefix else 0
        selected=cue if family(row)==TARGET and self.cue_rng.random()<prob else "plain"
        return row,selected,origin


def setup(args):
    build=base.make_grpo
    def custom(model,tok,bf16,rows,config,stream):
        trainer,observer=build(model,tok,bf16,rows,config,stream)
        schedule=Schedule(rows,args.steps,args.seed,args.adaptive)
        idx={r["id"]:r for r in rows}
        original=trainer._generate_and_score_completions
        step=0
        def select(items):
            nonlocal step
            assert len(items)==8
            batch=[]
            for _ in range(2):
                r,cue,origin=schedule.draw(step,args.fade,args.cue)
                for _ in range(4):
                    # TRL mutates conversational prompts, so each completion gets its own message objects.
                    dialogue=work(r["expression"])
                    dialogue[-1]["content"]+=CUES[cue]
                    batch.append(dict(prompt=dialogue,answer=int(r["answer"]),row_id=r["id"],
                                      form=family(r),cue=cue,origin=origin))
            step+=1
            return original(batch)
        trainer._generate_and_score_completions=select
        def reward(completions,answer,row_id,form,cue,origin,completion_ids,**kwargs):
            texts=[]
            for item,c in zip(completions,cue,strict=True):
                content=item[0]["content"]; mark="Work:"+CUES[c]
                assert content.startswith(mark)
                texts.append(content[len(mark):])
            raw=observer(texts,answer,row_id,form,completion_ids)
            stems=[prompt(tok,idx[k]["expression"],c) for k,c in zip(row_id,cue)]
            traces=[re.split(r"(?im)^\s*FINAL\s*:",t,maxsplit=1)[0].rstrip() for t in texts]
            was_training=model.training
            model.eval()
            try:
                empty=probability(model,tok,stems,[""]*len(texts),answer)
                visible=probability(model,tok,stems,traces,answer)
                if args.robust:
                    redacted=[censor(t,g) for t,g in zip(traces,answer)]
                    maskprob=probability(model,tok,stems,redacted,answer)
                    bag=[" "+" ".join(re.findall(r"\d+",t)) if re.search(r"\d",t) else "" for t in redacted]
                    bagprob=probability(model,tok,stems,bag,answer)
            finally:
                model.train(was_training)
            values=[]
            with (config.output/"shaping.jsonl").open("a",encoding="utf8") as fp:
                for i,r in enumerate(raw):
                    delta=visible[i]-empty[i]
                    diag={}
                    if args.robust:
                        delta=maskprob[i]-max(empty[i],bagprob[i]) if equation(traces[i]) else 0.
                        diag=dict(censored=maskprob[i],numbers_only=bagprob[i])
                    score=1. if r==1. else r+.25*delta
                    values.append(score)
                    fp.write(json.dumps(dict(step=step,id=row_id[i],cue=cue[i],origin=origin[i],
                      p_raw=visible[i],p_empty=empty[i],outcome=r,score=score,**diag))+"\n")
            for i in (0,4):
                n=sum(r==1 for r in raw[i:i+4])
                schedule.last[row_id[i]]="mixed" if 0<n<4 else "flat"
            return values
        trainer.reward_funcs=[reward]
        trainer.reward_func_names=["robust_likelihood" if args.robust else "likelihood"]
        return trainer,observer
    base.make_grpo=custom


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("name"); p.add_argument("--fade",action="store_true")
    p.add_argument("--adaptive",action="store_true"); p.add_argument("--robust",action="store_true")
    p.add_argument("--steps",type=int,default=96); p.add_argument("--seed",type=int,default=47)
    p.add_argument("--lr",type=float,default=3e-5); p.add_argument("--init",type=Path,default=START)
    a=p.parse_args()
    a.cue=json.loads((ROOT/"probe/choice.json").read_text())["training"] if a.fade else "plain"
    a.method,a.reward,a.beta,a.group_size="grpo","starter",.005,4
    a.targets,a.rank,a.epochs=["q_proj","v_proj","o_proj","down_proj"],4,0
    a.completion_length,a.temperature,a.save_steps=128,.9,0
    a.output=ROOT/"models"/a.name
    a.round3_sources={x:digest(Path("experiments")/x) for x in ["round3_common.py","round3_train.py"]}
    a.curriculum_sources={str(x):digest(x) for x in [START.parent/"rollouts.jsonl",
        Path("round2/verification/hard50_plain/train/work_96/validation.jsonl")]}
    train_rows()
    setup(a)
    base.train(a)
