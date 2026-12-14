"""One fixed prompt, one greedy generation per official train/validation question."""
import argparse
import json
from pathlib import Path

from experiments.round3_common import CUES, ROOT, START, work
from experiments import round2


def evaluate(adapter,name,cues,split="validation",root=None,cap=128):
    dest=(root or ROOT/"eval")/name
    def dialogue(expr, cue):
        msg=work(expr)
        msg[-1]["content"]+=CUES[cue]
        return msg
    for cue in cues:
        round2.PROMPTS[cue]=lambda x,c=cue:dialogue(x,c)
    missing=[]
    for c in dict.fromkeys(cues):
        path=dest/f"{c}_{cap}"/"metrics.json"
        if path.is_file():
            old=json.loads(path.read_text())
            if (Path(old["adapter"]),old["prompt"],old["split"],old["cap"])!=(Path(adapter),c,split,cap):
                raise ValueError(f"Existing evaluation uses different inputs: {path}")
        else:
            missing.append(c)
    if missing:
        round2.evaluate(argparse.Namespace(adapter=adapter,prompts=missing,caps=[cap],output=dest,split=split,per_form=0))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name"); p.add_argument("--adapter",type=Path,default=START)
    p.add_argument("--cue",choices=CUES,nargs="+"); p.add_argument("--root",type=Path)
    p.add_argument("--cap",type=int,choices=[96,128],default=128)
    p.add_argument("--split",choices=["train","validation"],default="validation")
    a=p.parse_args()
    cues=a.cue or ["plain",json.loads((ROOT/"probe/choice.json").read_text())["fixed"]]
    evaluate(a.adapter,a.name,cues,a.split,a.root,a.cap)
