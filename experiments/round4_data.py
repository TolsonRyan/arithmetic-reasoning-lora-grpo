"""Round four uses only official rows. This module never computes an intermediate result."""
from collections import defaultdict
import hashlib
import random
import re
from pathlib import Path

from experiments.round3_common import TARGET, family, ranked, train_rows

ROOT = Path("round4")
PARENTS = {"fixed": ("fixed_early", "first"), "self": ("self_seed73", "plain")}
MUL = re.compile(r"(?<![\d.])(\d+)\s*(?:\*|×|\\times|\\cdot|[xX])\s*(\d+)\s*=\s*"
                 r"([-+]?(?:\d{1,3}(?:,\d{3})+|\d+))(?!\d|\.\d)")


def operands(row):
    return re.findall(r"\d+", row["expression"])[:2]


def pair(row):
    return tuple(sorted(operands(row)))


def nonzero(row):
    return all(not x.endswith("0") for x in operands(row))


def proposal(row, text):
    if family(row) == TARGET:
        before = re.split(r"(?im)^\s*FINAL\s*:", text, maxsplit=1)[0]
        for match in MUL.finditer(before):
            if tuple(sorted(match.group(1, 2))) == pair(row):
                return match
    return None


def pools():
    rows = train_rows()
    hard = [r for r in rows if family(r) == TARGET]
    keys = sorted({pair(r) for r in hard}, key=lambda k: hashlib.sha256(
        ("r4-pair|" + "/".join(k)).encode()).digest())
    excluded = set(keys[:55])
    screen = [r for r in hard if pair(r) in excluded]
    other = defaultdict(list)
    for r in rows:
        if family(r) != TARGET:
            other[family(r)].append(r)
    for form, group in sorted(other.items()):
        screen.extend(ranked(group, "r4-screen-" + form)[:12])
    ids = {r["id"] for r in screen}
    return [r for r in rows if r["id"] not in ids], screen


def schedule(rows, steps, seed):
    rng = random.Random(seed)
    pools_by_key = defaultdict(list)
    for r in rows:
        key = ("nonzero" if nonzero(r) else "zero") if family(r) == TARGET else family(r)
        pools_by_key[key].append(r)
    decks = {}
    def draw(key):
        if not decks.get(key):
            decks[key] = rng.sample(pools_by_key[key], len(pools_by_key[key]))
        return decks[key].pop()
    other = sorted(set(pools_by_key) - {"nonzero", "zero"})
    for step in range(steps):
        # All four groups use original, unmodified expressions. Fade easy anchors after one third.
        anchor_period = 3 if step < steps // 3 else 8
        yield [draw("nonzero"), draw("nonzero"), draw("zero" if step % anchor_period == 0 else "nonzero"),
               draw(other[step % len(other)])]
