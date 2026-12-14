"""Compare exact matches, paired changes, and sampled rollouts for completed runs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import groupby
from math import comb
from pathlib import Path
from random import Random

from research.profile_data import ROOT, family, read_split
from reward import INVALID, parse_answer


def read_predictions(csv_path, trace_path, rows):
    with csv_path.open(encoding="utf-8", newline="") as stream:
        preds = list(csv.DictReader(stream))
    predictions = []
    with trace_path.open(encoding="utf-8") as stream:
        for row, prediction, trace_line in zip(rows, preds, stream, strict=True):
            trace = json.loads(trace_line)
            ans = parse_answer(trace["completion"])
            if row["id"] != prediction["id"] or row["id"] != trace["id"]:
                raise ValueError(f"Validation IDs differ at {row['id']}")
            if ans != int(prediction["answer"]) or ans != trace["prediction"]:
                raise ValueError(f"Stored prediction differs from parser at {row['id']}")
            predictions.append((ans, trace["completion"]))
    return predictions


def counts(rows, predictions, baseline):
    scores = defaultdict(Counter)
    for row, (prediction, _), (base_prediction, _) in zip(rows, predictions, baseline, strict=True):
        answer = int(row["answer"])
        valid, base_valid = prediction != INVALID, base_prediction != INVALID
        correct, base_correct = prediction == answer, base_prediction == answer
        form = family(row)
        for group in ["all", row["difficulty"], form, "compound" if form.count("N") == 3 else "single"]:
            scores[group].update(
                total=1, valid=valid, correct=correct,
                last_digit_matches=valid and abs(prediction) % 10 == abs(answer) % 10,
                same_digit_width=valid and len(str(abs(prediction))) == len(str(abs(answer))),
                fixed=correct and not base_correct, regressed=base_correct and not correct,
                fixed_both_legal=valid and base_valid and correct and not base_correct,
                regressed_both_legal=valid and base_valid and base_correct and not correct,
            )
    return scores


def rollout_counts(path, group_size):
    if not path.is_file():
        return None
    scores = defaultdict(Counter)
    with path.open(encoding="utf-8") as stream:
        records = map(json.loads, stream)
        for (_, row_id), group in groupby(records, key=lambda x: (x["batch"], x["id"])):
            # The sampler can only repeat a prompt within its current group.
            entries = list(group)
            if len(entries) != group_size:
                raise ValueError(f"Unexpected group size for {row_id}")
            correct = sum(entry["correct"] for entry in entries)
            valid = sum(entry["valid"] for entry in entries)
            tokens = sum(entry["tokens"] for entry in entries)
            varied_reward = len({entry["reward"] for entry in entries}) > 1
            for key in ["all", entries[0]["form"]]:
                scores[key].update(
                    groups=1, completions=len(entries), correct=correct, valid=valid,
                    any_correct=correct > 0, mixed_correct=0 < correct < len(entries),
                    no_correct_reward_variation=correct == 0 and varied_reward,
                    varied_reward=varied_reward, tokens=tokens,
                )
    return scores


def paired(rows, reference, candidate):
    differences = defaultdict(list)
    changes = {"fixed": [], "regressed": []}
    for row, (before, before_text), (after, after_text) in zip(rows, reference, candidate, strict=True):
        truth = int(row["answer"])
        delta = int(after == truth) - int(before == truth)
        differences[family(row)].append(delta)
        if delta:
            key = "fixed" if delta > 0 else "regressed"
            changes[key].append(dict(id=row["id"], expression=row["expression"], form=family(row),
                                     answer=truth, before=before_text, after=after_text))
    fixed, regressed = (len(items) for items in changes.values())
    flips = fixed + regressed
    p_value = min(1.0, 2 * sum(comb(flips, i) for i in range(min(fixed, regressed) + 1)) / 2**flips)
    rng = Random(42)
    samples = sorted(
        sum(sum(rng.choices(group, k=len(group))) for group in differences.values()) / len(rows)
        for _ in range(4000)
    )
    by_form = {
        form: dict(fixed=deltas.count(1), regressed=deltas.count(-1))
        for form, deltas in differences.items()
    }
    return dict(fixed=fixed, regressed=regressed, net_correct=fixed-regressed,
                mcnemar_exact_p=p_value, descriptive_bootstrap_95=[samples[100], samples[3899]],
                by_form=by_form, examples={key: values[:10] for key, values in changes.items()})


def compare(destination):
    _, rows = read_split("validation")
    folder = ROOT / "research/base_validation"
    baseline = read_predictions(folder / "predictions.csv", folder / "predictions.jsonl", rows)
    result = {"frozen": {"validation": counts(rows, baseline, baseline)}}
    saved_predictions = {"frozen": baseline}
    for folder in sorted((ROOT / "runs").iterdir()):
        if not all((folder / name).is_file() for name in ("validation.jsonl", "stats.json", "config.json")):
            continue
        predictions = read_predictions(folder / "validation.csv", folder / "validation.jsonl", rows)
        stats = json.loads((folder / "stats.json").read_text(encoding="utf-8-sig"))
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        result[folder.name] = dict(validation=counts(rows, predictions, baseline),
                                   training=stats,
                                   rollouts=rollout_counts(folder / "rollouts.jsonl", cfg.get("group_size", 4)))
        saved_predictions[folder.name] = predictions
        reference = Path(cfg["init"]).parent.name if cfg.get("init") else "supplied_150_s42"
        result[folder.name]["reference"] = reference if reference != folder.name else "frozen"
    for name, run in result.items():
        if name != "frozen" and run["reference"] in saved_predictions:
            run["paired"] = paired(rows, saved_predictions[run["reference"]], saved_predictions[name])
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{'Run':32} {'All':>5} {'Easy':>5} {'Med':>5} {'Hard':>5} {'Cmpd':>5} {'Valid':>5}")
    for name, run in result.items():
        data = run["validation"]
        values = [data[key]["correct"] for key in ["all", "easy", "medium", "hard", "compound"]]
        print(f"{name:32} " + " ".join(f"{v:5}" for v in [*values, data["all"]["valid"]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/comparison.json")
    compare(parser.parse_args().output)
