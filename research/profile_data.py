"""Profile the supplied splits without evaluating arithmetic expressions."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STARTER_FILES = (
    "project2.pdf", "Project_2_Kaggle_Requirements.pdf", "README.md", "requirements.txt",
    "reward.py", "baseline.py", "baseline_fall26.ipynb", "train.csv", "validation.csv",
    "test.csv", "sample_submission.csv",
)


def read_split(name):
    with (ROOT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def family(row):
    return re.sub(r"[0-9]+", "N", row["expression"])


def group_families(rows):
    families = defaultdict(list)
    for row in rows:
        families[(row["difficulty"], family(row))].append(row)
    return families


def labeled_profile(rows):
    details = []
    for (level, form), group in sorted(group_families(rows).items()):
        answers = [int(row["answer"]) for row in group]
        digits = [re.findall(r"[0-9]+", row["expression"]) for row in group]
        details.append({
            "difficulty": level, "form": form, "rows": len(group),
            "operand_ranges": [[min(map(int, col)), max(map(int, col))] for col in zip(*digits)],
            "given_answer_range": [min(answers), max(answers)],
            "negative": sum(a < 0 for a in answers), "zero": answers.count(0),
            "given_answer_digits": dict(sorted(Counter(len(str(abs(a))) for a in answers).items())),
        })
    return {
        "n": len(rows), "unique_ids": len({r["id"] for r in rows}),
        "unique_expressions": len({r["expression"] for r in rows}),
        "blank_fields": sum(v == "" for row in rows for v in row.values()),
        "families": details,
    }


def main():
    train_fields, train = read_split("train")
    val_fields, validation = read_split("validation")
    test_fields, test = read_split("test")
    sample_fields, sample = read_split("sample_submission")
    test_ids = [r["id"] for r in test]
    report = {
        "sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in STARTER_FILES},
        "headers": [train_fields, val_fields, test_fields, sample_fields],
        "train": labeled_profile(train), "validation": labeled_profile(validation),
        "train_validation_exact_expression_overlap": len(
            {r["expression"] for r in train} & {r["expression"] for r in validation}
        ),
        "submission_structure": {
            "test_rows": len(test_ids), "unique_test_ids": len(set(test_ids)),
            "sample_rows": len(sample), "same_id_order": test_ids == [r["id"] for r in sample],
            "all_placeholders": all(r["answer"] == "-999999" for r in sample),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
