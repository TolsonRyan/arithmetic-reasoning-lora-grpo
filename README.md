# Arithmetic Reasoning with LoRA and GRPO

NYU Tandon Deep Learning · Fall 2026 · Project 2 · Sheng Tao

[Final report (PDF)](report/report.pdf) | [LaTeX source](report/main.tex) | [Report build](report/TEMPLATE_SOURCE.md) | [Executed notebook](Arithmetic_Reasoning.ipynb)

A frozen Qwen2.5-0.5B-Instruct model learns integer arithmetic with **995,328 trainable parameters**. Rank-4 LoRA with alpha 8 targets the query, value, output and MLP down projections. The training sequence combines supervised fine-tuning, GRPO with progressively more localized rewards, and offline digit preferences.

## Kaggle results

**55th of 75 teams · Official score 0.98571 (98.57%).** Kaggle used the higher Private score of the two selected entries. The participant confirmed the scores after the competition closed. [Final standings](https://www.kaggle.com/competitions/nyu-dl-f26-project-2/leaderboard)

| Model | Validation | Public | Private | Combined test |
|---|---:|---:|---:|---:|
| [Guard](finalists/guard/adapter/adapter_model.safetensors) | 298/300 (99.33%) | 0.98888 (178/180) | 0.98333 (413/420) | 591/600 (98.50%) |
| [no_kl_s733](finalists/no_kl_s733/adapter/adapter_model.safetensors) | 299/300 (99.67%) | 0.98888 (178/180) | **0.98571 (414/420)** | 592/600 (98.67%) |

Combined accuracy pools the disjoint Public and Private counts for descriptive purposes. Only Private accuracy determined ranking. Earlier Public / Private scores were 0.91111 / 0.90714 for fixed_focus and 0.95000 / 0.94285 for Split.

**Guard** was the stability-first research choice before Private scores were available. **no_kl_s733** was the best competition submission. Its 48 additional offline preference updates used zero additional retention KL. Its seed-751 counterpart scored 295/300 on validation. The one-answer Private difference provides little evidence of a general benefit from removing KL.

| Finalist | Files | Exact original entry point |
|---|---|---|
| Guard | [Adapter config](finalists/guard/adapter/adapter_config.json) · [CSV](finalists/guard/submission.csv) · [Protocol](configs/guard_inference.json) | [Guard inference](experiments/round7_submit.py) |
| no_kl_s733 | [Adapter config](finalists/no_kl_s733/adapter/adapter_config.json) · [CSV](finalists/no_kl_s733/submission.csv) · [Protocol](configs/no_kl_inference.json) | [Round 7 inference](experiments/submit_no_kl.py) |

[Scores and SHA-256](results/leaderboard.json) · [Method eligibility and course rules](RULES_REVIEW.md) · [Shared generation code](experiments/round5_submit.py)

| Entry | Purpose |
|---|---|
| [Executed notebook](Arithmetic_Reasoning.ipynb) | Actual metrics, reward curves, controlled experiments and error examples |
| [Training and reproduction](REPRODUCE.md) | Commands for baseline, historical alternative and the complete Guard lineage |
| [Exact submission entry point](experiments/round7_submit.py) | Original Guard generation and offline submission audit |
| [Second exact submission entry point](experiments/submit_no_kl.py) | no_kl_s733 validation gate, generation and offline audit |
| [Model evaluation entry point](tools/evaluate.py) | Score authorized validation records on CPU or regenerate validation on CUDA |
| [Inference configuration](configs/guard_inference.json) | Base revision, fixed prompt, decoding parameters and fingerprints |
| [no_kl_s733 inference configuration](configs/no_kl_inference.json) | Same protocol with the independent second checkpoint and validation fingerprint |
| [Stage lineage](configs/lineage.json) | Checkpoints, parent connections, seeds, config and history fingerprints |
| [Artifact access and AI use](PROVENANCE.md) | Distribution review, methods, credits and source links |

## Environment and data

The recorded environment used Windows, Python 3.11.4, PyTorch 2.6.0 with CUDA 12.4, and an NVIDIA RTX 4060 Laptop GPU (8 GB). A CUDA GPU with BF16 is needed for the locked replay. The executed notebook uses aggregate evidence and can run on CPU.

```powershell
py -3.11 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install -r requirements-cuda.txt
& $python -m pip install -r requirements.txt -r requirements-notebook.txt
& $python tools/execute_notebook.py --output ../notebook_replay.ipynb
```

Use `--in-process` on systems that restrict local Jupyter kernel connections. The supplied notebook outputs were generated with IPython and Matplotlib using this execution mode.

The first installation command selects CUDA 12.4 wheels on the official PyTorch index. The second installs the other project dependencies from PyPI. On Windows, reuse the same venv interpreter for both commands and for evaluation. A driver compatible with CUDA 12.4 and native BF16 are required. To diagnose a CPU-only import or a different Python environment, check the package path and build before starting a replay.

```powershell
& $python -c "import torch; print(torch.__file__, torch.__version__, torch.version.cuda); assert torch.__version__ == '2.6.0+cu124' and torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())"
```

Run `python tools/check_release.py` before adding any course files. Download the four CSVs from [Kaggle Data](https://www.kaggle.com/competitions/nyu-dl-f26-project-2/data) and the Starter Package from the NYU course page using authorized access. Keep their original bytes. For the archived experiments, place `train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`, `baseline.py` and `reward.py` at the working root. Verify them against the [official input fingerprints](configs/official_inputs.json). Only the official training questions and answers supervise optimization. The original parser is required for exact replay. Keep the project dependency files in place when extracting the Starter package.

Set the base cache in the working directory. Run this once with network access or use an existing Hugging Face cache with the exact snapshot and a `refs/main` entry that points to the pinned revision. Model and tokenizer hashes are listed in the snapshot manifest. [Snapshot manifest](configs/base_snapshot.json)

```powershell
$env:HF_HOME = Join-Path (Get-Location) '.local/hf'
& $python -c "from huggingface_hub import snapshot_download; from pathlib import Path; rev='7ae557604adf67be50417f59c2c2f167def9a775'; snap=Path(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision=rev)); refs=snap.parent.parent/'refs'; refs.mkdir(exist_ok=True); (refs/'main').write_text(rev, encoding='ascii')"
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:USE_TF = '0'
$env:PYTHONUTF8 = '1'
```

## Reproduce from the public checkout

Run from the repository root. The input check verifies the six local course files against their original SHA-256 values. Each GPU command runs validation first, verifies the archived validation fingerprint, then runs the shared original generator once on test and checks the resulting CSV. Choose fresh output directories. File fingerprints were recorded on Windows with CRLF text output. Numerical reproducibility across GPU types is untested.

~~~powershell
& $python tools/evaluate.py --check-inputs
& $python tools/evaluate.py guard --mode gpu --output artifacts/guard --test
& $python tools/evaluate.py no_kl_s733 --mode gpu --output artifacts/no_kl_s733 --test
~~~

Omit the final flag for validation alone. The aggregate notebook runs without course files. Exact training replay also requires controlled-access side trajectories described in [REPRODUCE.md](REPRODUCE.md). Authorized reviewers can request the overlay from the author through the course.

## Audit with the course-only archive

The local handoff includes `local_artifacts/project` with the original artifact paths. The historical audit commands below additionally check earlier submissions and raw transcripts in that overlay. See the distribution matrix for the status of each file.

```powershell
& $python tools/materialize.py ../local_artifacts/project ../audit_workspace
Push-Location ../audit_workspace
# Provision the pinned cache here, as above.
& $python -m experiments.round7_submit audit
& $python -m experiments.round7_replay --output round7/new_validation_replay
& $python -m experiments.submit_no_kl audit
& $python tools/evaluate.py guard
& $python tools/evaluate.py no_kl_s733 --mode gpu --output round7/new_no_kl_validation
Pop-Location
```

The first command checks 600 IDs and the exact recorded parser output. The second regenerates the 300 labeled validation predictions and compares stored hashes. A separate workspace prepared with `tools/materialize.py ... --mode guard-predict` can run the original generation command below. It checks the validation replay before writing `round7/submission_guard/submission.csv`.

```powershell
& $python -m experiments.round7_submit predict
```

For the second entry, use a workspace prepared with `--mode no-kl-predict`. It retains the Guard entry as audit evidence and reserves a fresh output path for the second entry.

```powershell
& $python -m experiments.submit_no_kl predict
```

The optional Notebook cell uses `ARITHMETIC_EVAL_MODE=archive` to reread and score both validation archives, or `ARITHMETIC_EVAL_MODE=gpu` to regenerate official validation for selected models. Set `ARITHMETIC_EVAL_MODELS=guard,no_kl_s733` and optionally `ARITHMETIC_EVAL_OUTPUT=artifacts/notebook_eval`. The GPU mode expects new output directories. Training and test submission are separate entry points.

The exact test protocol uses the pinned model revision, one adapter per submission, BF16, SDPA, left padding, original CSV order, batch 8, one greedy completion with one beam and at most 128 new tokens, and the Starter parser. Test predictions come directly from the generated suffix. [Score and checksum records](results/leaderboard.json)

## Interpret the comparisons

The official Starter/64 comparison gives frozen **138/300** and supplied GRPO **144/300**. On the unified First/128 protocol the same weights give **64/300** and **85/300**, in part because many completions lack a valid final line under First. On that unified protocol, the nine-epoch SFT ancestor improves from **125/300** to **214/300** after its first GRPO stage. Invalid outputs drop from 150 to 65, and multiply-then-subtract stays at 21/50. The complete Guard pipeline reaches 298/300 under the unified protocol. The notebook reports both protocols, format failures and the limits of each comparison. [Aggregated records](results/metrics.json)
