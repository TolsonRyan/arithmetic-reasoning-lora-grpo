# Training and reproduction

Run commands from a separate working copy prepared with the corresponding `tools/materialize.py` mode. Set the Python interpreter path and the pinned offline cache from the README after changing directories. Preserve the original artifacts as comparison evidence. PyTorch, CUDA and hardware can affect exact reproduction. The clean-workspace validation and inference audit exercise the archived checkpoint. These recipes describe historical training for course reproducibility.

## Starter and documented alternative

Use `--mode fallback-train` to create a copy with free output paths. The course baseline uses the original prompt, group size 4 and cap 64. The alternative uses rank 14 SFT on official final answers, followed by standard TRL GRPO with the course reward. Both training stages use seed 42.

```powershell
& $python baseline.py train --data train.csv --output runs/supplied_150_s42 --steps 150 --rank 8 --lr 2e-5 --seed 42
& $python -m experiments.train sft --output runs/sft_3ep_r14_s42 --epochs 3 --lr 1e-4 --rank 14 --seed 42 --save-steps 113
& $python -m experiments.train grpo --output runs/sft3_r14_grpo_150_s42 --steps 150 --rank 14 --seed 42 --init runs/sft_3ep_r14_s42/adapter --reward starter --beta 0.005
& $python baseline.py predict --data validation.csv --output starter-frozen.csv
& $python baseline.py predict --data validation.csv --adapter runs/supplied_150_s42/adapter --output starter-grpo.csv
& $python baseline.py predict --data validation.csv --adapter runs/sft_3ep_r14_s42/adapter --output fallback-sft.csv
& $python baseline.py predict --data validation.csv --adapter runs/sft3_r14_grpo_150_s42/adapter --output fallback-grpo.csv
```

The archived model pair scored 172/300 and 176/300. Their actual histories and weights accompany the controlled-access artifact set. The Starter reward gives 1.0 for a correct final answer, 0.1 for a parseable incorrect one, and 0 otherwise.

## Guard training lineage

Use `--mode guard-train`. This prepares clean output paths and retains the preserved, training-only side artifacts used by the original runs. The round-three curriculum reads the archived round-two training predictions and the prescreened prompt choice. The round-five syntax trainer also reads archived successful training outputs from the round-three retention and round-four fixed-full branches. These side artifacts are input dependencies and are supplied with their original bytes in the overlay.

```powershell
& $python -m experiments.train sft --output runs/r2_mlp4_9ep --epochs 9 --lr 1e-4 --rank 4 --targets q_proj v_proj o_proj down_proj --seed 42 --save-steps 339
& $python -m experiments.round2 train grpo --init runs/r2_mlp4_9ep/adapter --output round2/models/reason_likelihood --mix compound75 --prompt work --steps 80 --rank 4 --targets q_proj v_proj o_proj down_proj --lr 7e-5 --beta 0.005 --reward likelihood --seed 42
& $python -m experiments.round2_working plain
& $python -m experiments.round3_product fixed_early --credit early --seed 47
& $python -m experiments.round4_train fixed_focus --parent fixed --seed 101 --data-seed 109
& $python -m experiments.round5_warm single single --seed 211
& $python -m experiments.round5_warm bank --init round5/models/single/adapter
& $python -m experiments.round5_syntax syntax --seed 233
& $python -m experiments.round5_copy copy --steps 48 --seed 251
& $python -m experiments.round5_cells cells --init round5/models/copy/adapter --steps 36 --seed 281
& $python -m experiments.round5_split split --init round5/models/cells/adapter --steps 36 --seed 311
New-Item -ItemType Directory -Path round5/best | Out-Null
Copy-Item round5/models/split/adapter round5/best/adapter -Recurse
& $python -m experiments.round6_data survey
& $python -m experiments.round6_replay replay --seed 631
& $python -m experiments.round6_forks mine
& $python -m experiments.round6_guard guard --init round6/models/replay/adapter --seed 719
& $python -m experiments.round5_lab rebuilt_guard round6/models/guard/adapter --split validation
```

The first stage trains on official labels. The second and third use group-relative updates with a likelihood-based shaped reward. The fourth concentrates the likelihood signal on early working. The fifth uses outcome-shaped group-relative policy optimization plus extra credit on product tokens. Round five introduces official single-operation answer and format SFT, category-only supervision on intermediate digits, copy and cell GRPO variants, and the Split objective. Split produces fresh groups of complete responses and allocates separate group-relative advantages to the operation and terminal spans. Round six Replay combines offline branch preference, terminal answer cross-entropy, and a frozen reference KL. The Guard stage uses offline ranking and a distribution-preservation KL. Round seven supplied evidence for keeping the archived Guard checkpoint.

## Re-evaluate historical checkpoints

The two submitted competition entries have independent archives. Guard uses `python -m experiments.round7_submit predict`. `no_kl_s733` uses `python -m experiments.submit_no_kl predict` and matches the archived 299/300 raw validation fingerprint before generating 600 test responses. Both entry points invoke the same generation loop with the fixed BF16 First/128 protocol. Use `audit` in place of `predict` for each sealed archive. The finalist manifest records model and validation fingerprints. The no-KL stage uses the preceding Guard adapter, a fixed offline training bank, 48 updates, seed 733 and zero additional KL. [Finalist manifest](configs/finalists.json) · [Reported Kaggle scores and CSV fingerprints](results/leaderboard.json)

Guard was selected for research stability before the Private results. Both submissions were selected and no_kl_s733 earned the higher Private score. [Scores](results/leaderboard.json)

In an audit workspace, `python -m experiments.round7_baselines` audits the stored unified baselines. To regenerate those records, use an independent copy containing the sealed round-seven selection and an unused `round7/baselines` output path. The executed notebook reads aggregate results for both protocols. Exact Guard validation replay can write to any new directory using `experiments.round7_replay --output`.

The five Round 7 offline arms share the same bank, parent, step count, tensor sizes and per-batch slots. An online GRPO arm uses its own sampled token sequences and compute budget. The eight first-wave model digests appear in `round7/selection.json`. After observing the first-wave scores, four missing seed-751 cells were added using the same settings, with a separate seal in `round7/replication/selection.json`. Controlled evaluation used 117 and 88 original training rows with nonoverlapping unordered factor pairs excluded from the seventh-round update pool. Ancestor models may have seen those rows. Validation was used to evaluate and select, with no gradient updates on those rows.

For a single historical offline comparison in an audit workspace, use an unused output name by starting with a clean copy of the audit overlay that omits the desired run folder. Then run the archived arm and seed. Choose another unused evaluation destination when using the validation command.

```powershell
& $python -m experiments.round7_train no_kl 733
& $python -m experiments.round5_lab reconstructed_no_kl round7/models/no_kl_s733/adapter --split validation
```

Round 7 used only the official train split for bank creation and training. Retaining the archived bank allows isolation of the last-stage optimizer and sampling changes. Use the notebook and `tools/check_release.py` for this release's analysis and checks. The preserved historical round-seven review and report entry points were written for the original project root and expect the course's original README, dependency list and historical round notes at their original paths.
