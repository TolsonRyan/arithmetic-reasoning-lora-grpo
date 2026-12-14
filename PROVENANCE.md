# Provenance, distribution and AI assistance

## Release decisions

Competition §11 requests public GitHub delivery of the checkpoint, final CSV and inference code. This post-competition release includes both selected entries. [Rules review](RULES_REVIEW.md)

| Material | Location at handoff | Release treatment |
|---|---|---|
| Project-authored code, aggregate results, documentation and curves | Public repository | Original code is offered under the [MIT License](LICENSE). Third-party terms apply separately. Foundational §6(b) also specifies the Kaggle forum or notebook channel for public code sharing |
| Four official CSVs, handout, local rules snapshot and Starter package including the parser | Local overlay and course archive | Obtain official copies through approved access. Data is subject to competition rules, and supplied prototype or executable code falls within Foundational §18(a)'s definition. Seek permission before redistributing these materials |
| Guard and no_kl_s733 adapters and submission CSVs | Public finalists directory | Course deliverables under §11. Each adapter modifies the behavior of the pinned Qwen model via LoRA. See the included upstream Apache license. Competition rules apply to submission files |
| Historical adapters and submissions, full predictions, trajectory banks, logs with per-example data and the exact-case notebook | Local overlay | Retain as evidence for authorized course verification. Public notebook examples use redacted descriptions |
| Qwen model and tokenizer | Download by pinned revision | Upstream release is Apache 2.0. Its license is included. Project competition assets have separate provenance |

The source tree deliberately retains the original exact inference entry and the generator it imports. The stock parser is an authenticated input and its SHA-256 is recorded. Committing the entire assembled workspace would also include copies of datasets and outputs. The public repository excludes the assembled workspace. Git attributes preserve file bytes for source checks on Windows and Unix. [Pinned Qwen license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE)

## Method eligibility

Both retained candidates have GRPO in their ancestry. The official-data SFT warm start and the listed GRPO experiments are addressed explicitly in §§4–5. The later format and digit-class supervision, training-time operation layouts, particular within-completion credit assignment, offline preference on same-question model branches, terminal answer cross-entropy and frozen-reference distribution retention are described in the archived lineage. The rule text leaves these specific variants and auxiliary updates unresolved. Guard includes the Round 6 offline updates. `no_kl_s733` inherits Guard and adds 48 offline preference steps with zero additional retention KL. The archived rank-14 SFT followed by original-reward TRL GRPO documents the expressly described method categories. [Method classification](RULES_REVIEW.md)

## Development disclosure

OpenAI Codex and ChatGPT supported literature review, experiment planning, implementation and debugging of training and evaluation, reproducibility scripts, analysis of model logs and errors, visualizations, and documentation including this repository and notebook. Course materials and the supplied Starter code informed the design. Local metrics come from archived runs and verification. Kaggle scores were confirmed by the participant. The base model for all experiments is the specified Qwen checkpoint. Training labels originate from the official training files, with model-generated branches scored against the official final answers when applicable. Codex and ChatGPT did not act as teacher models, derive test answers, label competitive data or generate the submission predictions.

## Sources

- NYU Tandon Deep Learning, Fall 2026 Project 2 handout and the competition Starter Package, distributed through the course. [Competition overview](https://www.kaggle.com/competitions/nyu-dl-f26-project-2/overview)
- Authenticated December 8, 2026 Kaggle transcription supplied by the team. The review records the source fingerprint. [Competition Data](https://www.kaggle.com/competitions/nyu-dl-f26-project-2/data) · [Competition Rules](https://www.kaggle.com/competitions/nyu-dl-f26-project-2/rules)
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*. [Paper](https://arxiv.org/abs/2106.09685)
- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [Paper](https://arxiv.org/abs/2402.03300)
- Qwen team, *Qwen2.5 Technical Report*. [Paper](https://arxiv.org/abs/2412.15115)
- Hugging Face Transformers, PEFT and TRL. The project records exact versions in its environment manifest. [Transformers](https://github.com/huggingface/transformers) · [PEFT](https://github.com/huggingface/peft) · [TRL](https://github.com/huggingface/trl)
- OpenAI Codex and ChatGPT, development assistance during the project. [OpenAI Codex](https://openai.com/codex/) · [ChatGPT](https://chatgpt.com/)
