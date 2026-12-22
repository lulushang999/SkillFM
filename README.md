<h1 align="center">SkillFM</h1>

<h3 align="center">Generating Skills for LLM Agents via Latent Flow Matching</h3>

<p align="center"><b>ICLR 2027</b></p>

<p align="center">
  Zuming Zhang<sup>1&#42;</sup> &nbsp;&nbsp; Jie He<sup>2&#42;</sup> &nbsp;&nbsp; Yizhe Zhang<sup>3</sup> &nbsp;&nbsp; Jeff Z. Pan<sup>2†</sup><br>
  <sup>1</sup>Nanyang Technological University &nbsp;&nbsp; <sup>2</sup>University of Edinburgh &nbsp;&nbsp; <sup>3</sup>Meta<br>
  <sub><sup>&#42;</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.39382"><img src="https://img.shields.io/badge/arXiv-2609.39382-B93F32?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://lulushang999.github.io/SkillFM/"><img src="https://img.shields.io/badge/Project-Page-5B43B8?style=flat-square" alt="Project page"></a>
  <a href="https://huggingface.co/lulushang/SkillFM"><img src="https://img.shields.io/badge/Hugging_Face-Weights-D98E04?style=flat-square&logo=huggingface&logoColor=white" alt="Model weights"></a>
  <a href="data/skills"><img src="https://img.shields.io/badge/Training_skills-12%2C276-14786A?style=flat-square" alt="Training skills"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-16203A?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
</p>

<p align="center">
  <a href="#-how-it-works">How it works</a> &nbsp;|&nbsp;
  <a href="#-results">Results</a> &nbsp;|&nbsp;
  <a href="#-quick-start">Quick start</a> &nbsp;|&nbsp;
  <a href="#-evaluation">Evaluation</a> &nbsp;|&nbsp;
  <a href="#-citation">Citation</a>
</p>

---

**SkillFM writes a skill for the task at hand instead of searching a skill bank.** One flow step turns Gaussian noise
into a skill code, and an LLM decoder turns the code into text that any frozen agent can read.

- **One step.** A single flow evaluation and a single greedy decode per task.
- **No skill bank at test time.** The bank trains the generator. Nothing is retrieved during execution.
- **Works across agents.** Skills are plain text, so the same generator helps GPT, Llama, Mistral and Qwen actors without retraining.

## 🔥 News

- **Dec 2026** &nbsp; SkillFM is accepted at **ICLR 2027**. [Model weights](https://huggingface.co/lulushang/SkillFM) and [project page](https://lulushang999.github.io/SkillFM/) added.
- **Sep 2026** &nbsp; [Paper](https://arxiv.org/abs/2609.39382), code and four training skill libraries released.

## 🧭 How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/skill-space-dark.gif">
    <img src="docs/assets/skill-space-light.gif" width="820" alt="Points of Gaussian noise travel in one straight step to the region of the skill sphere that matches each ALFWorld task type: Pick, Pick two, Heat, Clean, Cool and Look.">
  </picture>
  <br>
  <sub>One flow step carries noise to the skills a task needs. Schematic, ALFWorld task types.</sub>
</p>

| Stage | What happens |
|:--|:--|
| **1.&nbsp;Codec** | An encoder and decoder learn to rebuild textual skills from a unit-norm, 2,560-dimensional code through 16 prefix embeddings. The query encoder stays frozen. |
| **2.&nbsp;Flow** | With the codec frozen, a 12-block conditional DiT learns the average velocity between noise and skill codes, using [improved MeanFlow](https://arxiv.org/abs/2512.02012). |
| **3.&nbsp;Generation** | One evaluation with `r=0` and `t=1` gives the code. One greedy decode gives the skill, and a valid skill gets one agent rollout. |

<details>
<summary><b>Full pipeline figure</b></summary>
<br>
<p align="center"><img src="docs/assets/figs/method.png" width="100%" alt="Stage 1 trains the skill codec. Stage 2 freezes it and trains a task-conditioned flow network. Inference takes one flow evaluation and one decode."></p>
</details>

## 📊 Results

Seen and Unseen are ALFWorld success rates (%), Steps are ALFWorld steps per episode, and Search-QA is exact match (%).
SkillFM uses a frozen Qwen3-8B actor and one rollout per task. Baseline scores are published results, as cited in the paper.

<div align="center">

| Method | Seen ↑ | Unseen ↑ | Steps, seen ↓ | Steps, unseen ↓ | Search-QA ↑ |
|:--|:-:|:-:|:-:|:-:|:-:|
| Vanilla | 43.6 | 47.0 | 35.0 | 34.9 | 28.06 |
| In-context skill | 52.9 | 56.0 | 30.8 | 29.7 | 32.61 |
| Full SFT | 53.6 | 51.5 | 36.0 | 37.2 | 34.21 |
| SHINE | 59.3 | 61.2 | 29.8 | 32.1 | 34.11 |
| LatentSkill | 74.3 | 69.4 | 28.4 | 31.4 | 35.62 |
| **SkillFM** | **82.1** | **84.3** | **16.6** | **15.8** | **39.36** |

</div>

On WebShop, SkillFM reaches 20.00% success with a score of 55.35, behind Reflexion (28.80%, 58.10) and ahead of the
other seven baselines in the paper.

<details>
<summary><b>Transfer to other agents</b> &nbsp; +21.53 to +43.43 points on ALFWorld</summary>
<br>

| Actor | Without skill | With SkillFM | Difference |
|:--|:-:|:-:|:-:|
| Mistral Small 4 | 42.70 | **86.13** | +43.43 |
| GPT-4o | 43.43 | **83.21** | +39.78 |
| Llama-3.3-70B | 22.26 | **56.93** | +34.67 |
| GPT-5.6-luna | 68.61 | **90.15** | +21.53 |

</details>

<details>
<summary><b>Noisy skill bank</b> &nbsp; 25% irrelevant skills injected</summary>
<br>

SkillFM trains on the contaminated bank. The baseline retrieves from the same bank by embedding similarity.

| Skill source | ALFWorld seen | ALFWorld unseen | Single-hop QA | Multi-hop QA | WebShop |
|:--|:-:|:-:|:-:|:-:|:-:|
| Embedding retrieval | 38.57 | 30.60 | 42.20 | 27.45 | 15.20 |
| **SkillFM** | **74.29** | **77.61** | **45.73** | **31.82** | **18.40** |

</details>

<details>
<summary><b>Ablations</b> &nbsp; both the codec and the flow matter</summary>
<br>

| Variant | ALFWorld seen | ALFWorld unseen | WebShop | Search-QA |
|:--|:-:|:-:|:-:|:-:|
| Without codec training | 10.00 | 16.42 | 12.40 | 31.46 |
| Without flow | 25.00 | 23.13 | 16.40 | 36.93 |
| **SkillFM** | **82.14** | **84.33** | **20.00** | **39.36** |

</details>

## 🚀 Quick start

### 1. Install

Use Python 3.10+ with a CUDA-compatible PyTorch installation.

```bash
git clone https://github.com/lulushang999/SkillFM.git
cd SkillFM
pip install -e .
pip install -e '.[inference]'
```

### 2. Get the models

Download these base models and set their paths in `configs/<domain>.yaml`, `configs/actors/<domain>.yaml` and
`configs/summarizer.yaml`.

| Role | Model |
|:--|:--|
| Skill encoder and query encoder | Qwen3-Embedding-4B |
| Skill decoder | Qwen3-4B-Instruct-2507 |
| Actor | Qwen3-8B |
| Summarizer | Qwen3.6-27B |

Our trained weights are at [lulushang/SkillFM](https://huggingface.co/lulushang/SkillFM).

```bash
pip install -U huggingface_hub
hf download lulushang/SkillFM --local-dir checkpoints/SkillFM
```

> [!TIP]
> To skip training, go straight to **Generate** below. Set `--codec` to the codec directory (the one that holds
> `vector_to_prefix.pt`) and `--checkpoint` to the flow checkpoint from the same training run.

### 3. Train

Run commands from the repository root and use a new output directory for each run. This is the NQ recipe. For another
domain, swap in its config.

```bash
# Check the data and config
python -m skillflow.train_codec --config configs/nq.yaml --validate-only --world-size 4

# Train the codec
torchrun --nproc_per_node=4 -m skillflow.train_codec \
  --config configs/nq.yaml \
  --output runs/nq/codec

# Encode the skills
python -m skillflow.prepare_latents \
  --config configs/nq.yaml \
  --codec runs/nq/codec \
  --output runs/nq/pairs

# Train the flow
torchrun --nproc_per_node=4 -m skillflow.train_flow \
  --config configs/nq.yaml \
  --codec runs/nq/codec \
  --pairs runs/nq/pairs \
  --output runs/nq/flow
```

### 4. Generate

```bash
python -m skillflow.generate \
  --config configs/nq.yaml \
  --codec runs/nq/codec \
  --checkpoint runs/nq/flow/flow_best.pt \
  --tasks tasks.jsonl \
  --output runs/nq/assignments.jsonl
```

## 🧪 Evaluation

```bash
python -m skillflow.evaluation \
  --domain nq \
  --config configs/actors/nq.yaml \
  --tasks tasks.jsonl \
  --assignments runs/nq/assignments.jsonl \
  --output runs/nq/evaluation.jsonl
```

## 📦 Training skills

| File | Skills | Evaluation domains |
|:--|--:|:--|
| [`data/skills/alfworld/`](data/skills/alfworld) | 3,553 | ALFWorld seen and unseen |
| [`data/skills/nq.jsonl`](data/skills/nq.jsonl) | 4,000 | NQ, TriviaQA, PopQA |
| [`data/skills/multihop.jsonl`](data/skills/multihop.jsonl) | 2,723 | HotpotQA, 2WikiMultiHopQA, MuSiQue, Bamboogle |
| [`data/skills/webshop.jsonl`](data/skills/webshop.jsonl) | 2,000 | WebShop |

Each row has a public `task_type` and `canonical_goal`, training identifiers, and an `executable_skill` object with three
fields: `when_to_use`, `high_level_guidance` and `low_level_guidance`. ALFWorld comes as two JSONL shards that the loaders
read in filename order.

**Make your own.** The ALFWorld, QA and WebShop summarizers turn training trajectories into new skills.

```bash
python -m skillflow.summarization \
  --dataset nq \
  --input training-rollouts.jsonl \
  --output new-training-skills.jsonl
```

<details>
<summary><b>Input format</b></summary>
<br>

Input rows need `task_id`, the public task fields, `success`, and `steps` with `observation` and `action`. WebShop also
needs `done`, `score` in [0,1] and `session`. Set the model checkpoint in `configs/summarizer.yaml`. Add `--validate-only`
to check inputs without loading a model. The four bundled libraries are ready to load as they are.

</details>

## 🧩 Repository layout

```
SkillFM/
├── configs/              training recipes per domain, actor and summarizer settings
├── data/skills/          12,276 training skills
├── docs/                 project page
├── skillflow/
│   ├── codec/            skill encoder, projector and decoder
│   ├── flow/             conditional DiT and improved MeanFlow
│   ├── evaluation/       ALFWorld, Search-QA and WebShop rollouts
│   └── summarization/    distills successful trajectories into new skills
└── tests/                CPU checks
```

The code covers the main method, its configuration, and one training skill version per domain. Test data, trajectories,
results and experiment logs are not included. Benchmark assets and their upstream licenses are separate from this release.

Run the CPU checks with `python -m unittest discover -s tests`. They cover the single flow evaluation, iMF gradients, the
training data and the isolation of public task conditions. Full training and evaluation need GPUs, external models and
benchmark assets.

## 📝 Citation

If SkillFM is useful in your work, please cite:

```bibtex
@misc{zhang2026skillfm,
  title         = {SkillFM: Generating Skills for LLM Agents via Latent Flow Matching},
  author        = {Zhang, Zuming and He, Jie and Zhang, Yizhe and Pan, Jeff Z.},
  year          = {2026},
  eprint        = {2609.39382},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2609.39382}
}
```

## 🙏 Acknowledgements

SkillFM builds on [improved MeanFlow](https://github.com/Lyy-iiis/imeanflow) and the Qwen3 models. We evaluate on ALFWorld,
WebShop and the Search-QA test subsets from [LatentSkill](https://arxiv.org/abs/2606.06087).
