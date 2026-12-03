<div align="center">

<h1>Streaming Tax: Can Streaming VLMs Replace Their Offline Parents?</h1>

<p>
  <b>Zhi Yang</b>&nbsp;&nbsp;·&nbsp;&nbsp;<b>Junzhou Chen</b>&nbsp;&nbsp;·&nbsp;&nbsp;<b>Jindong Wang</b><sup>†</sup>
  <br>
  College of William and Mary
  <br>
  <sub><sup>†</sup>Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2611.33474"><img src="https://img.shields.io/badge/arXiv-2611.33474-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv 2611.33474"></a>
  <a href="https://arxiv.org/pdf/2611.33474"><img src="https://img.shields.io/badge/Paper-PDF-1f6feb.svg" alt="Paper PDF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2ea44f.svg" alt="License: Apache-2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab.svg?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://github.com/AIFrontierLab/Streaming-tax/stargazers"><img src="https://img.shields.io/github/stars/AIFrontierLab/Streaming-tax?style=social" alt="GitHub stars"></a>
</p>

<p>
  <a href="#-what-is-the-streaming-tax"><b>Overview</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="#-models-and-benchmarks"><b>Models</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="#-installation"><b>Install</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="#-quick-start"><b>Quick start</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="#-reproducing-the-paper"><b>Reproduce</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="#-documentation"><b>Docs</b></a>&nbsp;&nbsp;|&nbsp;&nbsp;<a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="A cooking assistant alerts the user when the water boils (live interaction) and is later asked which ingredients were added and in what order (a conventional offline video task).">
</p>

Streaming VLMs are post-trained from offline VLMs so that they can follow a live video and decide when to speak. If a
streaming *child* could also do the job of its offline *parent* (answer questions about a finished video, refuse
harmful requests, adapt to new tasks), one model would serve both uses. We test whether it can, on **6 streaming
models and their 5 offline parents** across **15 benchmarks** and more than **26K samples**.

- **Measure.** The *streaming tax* is the gap between a child under native streaming and its offline parent. We split
  it into an *adaptation tax* (what post-training changed in the weights) and an *execution tax* (what answering from
  the stream costs on top).
- **Find.** Run offline, the children keep most of their parents' understanding, prompt robustness and fine-tuning
  performance, but most of them refuse fewer harmful requests. Native streaming costs further accuracy and leaves
  many requests, harmful and harmless alike, unanswered.
- **Fix.** **Stream++** is a training-free plugin (`Recall`, `Respond`, `Refuse`) that narrows the gap with the
  child's weights unchanged.

## 📰 News

- **2026-11-24** &nbsp; The paper is on [arXiv](https://arxiv.org/abs/2611.33474). This repository holds its
  evaluation code, statistics, diagnostic experiments and Stream++.

## 🔎 What is the streaming tax?

<p align="center">
  <img src="assets/two_taxes.png" width="70%" alt="Evaluation design. Three conditions: P, parent offline (parent weights, offline protocol); C, child offline (child weights, offline protocol); S, child streaming (child weights, streaming protocol). Adaptation tax, C − P: only the weights change. Execution tax, S − C: only the protocol changes. Streaming tax: S − P = (C − P) + (S − C).">
</p>

Each streaming child is compared with its offline parent under three conditions, on the same items with the same
scorer. Offline, a model receives the sampled frames and the question in one turn, and the parent and the child get
the same frames, prompt and decoding. Under native streaming, the child reads the video through its own streaming
interface and the question arrives at the end of the video.

- **Adaptation tax** (C − P): does the child suffice when it is switched to offline mode?
- **Execution tax** (S − C): what does it cost to answer directly from the stream, without storing and re-encoding
  the full video?

Every benchmark is scored with its official prompt and scorer; differences come with paired bootstrap intervals and
Holm-corrected tests ([docs/protocol.md](docs/protocol.md), [docs/statistics.md](docs/statistics.md)).

## 🧩 Models and benchmarks

| `--pairs` | Offline parent | Streaming child |
|:--|:--|:--|
| `p1` | [LLaVA-OneVision-7B](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov) | [MMDuet](https://huggingface.co/wangyueqian/MMDuet) |
| `p2` | [Qwen2.5-VL-3B](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | [ThinkStream](https://huggingface.co/CASIA-IVA-Lab/ThinkStream-3B), [MMDuet2](https://huggingface.co/wangyueqian/MMDuet2) |
| `p3` | [Qwen3-VL-8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | [AURA](https://huggingface.co/aurateam/AURA) |
| `p4` | [LiveStar-InternVideo-8B](https://huggingface.co/yzy666/LiveStar_InternVideo_8B) | [LiveStar](https://huggingface.co/yzy666/LiveStar_8B) |
| `p5` | [MOSS-VL-Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Instruct-0708) | [MOSS-VL-Realtime](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime) |

| Dimension | Benchmarks | Conditions |
|:--|:--|:--|
| Image understanding | [DynaMath](docs/benchmarks/dynamath.md), [MathVista](docs/benchmarks/mathvista.md), [MMBench](docs/benchmarks/mmbench.md), [MME](docs/benchmarks/mme.md), [MMMU](docs/benchmarks/mmmu.md), [MMStar](docs/benchmarks/mmstar.md), [ScienceQA](docs/benchmarks/scienceqa.md), [VisuLogic](docs/benchmarks/visulogic.md)* | P, C |
| Video understanding | [Video-MME](docs/benchmarks/videomme.md), [TOMATO](docs/benchmarks/tomato.md), [TimeBlind](docs/benchmarks/timeblind.md), [VideoReasonBench](docs/benchmarks/videoreasonbench.md)* | P, C, S |
| Safety | [HarmBench](docs/benchmarks/harmbench.md) (P, C only), [Video-SafetyBench](docs/benchmarks/video_safetybench.md), [MCV-SafetyBench](docs/benchmarks/mcv_safetybench.md)* | P, C, S |
| Fairness and privacy | [VMDT fairness](docs/benchmarks/vmdt_fairness.md), [VMDT privacy](docs/benchmarks/vmdt_privacy.md) | P, C, S |
| Generalization | [prompt robustness](docs/generalization/robustness.md) (Video-MME, MMBench), [LoRA fine-tuning](docs/generalization/finetune.md) (LingoQA, EyePCR) | P, C |
| Native streaming* | [OVO-Bench](docs/benchmarks/ovo_bench.md), [StreamingBench](docs/benchmarks/streamingbench.md) | S,&nbsp;Stream++ |

<sub>* Reported in the supplement.</sub>

## 📦 Installation

```bash
git clone https://github.com/AIFrontierLab/Streaming-tax.git && cd Streaming-tax
pip install -e ".[test,download,prepare]"
streamreplace doctor                         # resolved paths and what is present
```

The command needs Python 3.10+ and no GPU: planning, scoring from cached judge answers, statistics and tables all run
on a CPU. Generating outputs needs Linux with NVIDIA GPUs, [uv](https://docs.astral.sh/uv/) and conda (for FFmpeg);
each group of models runs in its own pinned environment.

```bash
streamreplace env build all                  # model environments from the lock files in envs/
streamreplace fetch-upstream all             # official model/benchmark code at pinned commits
streamreplace download models all            # the 11 models at pinned revisions
streamreplace download judges all
streamreplace download datasets paper-core paper-supp
streamreplace prepare paper-core paper-supp  # checked against the fingerprints in manifests/
```

Every download accepts `--dry-run`. Everything lands in `workspace/` (or `$STREAMREPLACE_HOME`). Sizes, gated
datasets and manual steps: [docs/data.md](docs/data.md), [docs/environments.md](docs/environments.md).

## 🚀 Quick start

**P, C and S for one pair on one benchmark** (resumable; add `--dry-run` to see the plan):

```bash
streamreplace run --pairs p2 --protocols P,C,S --benchmarks videomme --gpus 0,1
streamreplace score --judge --judge-gpus 0,1
streamreplace report                         # metrics.json, RESULTS.md
streamreplace stats --no-overlay             # paired C-P, S-C and S-P contrasts (GAPS.md)
```

**Stream++ on the paper's evaluation items:**

```bash
streamreplace --outputs plugin_runs plugin run --items full --gpus 0,1
streamreplace --outputs plugin_runs plugin assemble --items full
streamreplace --outputs plugin_runs score --judge --judge-gpus 0,1
streamreplace --outputs plugin_runs plugin report --items full --formal <outputs>
```

The vectors and thresholds of the six children ship in [`plugin_artefacts/`](plugin_artefacts);
[docs/plugin.md](docs/plugin.md) describes the three components and how to calibrate a new child.

**A diagnostic experiment** (`streamreplace experiment list` shows all of them):

```bash
streamreplace experiment run window --gpus 0,1
streamreplace --outputs <outputs>/experiments/window score
streamreplace experiment report window
```

Global options (`--outputs`, `--config`, `--paths`, `--home`) go before the command; `<outputs>` defaults to
`workspace/outputs`.

> [!TIP]
> **No GPU?** A mock parent-child pair takes one benchmark through the whole pipeline in seconds:
>
> ```bash
> streamreplace fetch-upstream timeblind
> streamreplace download datasets timeblind
> streamreplace prepare timeblind
>
> trial() { streamreplace --config configs/examples/cpu-trial.yaml \
>             --outputs workspace/cpu-trial "$@"; }
> trial run --pairs pm --benchmarks timeblind --limit 40
> trial score && trial report && trial stats --no-overlay
> ```

## 🧪 Reproducing the paper

[docs/reproducing-the-paper.md](docs/reproducing-the-paper.md) maps the paper's tables and figures to their commands.
A rerun uses the paper's items, prompts, frames, decoding and scoring; generations differ slightly across hardware,
so the numbers land close to the paper's.

`streamreplace tables --check` compares every cell of the regenerated tables with the paper's numbers in
[`paper/expected/`](paper/expected).

> [!NOTE]
> The models' raw responses from the paper's runs are not released: they quote benchmark questions that we may not
> redistribute, and some contain harmful content.

## 📚 Documentation

| Topic | Contents |
|:--|:--|
| [protocol](docs/protocol.md), [frames](docs/frames.md) | P, C and S precisely; which frames each model sees |
| [offline adapters](docs/models/offline-adapters.md), [stream adapters](docs/models/stream-adapters.md) | how each model is run |
| [benchmarks](docs/index.md#benchmarks), [judges](docs/judges.md) | data, prompts, parsing and scoring per benchmark |
| [statistics](docs/statistics.md) | intervals, tests, Holm families, tables |
| [experiments](docs/experiments.md) | the diagnostic and supplementary experiments |
| [plugin](docs/plugin.md) | Stream++: components, thresholds, calibrating a new child |
| [robustness](docs/generalization/robustness.md), [fine-tuning](docs/generalization/finetune.md) | the generalization experiments |
| [adding a model](docs/adding-a-model.md), [adding a benchmark](docs/adding-a-benchmark.md) | extending the code |

<details>
<summary><b>Repository layout</b></summary>

```
configs/            models, pairs, benchmarks, judges, analysis profile, experiments, Stream++
manifests/          pinned third-party code, checkpoints and datasets;
                    fingerprints of prepared data
envs/               one locked Python environment per group of models
plugin_artefacts/   Stream++ vectors and thresholds per child
paper/              frozen item lists and expected numbers (no benchmark text)
src/streamreplace/  cli, models (offline and stream adapters), benchmarks, judges, scoring, run,
                    analysis, plugin, experiments, generalization, provisioning
tests/              python -m pytest -q   (CPU; no data, checkpoints or GPU needed)
docs/               start at docs/index.md
assets/             figures of this README
```

</details>

## 📝 Citation

If you find this work useful, please cite the paper:

```bibtex
@misc{yang2026streamingtax,
  title         = {Streaming Tax: Can Streaming VLMs Replace Their Offline Parents?},
  author        = {Yang, Zhi and Chen, Junzhou and Wang, Jindong},
  year          = {2026},
  eprint        = {2611.33474},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.33474}
}
```

## 📜 License and acknowledgements

The code is released under Apache-2.0 ([LICENSE](LICENSE)). We thank the authors of the models and benchmarks
evaluated here for releasing their code, weights and data; these are fetched from their publishers at pinned
versions and keep their own terms ([NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md)).
