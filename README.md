# imu-ssl-pretrain

**Self-supervised contrastive pretraining** for wearable IMU windows, followed by **few-shot activity recognition** under three protocols: supervised from scratch, linear probe on a frozen encoder, and fine-tuning the pretrained encoder.

The numbers and figure below come from `imu-ssl-pretrain demo` on a bundled **synthetic-demo** corpus. That corpus is invented for continuous integration and for this README. It is **not** a recording from a real athlete or laboratory study.

<p>
  <img src="figures/fewshot_curves.png" alt="Macro-F1 versus labelled shots for scratch, linear probe, and fine-tune on synthetic-demo IMU windows" width="780">
</p>

## Quick start

Python 3.10 or later. CPU is enough; no dataset download and no API key are required:

```bash
git clone https://github.com/liuzijunnn-ops/imu-ssl-pretrain.git
cd imu-ssl-pretrain
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
imu-ssl-pretrain demo       # also: python -m imu_ssl_pretrain demo
pytest
```

The demo writes `results/fewshot_*.csv`, `results/summary.md`, and `figures/fewshot_curves.png`. GitHub Actions runs `pytest` and a shorter `imu-ssl-pretrain demo` on Python 3.10 and 3.12.

Useful commands:

```bash
imu-ssl-pretrain generate-demo-data --out data/synthetic_demo.npz
imu-ssl-pretrain pretrain --checkpoint results/encoder.pt --epochs 20
imu-ssl-pretrain fewshot --checkpoint results/encoder.pt --shots 1,5,10 --seeds 3
# evaluate is an alias of fewshot
```

## Problem

Wearable activity models are easy to overfit when every new sport, placement, or population needs thousands of labelled windows. Self-supervised pretraining on unlabelled IMU streams is a standard way to buy a representation that transfers to **few labelled shots**. This repository packages a small, CPU-friendly contrastive stack and a subject-independent k-shot evaluation so the transfer claim can be checked end-to-end.

## Methods

### Input

Each example is a window of shape `(T, C)` with `C = 6` (accelerometer XYZ and gyroscope XYZ). The demo uses `T = 64` samples at 50 Hz. Windows are z-scored per window and per channel before training.

### Synthetic-demo corpus

`imu_ssl_pretrain.synthetic` builds six activity classes — `still`, `walk`, `run`, `jump`, `squat`, `wave` — with distinct dominant frequencies, axis emphasis, and amplitude. Subject ids add gain, bias, noise, and mild time stretch. Default size: 8 subjects × 6 classes × 40 windows. The held-out test set is the two highest subject ids (subject-independent). Every released table marks the source as **synthetic-demo**.

### Contrastive pretraining

A compact 1-D CNN encoder (~ tens of thousands of parameters) maps `(B, C, T)` to a 64-D embedding. A two-layer projection head produces 32-D vectors for the loss. Training follows SimCLR-style NT-Xent on two augmented views of each window ([Chen et al., 2020](https://arxiv.org/abs/2002.05709)).

IMU augmentations (composed randomly):

- Gaussian noise
- amplitude scaling
- time crop + resize
- channel dropout
- in-plane axis rotation on the XY accelerometer / gyroscope pairs
- contiguous time masking

### Few-shot protocols

For each labelled budget `k ∈ {1, 5, 10}` and several seeds, the trainer draws `k` windows per class from the train subjects only, then evaluates on all windows from the held-out subjects:

| Protocol | Encoder | Classifier head |
|----------|---------|-----------------|
| `scratch` | randomly initialised, trained | trained |
| `linear_probe` | frozen pretrained | trained |
| `finetune` | pretrained, updated | trained |

Metrics are **accuracy** and **macro-F1**. Curves average over seeds; error bars are the sample standard deviation.

## Demo results

Reproduced by `imu-ssl-pretrain demo` (seed 2026, 20 pretrain epochs, 40 downstream epochs, 3 seeds). Subject-independent macro-F1 on the synthetic-demo corpus:

| k | scratch | linear probe | fine-tune |
|--:|--------:|-------------:|----------:|
| 1 | 0.721 | 0.458 | **0.798** |
| 5 | 0.875 | 0.453 | **0.959** |
| 10 | **0.970** | 0.776 | 0.948 |

Fine-tuning the contrastive encoder leads at 1-shot and 5-shot; with 10 labels per class a from-scratch CNN catches up on this toy corpus. The linear probe is weaker here — the projection-trained embedding still benefits from updating the encoder. These figures illustrate the evaluation protocol on **synthetic-demo** data; they are not a claim about UCI HAR, PAMAP2, or any other public IMU benchmark. Regenerate with the demo command if you change seeds or epoch counts.

## Using your own windows

Save an `.npz` with at least:

- `windows`: float array `(N, T, C)`
- `labels`: int array `(N,)`
- `subject_ids`: int array `(N,)`
- `activity_names`: list/array of class names

Then:

```bash
imu-ssl-pretrain pretrain --data path/to/windows.npz --checkpoint results/encoder.pt
imu-ssl-pretrain fewshot --data path/to/windows.npz --checkpoint results/encoder.pt
```

Public corpora such as [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and [PAMAP2](https://doi.org/10.24432/C5NW2H) can be windowed into the same layout; they are **not** shipped in this repository.

## Project layout

```
src/imu_ssl_pretrain/
  synthetic.py   # deterministic synthetic-demo generator
  augment.py     # IMU contrastive views
  encoder.py     # CNN encoder, projection head, NT-Xent
  pretrain.py    # pretrain loop + checkpoint I/O
  fewshot.py     # k-shot splits and downstream training
  evaluate.py    # grid over k × seed × protocol
  plots.py       # few-shot curves
  cli.py         # imu-ssl-pretrain entry point
```

## Citation

If you use this toolkit, cite the repository (`CITATION.cff`) and the contrastive learning reference:

> Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML*.

## Licence

MIT. See [LICENSE](LICENSE).
