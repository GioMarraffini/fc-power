# Flattening the Connectome Spectrum

Code, encoders and results of the paper **Flattening the Connectome Spectrum: A Spectral
Filter for FC Induces a Pretraining Target for fMRI Encoders** (ICLR 2027).

Giovanni Marraffini, Victoria Shevchenko, Carlo Alberto Barbano, Demian Wassermann

[Paper (arXiv:2609.37642)](https://arxiv.org/abs/2609.37642) ·
[OpenReview](https://openreview.net/forum?id=AzKzbKycKI) ·
[F-BERT-1M](https://huggingface.co/Marraffini-Giovanni/fbert-1m) ·
[F-BERT-8M](https://huggingface.co/Marraffini-Giovanni/fbert-8m) ·
[Pretraining corpus](https://huggingface.co/datasets/Marraffini-Giovanni/fbert-corpus)

![Eigenvalue spectrum of functional connectivity before and after the transform](docs/fig1_power_map.png)

*The eigenvalues of each subject's functional connectivity (FC) matrix are raised to an
exponent alpha = 0.35. (a) Mean spectrum of 955 HCP-YA subjects before (red) and after
(blue). (b) Distribution of the eigenvalues at each exponent.*

A few eigenvectors of a subject's FC matrix carry almost all the weight that kernel ridge
regression uses. Raising the eigenvalues to the power 0.35 rebalances them, with one
eigendecomposition per subject and no fitted parameter. On the HCP-YA cognitive composite
at Schaefer-400 the prediction goes from r = 0.543 ± 0.083 with raw FC to 0.627 ± 0.080
(`python scripts/table1.py --render`). The same matrix is the pretraining target of
F-BERT, a small encoder of fMRI timeseries released at 1M and 8M parameters.

## Use the transform

```python
import numpy as np
from fcpower.spectrum import connectome

ts = np.load("subject_timeseries.npy")       # (regions, volumes)
lam, V = connectome(ts)                      # eigenvalues and eigenvectors of the shrunk FC matrix
fc_alpha = (V * lam.pow(0.35)) @ V.T         # the recalibrated connectome
```

## Use the encoders

```python
import torch
from huggingface_hub import hf_hub_download
from fcpower.encoder import load_checkpoint

model = load_checkpoint(hf_hub_download("Marraffini-Giovanni/fbert-1m", "fbert_1m.pth"))
x = torch.randn(2, 450, 80)                  # (batch, regions, timepoints), z-scored per region
with torch.no_grad():
    embeddings = model(x)                    # (2, 128)
```

Both checkpoints are also committed in `release/checkpoints/`; `release/README.md`
describes them and the corpus. The encoders were pretrained on a preliminary subset of
[Open-fMIND](https://huggingface.co/datasets/cbarbano/open-fmind) (Barbano, Marraffini and
Wassermann, 2026, [arXiv:2611.21215](https://arxiv.org/abs/2611.21215)), which is now public.

## Citation

```bibtex
@inproceedings{marraffini2027flattening,
  title     = {Flattening the Connectome Spectrum: A Spectral Filter for {FC} Induces a Pretraining Target for {fMRI} Encoders},
  author    = {Marraffini, Giovanni and Shevchenko, Victoria and Barbano, Carlo Alberto and Wassermann, Demian},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=AzKzbKycKI},
  eprint    = {2609.37642},
  archivePrefix = {arXiv}
}
```

## Licences

The code is under the MIT licence (`LICENSE`). The encoder weights are released for
non-commercial use (CC BY-NC 4.0). Each dataset of the pretraining corpus keeps its own
OpenNeuro licence (`release/LICENSES.md`).

## Reproducing the tables

Reference implementation and reproduction scripts for the two contributions of
the paper: the power-filtered connectome `FC^alpha = V diag(lambda^alpha) V^T`
(`fcpower/spectrum.py`), and the window encoder F-BERT pretrained by aligning
its kernel to the FC^alpha kernel of whole recordings (`fcpower/encoder.py`,
`fcpower/objective.py`).

One script per table or figure. Each re-renders its table from committed
result files, so every number in the paper can be checked without the imaging
data, and each points at the script that computed those files from the
parcellated timeseries or the encoder features. The pretraining loop, the run
configs and the released checkpoints are included ("Pretraining").

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

Installs numpy, pandas, scikit-learn, scipy, torch, matplotlib, nibabel and zarr
(`pyproject.toml`); the download examples also need `huggingface_hub`. No GPU: every
table in this repo is CPU-only.

```bash
make check              # load the two released encoders (committed in release/checkpoints/)
CORPUS=1 make fetch     # the 26 GB pretraining corpus into release/corpus/ (see .env.example)
```

## The readout

One readout is used everywhere, following Ooi et al. (2022):

  * a Pearson correlation kernel over the vectorised upper triangle;
  * 10 outer folds replicated 20 times, family-aware where families exist, so
    that no family is ever split across a fold boundary;
  * the ridge penalty chosen by an inner 5-fold cross-validation on the
    training fold, scored on the pooled inner predictions, over
    {1e-3, ..., 1e3};
  * an intercept, fitted as the training-fold mean.

Fold assignment for repetition r is seeded with r, so every representation is
scored on identical folds and the paired tests are genuinely paired.

The family-aware claim is checked, not assumed: before scoring anything, the
compute path verifies that no family is split across a fold boundary, for every
repetition, and raises if one is. Cohorts without family structure take the
ordinary k-fold branch.

`scripts/replication_check.py` measures what each of these choices is worth,
including the intercept, which is the one place this differs from the original
solve of that protocol.

## Reproduce a table

```bash
# render Table 1 from the committed per-fold results (no imaging data needed)
python scripts/table1.py --render

# recompute Table 1 from the timeseries, then render it
export FCPOWER_DATA=/path/to/data          # see "Data layout"
python scripts/table1.py --compute --all
```

`make table1` runs the render path; `make table1-compute` runs the full one.

Every other table and figure has its own script and its own committed
results; see "Every table and figure" below.

A single cell can be recomputed on its own:

```bash
python scripts/table1.py --compute --cell hcp:400
```

A parcellation outside the Schaefer grid gets its own row through
`table1_extra.py`, which uses the same readout and keeps per-fold values so the
paired test matches the rest of the table:

```bash
python scripts/table1_extra.py --cohort hcp --name NextBrain-528 \
    --glob '<dir>/{split}/*_nextbrain.npy' --strip _nextbrain.npy \
    --out results/t1_hcp_nextbrain528.json
```

## Data layout

`FCPOWER_DATA` (or `--data`) points at a directory holding one subdirectory per
cohort. Each cohort has a `cognition_scores.csv` per split with columns
`participant_id` and the target, an optional `family_ids.csv` for family-aware
splitting, and parcellated timeseries as `.npy` of shape `(n_parcels, n_volumes)`:

```
$FCPOWER_DATA/
  hcp_cognition/
    family_ids.csv
    train/cognition_scores.csv
    test/cognition_scores.csv
    parcellated/schaefer{100,200,300,400}/{train,test}/<subject>_schaefer<N>.npy
  aomic_cognition/
    train/cognition_scores.csv
    test/cognition_scores.csv
    parcellated/schaefer{100,200,300,400}/{train,test}/<subject>_schaefer<N>.npy
```

### Encoder features (Table 3 family)

The Table 3 pipeline scores representations that other models produced, so it
reads one file per encoder and dataset rather than recomputing them.
`scripts/benchmark/paths.py` lists the layout:

```
$FCPOWER_DATA/
  hcp_cognition/       family_ids.csv, {train,test}/cognition_scores.csv,
                       all_subjects_raw.csv, demographics.csv,
                       temporal_segments/schaefer400/, <encoder>_features.npz
  aomic_cognition/     participants.tsv, {train,test}/cognition_scores.csv,
                       parcellated/schaefer400/, <encoder>_features.npz
  hcp_windows/         hcp_ya_cognition_450.zarr, meta_{train,test}.csv
  bench/               feats_hcp_cog_sch400.npz, feats_abide_sch400.npz, feats_adhd.npz
  bench/fm_features/   one npz per encoder and dataset (train_/test_ arrays)
  bench/abide/         labels_chunk*.csv
  bench/adhd/          labels.csv
  bench/corr/          *_timeseries.pt
```

An encoder emitting one row per window must be pooled to one row per subject
first; pool by subject and never by the fold-grouping column, since grouping by
family averages siblings together and inflates every score.

### Published encoders: inputs and weights

BrainLM, Brain-JEPA and BrainHarmonix were pretrained on region series that keep
each region's mean BOLD level and are rescaled across subjects, not z-scored per
recording. Their rows are therefore computed from inputs prepared as their released
code prepares them, by `scripts/benchmark/native/` (paths in
`scripts/benchmark/native/paths.py`):

* `native_parcellate.py` (HCP-YA) and `native_cohort_parcellate.py` (AOMIC, ABIDE-I,
  ADHD-200, CoRR) extract region means with no detrending, filtering or
  standardisation, on the four atlases the models need.
* `native_encode.py` (BrainLM, Brain-JEPA) and `native_harmonix.py` (BrainHarmonix)
  embed HCP-YA; `native_cohort_encode.py` the other cohorts. Brain-JEPA: Tian-S3
  regions first, then Schaefer-400 in 17-network order, robust scaling by the
  across-subject median and IQR of each region's temporal mean, 160 frames at stride
  3. BrainLM: A424 regions sorted by y coordinate, robust scaling, division by
  5.6430855, CLS token. BrainHarmonix: Schaefer-400 in 17-network order, the same
  robust scaling, patch length round(48 * 0.735 / TR).
* BrainLM's checkpoint tensors are written into the model and compared one by one
  with `pytorch_model.bin`: under recent `transformers`, `from_pretrained` on its
  custom class returns a re-initialised network without a warning. Brain-JEPA's
  encoder is checked against the released `vision_transformer.py` on the same input.
* `native_labelfree_std.py` checks the convention without labels (BrainLM's masked
  reconstruction, Brain-JEPA's own pretraining loss); `native_probe_paired.py` scores
  every variant on the folds of `score_hcp.py` with paired tests.

BrainMass (a correlation matrix), Brain-Semantoks (pretrained on per-region z-scored
series) and F-BERT (pretrained and evaluated on per-recording z-scored series) are
fed the convention they were trained on, and every checkpoint tensor loads.

### Choosing the exponent without cross-validation

`scripts/alpha_criteria.py` scores the exponent grid by two criteria that never
fit a ridge, so the choice of `alpha` can be checked independently of the
cross-validated score it is usually selected by:

```bash
python scripts/alpha_criteria.py       # writes results/alpha_criteria.json
```

* **Centred kernel-target alignment** between the subject-by-subject
  correlation kernel and the target, computed inside training folds only. Peaks
  at `alpha = 0.40`; `0.35` reaches 99.5% of that peak, inside a flat 0.30-0.40
  plateau.
* **Split-half kernel reliability**, entirely label-free: build the kernel from
  each half of the recording and correlate the off-diagonal entries. Peaks at
  `alpha = 0.20`.

The two peaks do not coincide, and that is the informative part: the exponent
that makes the kernel most reproducible sits below the one that makes it most
predictive. Both agree that the untransformed connectome is far from optimal
(alignment 0.035 against 0.069, reliability 0.434 against 0.739).

`scripts/alpha_optimum.py` sharpens both. The alignment has no closed-form
optimum, since `lambda -> lambda^alpha` is exponential in `alpha` and the kernel
normalises each subject on top of that, but it is smooth in one variable with an
analytic derivative, so a scalar optimiser beats a grid at lower cost:

    alpha* = 0.3870        Brent, 8 evaluations, xatol 1e-4
    alpha = 0.35           99.55% of the optimum
    gradient check         analytic vs finite difference, rel. err 1.2e-07

and a subject bootstrap gives the reliability the error bar the grid could not:
`0.7388 +- 0.0067` at `alpha = 0.20` against `0.7172 +- 0.0067` at `0.35`, a gap
of about three standard deviations. So the disagreement between the two criteria
is real and not sampling noise.

### Pretraining

The two released encoders are committed in `release/checkpoints/`. The pretraining
corpus (26 GB, 162 OpenNeuro datasets, parcellated) is published on Hugging Face as
[Marraffini-Giovanni/fbert-corpus](https://huggingface.co/datasets/Marraffini-Giovanni/fbert-corpus);
after copying `.env.example` to `.env`, `CORPUS=1 make fetch` downloads it into
`release/corpus/`, which the pretraining commands below read. Every table, figure and
probe runs without it.

`scripts/pretrain.py` is the training loop behind the released encoders. It
reads the corpus in `release/corpus/` through `fcpower/corpus.py`
(`windows.npy`, 80-volume windows at 450 regions; `teachers.npy`, the
vectorised FC^0.35 of each complete recording; `window_to_recording.npy`, which
recording each window belongs to), draws batches with at most one window per
recording, and matches the student's Gram matrix to the teacher's:

```bash
python scripts/pretrain.py --config configs/pretrain_1M.json   # F-BERT-1M
python scripts/pretrain.py --config configs/pretrain_8M.json   # F-BERT-8M
```

`configs/pretrain_1M.json` and `configs/pretrain_8M.json` are the run configs
of the released checkpoints (CKA objective, batch 1024, learning rate 8.5e-4,
cosine decay over 300 000 steps). The loop needs a CUDA device. Every
`ckpt_every` steps it writes a checkpoint; training checkpoints also carry the
optimiser, scheduler and scaler state so `--resume` continues a run exactly.
The released files hold only `state_dict`, `config`, `step` and `loss`.

The objectives live in `fcpower/objective.py`: `kernel_alignment_loss` (1
minus the centred kernel alignment of the two Gram matrices, no temperature) is
the one used for the released encoders; `relational_kl_loss` is the KL
objective of the ablation, which softmaxes each row of the student and teacher
similarities at temperatures 0.07 and 0.2. `teacher_vector` builds the teacher
and `phase_surrogate` is the FC-preserving augmentation, tested but not used
for the released runs. The teacher is the complete recording's vectorised upper
triangle; the student only ever sees a short window of the same recording.

`fcpower/encoder.py` holds the student, `WindowEncoder`: one token per volume,
a summary token read out after the last block, sinusoidal positions, so a
checkpoint reads a 200-volume window or a whole 4800-volume recording.
`load_checkpoint` restores a released file:

```bash
python scripts/check_checkpoints.py      # loads release/checkpoints/*.pth
```

prints 0.851M parameters for `fbert_1m.pth` (F-BERT-1M) and
8.070M for `fbert_8m.pth` (F-BERT-8M). `release/README.md`
lists the checkpoints, the corpus files and their shapes.

The corpus is built by `scripts/build_corpus.py` (one shard per task, from a
directory of parcellated recordings) and `scripts/merge_corpus.py`.

**Checkpoint selection.** Each run was probed every few thousand steps with
`scripts/probe_checkpoint.py` (144 s windows averaged per subject, linear-kernel
ridge, 20x10 family-aware CV on HCP-YA cognition; one JSON per checkpoint in
`results/pretrain_probes/`). The released step is the one with the highest
probe score, chosen on the same cross-validation that reports the score.
`scripts/select_step.py` measures the optimism of that choice by picking the
step on one half of the families and scoring it on the other; over the runs in
`results/pretrain_probes/select_step*.json` it is about 0.03 (0.02 to 0.05).

### Parcel ordering

Features here are Schaefer-400 in **7-network** order. A model whose position
embeddings are indexed in **17-network** order needs the same timeseries with
its rows permuted:

```bash
python scripts/reorder_atlas.py --in DIR --out DIR \
    --atlas-7n  Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz \
    --atlas-17n Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz
```

At 400 parcels the two releases cover identical voxels and differ only in
numbering, so this is a permutation rather than a re-parcellation;
`fcpower.parcels.permutation` derives it from the atlas images and raises unless
it is an exact bijection. Passing the wrong order does not fail, it scrambles
every region, which is why the step is explicit.

## Cohort definition

HCP-YA is restricted to the subjects whose four resting-state runs are all
present, at every parcellation, so the resolutions cannot disagree on which
subjects they used. The list is `configs/hcp_subjects.sha256`: a checksum only,
since we do not redistribute subject identifiers. `--compute` recomputes the
list from the data and refuses to run if it does not match the checksum.

## Tests

```bash
python -m pytest tests -q
```

`tests/test_smoke.py` checks invariants that need no imaging data: that
`alpha = 1` returns the connectome unchanged, that the power map never reorders
eigenvalues, that it flattens the spectrum, that shrinkage keeps the matrix
positive definite when volumes are scarce, that no group ever spans a fold,
that fold assignment is deterministic, that the corrected t-test is more
conservative than the naive one, and that the losses match their definitions.
`tests/test_golden.py` pins every rendered table and every library number to
`tests/golden/`, and the embeddings of both released checkpoints when they are
present.

## Is a reported number reproducible?

```bash
python scripts/replication_check.py --cell hcp:400
```

Re-scores one cell under deliberate protocol variations, holding the data
fixed: fewer repetitions, a narrower ridge grid, and different fold and
inner-split seeds. This is what separates a real effect from a lucky draw, and
it is how we account for small differences against previously reported values
on the same cohort.

## Every table and figure

Each script re-renders its table from committed result files; the `--compute`
paths and the `scripts/benchmark/` scripts need the data described above.

| paper | render | results |
|---|---|---|
| tab:main, tab:mainfull | `python scripts/table1.py --render` | `results/table1_*.json`; the Sch-450, NextBrain-528 and AOMIC-sweep rows are `results/t1_*.json` (mean, std, delta, p per cell, written by `scripts/table1_extra.py`) |
| complete-scan subset | `python scripts/table1.py --render --results results939` | `results939/` |
| tab:matched | `python scripts/table_matched.py --render` | `results/matched_topk.json`, (mean, std) per cell (`--compute` recomputes it) |
| tab:grid, tab:gridfull, tab:grid8m, tab:gridfp, fig:grid3d | `python scripts/table_grid.py` | `results/grid_full/*.json`, `results/grid_fp/*.json` (per-fold and per-subset values), from `scripts/benchmark/grid_composite.py` and `scripts/benchmark/grid_fingerprint.py` |
| tab:screen, tab:screen-short | `python scripts/table_screen.py --render` | `results/fc_transforms.json`, `results/screen_nb_folds.json`, from `scripts/screen_transforms.py` and `scripts/screen_nb_folds.py` |
| tab:bench, tab:cohorts, tab:adhd, tab:paired, tab:paired-aomic | `python scripts/table_bench.py --render [--table bench\|cohorts\|adhd\|paired\|paired-aomic]` | `results/benchmark/*.json` from `scripts/benchmark/score_{hcp,aomic,abide,adhd,corr}.py`; `results/benchmark/verify/paired_*.json` from `scripts/benchmark/paired_*.py` |
| tab:objbatch, tab:scale | `python scripts/table_pretrain.py --render` | `results/pretrain_probes/` (windowed cells) and `results/benchmark/` (one-sequence cells) |
| fig:alpha | `python figures/make_fig_alpha.py` | `results/table1_hcp_schaefer400.json`, `results/alpha_criteria.json`, `results/alpha_optimum.json` |
| fig:curves | `python figures/make_fig_curves.py` | `figures/heatmap_fine.json`, from `figures/heatmap_cell2.py` (one cell per task) and `figures/aggregate_heatmap.py` |
| fig:bench | `python figures/make_fig_bench.py` | `results/benchmark/` |
| fig:duration | `python figures/make_fig_curves_fm.py` | `figures/data_duration/curves/*.json`, from `scripts/benchmark/curves.py` (FC rows and the subject axis) and `scripts/benchmark/curves_encoders.py` (encoder rows) |
| fig:powermap, fig:heat, fig:geo, fig:distill, fig:distill-kl | `python figures/make_fig1.py`, `make_fig1_3d.py`, `make_fig_heat.py`, `make_fig_geo.py`, `make_fig_distill.py`, `make_fig_distill_kl.py` | `figures/spectra_dump.npz` (from `figures/dump_spectra.py`), `figures/lam_hcp*.npy`, `figures/spectral_fine.json` (from `figures/spectral_fine.py`) |

fig:heat and fig:geo read `figures/spectra_dump.npz`, the per-subject eigenvalues and one
subject's FC matrix of HCP-YA; it is built by `figures/dump_spectra.py` from the
HCP timeseries and is not distributed. `make_fig1.py` falls back to the cohort-mean
spectrum `figures/lam_hcp_955.npy` when it is absent.

Figures are written to `figures/out/`. The Table 3 scripts run one encoder or
one cohort per process:

```bash
export FCPOWER_DATA=/path/to/data
BENCH_SCH400=1 python scripts/benchmark/score_hcp.py --idx 0     # one encoder of ENCODERS
python scripts/benchmark/score_aomic.py
python scripts/benchmark/score_abide.py
python scripts/benchmark/score_adhd.py
BENCH_SCH400=1 python scripts/benchmark/score_corr.py
python scripts/benchmark/paired_scorer.py      # and paired_hcp_clf, paired_corr,
                                               # paired_aomic, paired_aomic_clf,
                                               # paired_abide, paired_adhd
```

The HCP result files are keyed by their `encoder` field; the index in the file
name is the position in `ENCODERS` at the time of the run.

## Layout

```
fcpower/spectrum.py     the transform: connectome eigendecomposition, lambda -> lambda^alpha, vectorisation
fcpower/readout.py      correlation kernel, family-aware replicated nested CV, penalty selection, Nadeau-Bengio test
fcpower/cohorts.py      HCP-YA and AOMIC loading, the subject-set guard
fcpower/parcels.py      Schaefer 7-network / 17-network parcel ordering
fcpower/encoder.py      F-BERT, the window encoder, and checkpoint loading
fcpower/objective.py    kernel alignment, relational KL, the teacher vector, the phase surrogate
fcpower/corpus.py       the pretraining corpus and its one-window-per-recording sampler
scripts/table1.py               Table 1 end to end; table1_extra.py adds a row for any parcellation
scripts/table_matched.py        matched-eigenvector table
scripts/table_screen.py         transform screen tables (screen_transforms.py, screen_nb_folds.py compute them)
scripts/table_bench.py          Table 3 family, rendered from results/benchmark
scripts/benchmark/              the Table 3 pipeline: score_*.py, paired_*.py, curves*.py, grid_*.py, paths.py
scripts/benchmark/native/       inputs and embeddings of BrainLM, Brain-JEPA, BrainHarmonix as their released code prepares them; the mean-level control
scripts/table_grid.py           duration x subjects grids
scripts/table_pretrain.py       pretraining ablation tables
scripts/alpha_criteria.py, alpha_optimum.py   the exponent without cross-validation
scripts/replication_check.py    protocol sensitivity of a single cell
scripts/pretrain.py             the pretraining loop
scripts/build_corpus.py, merge_corpus.py      corpus construction
scripts/probe_checkpoint.py, select_step.py   checkpoint probing and selection
scripts/check_checkpoints.py    loads the released checkpoints
scripts/fetch_release.py        downloads the corpus, and a checkpoint mirror if configured (make fetch)
scripts/reorder_atlas.py        permute parcels between atlas orderings
configs/                        run configs of the four pretraining runs, subject-set checksums
figures/                        figure scripts, their data, and the scripts that produce that data
results/, results939/           committed results, one JSON per cell or run
release/                        the two checkpoints (tracked) and the corpus (downloaded, not tracked); see release/README.md
tests/                          smoke tests and the golden references
```
