# Released checkpoints and pretraining corpus

The two encoders are committed in `checkpoints/` and published on Hugging Face
([F-BERT-1M](https://huggingface.co/Marraffini-Giovanni/fbert-1m),
[F-BERT-8M](https://huggingface.co/Marraffini-Giovanni/fbert-8m)). The pretraining corpus (26 GB) is
published at [Marraffini-Giovanni/fbert-corpus](https://huggingface.co/datasets/Marraffini-Giovanni/fbert-corpus);
`python scripts/fetch_release.py --corpus` downloads it into `corpus/` (copy `.env.example` to `.env`
first; it holds the repository ids).

The encoders were pretrained on a preliminary subset of
[Open-fMIND](https://huggingface.co/datasets/cbarbano/open-fmind) (Barbano, Marraffini and
Wassermann, 2026, [arXiv:2611.21215](https://arxiv.org/abs/2611.21215)), which is now public.

The two checkpoints are tracked by git; the corpus is downloaded and is not.
`python scripts/check_checkpoints.py` loads every checkpoint below and prints
its architecture and parameter count.

## Checkpoints (`checkpoints/`)

| file | model | size | step | config | paper rows |
|---|---|---|---|---|---|
| `fbert_1m.pth` | F-BERT-1M, 128d 4L 4H ff512, 0.851M parameters | 3.3 MB | 56 000 | `configs/pretrain_1M.json` | F-BERT-1M rows of tab:bench, tab:cohorts, tab:adhd and tab:paired (full scan and 2.4 min); the CKA 1M cells of tab:objbatch and tab:scale |
| `fbert_8m.pth` | F-BERT-8M, 384d 8L 8H ff512, 8.070M parameters | 30.8 MB | 12 000 | `configs/pretrain_8M.json` | F-BERT-8M rows of the same tables; the CKA 8M cells of tab:scale |

Each file is a dict with `state_dict` (the `fcpower.encoder.WindowEncoder`
weights), the run `config`, the training `step` and the training `loss`; no
optimiser state, so `scripts/pretrain.py --resume` from a released file is a
warm restart. Both runs use the CKA objective
(`fcpower.objective.kernel_alignment_loss`), batch 1024, learning rate
8.5e-4, weight decay 1e-4, 100 warm-up steps, cosine decay over 300 000 steps
and seed 0. The 8M run was interrupted and continued from its own step-4000
checkpoint with full optimiser state. The step of each checkpoint is the one
whose windowed HCP-YA cognition score is highest among the probed checkpoints
of the run (`results/pretrain_probes/`, `scripts/table_pretrain.py --render`
lists them); the selection used the same cross-validation that reports the
score, and `results/pretrain_probes/select_step*.json` put the optimism of that
choice at about 0.03.

## Corpus (`corpus/`)

Built by `scripts/build_corpus.py` (16 shards, `--n-rois 450 --window 80
--alpha 0.35`) and `scripts/merge_corpus.py` from 27 835 recordings of 162
public OpenNeuro datasets (6 643 resting-state, by task names that start with
`rest` other than `restudy`; the rest task and movie runs),
parcellated at Schaefer-400 plus Tian-S3 (450 regions).

| file | shape | dtype | content |
|---|---|---|---|
| `windows.npy` | (106397, 450, 80) | float32 | the student's input: non-overlapping 80-volume windows of every recording, one final overlapping window when the remainder is at least 40 volumes |
| `teachers.npy` | (27835, 101025) | float32 | the teacher: for each complete recording, the vectorised upper triangle (off-diagonal entries scaled by sqrt 2) of FC^0.35, centred and unit-norm (`fcpower.objective.teacher_vector`) |
| `window_to_recording.npy` | (106397,) | int32 | row of `teachers.npy` each window belongs to |
| `recordings.json` | list of 27835 strings | | the recording id of each `teachers.npy` row, in order, as `<dataset>/<subject>/<subject>_task-<task>` |

`scripts/pretrain.py --config configs/pretrain_1M.json` trains against this
directory (`"corpus": "release/corpus"`). Recordings shorter than 80 volumes
were dropped when the corpus was built.

## Licences

Each dataset in the corpus keeps its own OpenNeuro licence, and the windows
derived from it inherit that licence. `LICENSES.md` lists every dataset with
its licence, snapshot and name; `corpus/licenses.json` gives the same
information keyed by dataset id (`ds000030` -> licence, recordings, snapshot,
name, url) and `corpus/LICENSE_SUMMARY.json` the counts. 138 datasets are
CC0, 6 PDDL 1.0, 16 state no licence in `dataset_description.json` (OpenNeuro
upload terms require CC0), 1 is CC BY 4.0 (`ds001634`) and 1 is
**CC BY-NC 4.0 (`ds001338`)**, so the corpus as a whole is for non-commercial
use unless the windows of `ds001338` are removed. Please cite the original
datasets when using the corpus.
