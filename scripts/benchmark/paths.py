"""Where the Table 2 pipeline reads its inputs and writes its results.

Everything under `FCPOWER_DATA` (see README, "Data layout"):

  hcp_cognition/       family_ids.csv, {train,test}/cognition_scores.csv,
                       all_subjects_raw.csv, demographics.csv (Subject, Gender,
                       Age_in_Yrs), temporal_segments/schaefer400/, and the
                       published encoders' HCP feature files
  aomic_cognition/     {train,test}/cognition_scores.csv, participants.tsv,
                       parcellated/schaefer400/, the published encoders' AOMIC
                       feature files
  bench/               feats_hcp_cog_sch400.npz, feats_hcp_cog.npz,
                       feats_abide_sch400.npz, feats_abide.npz, feats_adhd.npz
  bench/fm_features/   one npz per encoder and dataset (train_/test_ arrays)
  bench/abide/         labels_chunk*.csv
  bench/adhd/          labels.csv
  bench/corr/          *_timeseries.pt
  native/hcp/          BrainLM, Brain-JEPA and BrainHarmonix features computed from the
                       inputs their released code prepares (scripts/benchmark/native/)

Results go to results/benchmark/ in the repository.
"""
import os
import sys
from pathlib import Path

DATA = os.environ.get("FCPOWER_DATA", "data")
HCP = f"{DATA}/hcp_cognition"
AOMIC = f"{DATA}/aomic_cognition"
BENCH = f"{DATA}/bench"
FMF = f"{BENCH}/fm_features"
NATIVE = f"{DATA}/native"
DEMO = f"{HCP}/demographics.csv"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))          # makes `fcpower` importable from here
RESULTS = str(REPO / "results" / "benchmark")
VERIFY = f"{RESULTS}/verify"
