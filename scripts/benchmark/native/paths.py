"""Where the native-input pipeline for the published encoders reads and writes.

Everything comes from the environment:

  FCPOWER_DATA       as in the README; results go to $FCPOWER_DATA/native
  FCPOWER_HCP_RAW    HCP-YA S1200 root, <subject>/MNINonLinear/Results/rfMRI_REST1_LR/
                     rfMRI_REST1_LR_hp2000_clean.nii.gz
  FCPOWER_ATLASES    Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz,
                     Schaefer2018_400Parcels_17Networks_order_FSLMNI152_2mm.nii.gz,
                     Tian_Subcortex_S3_3T.nii.gz, Tian_Subcortex_S3_3T_2009cAsym.nii.gz,
                     A424+2mm.nii.gz (from BrainLM's toolkit/atlases)
  FCPOWER_OFFICIAL   clones of the released code of the published encoders:
                     Brain-JEPA/ (Eric-LRL/Brain-JEPA), BrainLM/ (vandijklab/BrainLM),
                     Brain-Harmony/ (hzlab/Brain-Harmony)
  FCPOWER_BFM_CODE   directory holding the package `models` (inference wrappers for brainlm,
                     brainjepa, brainharmony) and their checkpoints in models/pretrained_models/
  FCPOWER_DEMO       HCP-YA demographics CSV with columns Subject, Gender, Age_in_Yrs
  FCPOWER_BENCH      (other cohorts) the paper's parcellations of CoRR, ADHD-200 and ABIDE-I,
                     <cohort>/*_timeseries.pt, whose file names give the scans to process
"""
import os
import sys

_env = os.environ.get
DATA = _env("FCPOWER_DATA", "data")
OUT = f"{DATA}/native"
HCP = f"{DATA}/hcp_cognition"
HCP_RAW = _env("FCPOWER_HCP_RAW", "")
ATLASES = _env("FCPOWER_ATLASES", "")
OFFICIAL = _env("FCPOWER_OFFICIAL", "")
BFM = _env("FCPOWER_BFM_CODE", "")
DEMO = _env("FCPOWER_DEMO", f"{HCP}/demographics.csv")
BENCH = _env("FCPOWER_BENCH", f"{DATA}/bench")

if BFM:
    sys.path.insert(0, BFM)
