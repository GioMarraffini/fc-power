"""FC^alpha, the power-filtered connectome, and the kernel-aligned window encoder
pretrained against it.

  spectrum   the transform: eigendecomposition, lambda -> lambda^alpha, vectorisation
  readout    correlation-kernel ridge under replicated nested CV, paired test
  cohorts    the evaluation cohorts
  parcels    Schaefer 7-network / 17-network reordering
  encoder    F-BERT, the window encoder
  objective  kernel alignment, relational KL, teacher, phase surrogate
  corpus     the pretraining corpus and its batch sampler
"""

__version__ = "0.1.0"
