# Controls added during the review

Results of the experiments run for the reviewers of the paper (ICLR 2027). Every file holds per-fold values, so the paired tests can be recomputed.

| Folder | Control | Where it appears in the paper |
|---|---|---|
| `table3/table3_alpha1_encoders.json` | F-BERT-1M and F-BERT-8M pretrained with the raw connectome as teacher (exponent 1 instead of 0.35, everything else as in `configs/pretrain_1M.json` and `configs/pretrain_8M.json`), scored as in the benchmark table: HCP-YA cognitive composite, sex and age on the full scan and on 2.4 minutes, CoRR identification. Rows `A1-small` and `A1-big`; `hcp_pairs` and `corr_pairs` hold the paired tests against the released encoders and against FC. | Section 5.4, Appendix J |
| `nested_alpha/results/` | The exponent selected inside each training fold, together with the ridge penalty, on HCP-YA and AOMIC-ID1000 at Schaefer-400 (200 folds). | Table 1, Appendix B |
| `nonlinear/` | BrainNetCNN and a two-hidden-layer MLP trained on FC and on FC^0.35, with KRR on the same 50 folds (first 5 repetitions). The `tangent` files are the three predictors on the tangent-space connectome, and `krr_demean` is KRR on the group-demeaned connectome. | Appendix F |
| `eig_threshold/` | The 2.4-minute rows re-scored under different treatments of the zero eigenvalues of a short-window correlation matrix. | Section 3.2, Appendix D |
| `spectrum_parc/` | Concentration of the eigenvalue spectrum at Schaefer-100 to 400, before and after the transform. | Section 7 |
| `native/` | BrainLM, Brain-JEPA and BrainHarmonix on HCP-YA with inputs prepared as their released code prepares them: the convention search, the encoding checks and the paired probes. | Table 3, Appendix I |

The scripts that produced `nested_alpha/`, `nonlinear/`, `eig_threshold/` and `spectrum_parc/` are not in the repository yet.
