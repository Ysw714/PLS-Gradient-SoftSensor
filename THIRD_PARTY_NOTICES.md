# Sources and attribution

- TCN/CausalConv1d and the regularization implementation were extracted from the manuscript's existing local experiment implementation, preserving state-dictionary keys and arithmetic.
- TCN background: Bai, Kolter, Koltun (2018), https://arxiv.org/abs/1803.01271.
- PLS uses scikit-learn's PLSRegression (scale=False) and NumPy QR; install these libraries separately under their own licenses.
- Two-dimensional group DRO reference: https://doi.org/10.1109/TASE.2025.3561754. The implementation is the task adaptation used in this manuscript.
- QR-SAE reference: https://doi.org/10.1109/TNNLS.2022.3144162. The implementation is the finite-budget historical-input adaptation used in this manuscript.
- Public TEP data: https://doi.org/10.7910/DVN/6C3JR1. Raw data are not redistributed here; obtain them from the provider and follow its license.
- This repository accompanies the manuscript implementation and saved results. No open-source license has been assigned yet; the authors will determine the license before an open-source release. Third-party packages and the original dataset retain their own licenses.
