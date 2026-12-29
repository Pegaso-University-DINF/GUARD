Put the patient splits used in the paper here as `splits.json` (copied from `results_fu/splits.json`).

The file lists, for M&Ms vendors A, B and C, the patient codes of the update-training, validation and test
groups. If it is missing, `scripts/01_prepare_data.py` creates it with the same procedure and seed as in the
paper (stratified by centre and pathology, seed 0); keeping the stored file guarantees identical splits.
