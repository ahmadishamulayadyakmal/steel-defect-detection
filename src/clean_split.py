"""Seeded split of the defect-free Severstal images into clean-val and clean-test.

Rule (documented, deterministic): clean image = a file in train_images/ with no row in train.csv
(12,568 - 6,666 = 5,902). The sorted clean ids are shuffled with numpy RandomState(seed); the first
N_VAL go to clean-val, the next N_TEST to clean-test. The rest (5,902 - 666 - 668) is not used.
N_VAL and N_TEST equal the sizes of the existing defect val and test splits, so each evaluation set is 50% clean.
The existing defect split (outputs/run2/split.json) is not touched, so the old defect-image numbers do not change.

shortcut: Severstal image ids are hashed, so frames from the same coil cannot be grouped; the rule is a plain
random draw. Neighbouring frames may land on both sides (not measured for clean images). Upgrade if coil ids appear.
Training stays defect-only, as before: no clean image is used for fitting.
"""

import numpy as np

N_VAL, N_TEST, SEED = 666, 668, 42


def make_clean_split(all_ids, defect_ids, n_val=N_VAL, n_test=N_TEST, seed=SEED):
    clean = sorted(set(all_ids) - set(defect_ids))
    assert len(clean) >= n_val + n_test, "not enough clean images"
    order = np.random.RandomState(seed).permutation(len(clean))
    shuffled = [clean[i] for i in order]
    return {"val": shuffled[:n_val], "test": shuffled[n_val:n_val + n_test], "n_clean_total": len(clean)}
