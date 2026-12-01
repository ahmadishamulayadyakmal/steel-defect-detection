import numpy as np

from defectseg.data import (DEFECT_CLASSES, TEST_SEED, TRAIN_SEED,
                            generate_split, load_splits)


def test_generation_is_deterministic_and_well_formed():
    a = generate_split(3, seed=11)
    b = generate_split(3, seed=11)
    x, y = a
    assert x.shape == (9, 1, 48, 48) and x.dtype == np.float32
    assert y.shape == (9, 48, 48)
    assert set(np.unique(y)) <= {0, 1, 2, 3}
    assert np.array_equal(x, b[0]) and np.array_equal(y, b[1])
    assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1


def test_reported_seeds_match_the_actual_split():
    splits = load_splits(n_train_per_class=2, n_test_per_class=2)
    direct_train = generate_split(2, seed=TRAIN_SEED)
    direct_test = generate_split(2, seed=TEST_SEED)
    assert np.array_equal(splits["train"][0], direct_train[0])
    assert np.array_equal(splits["test"][1], direct_test[1])


def test_classes_are_balanced_and_splits_do_not_overlap():
    splits = load_splits(n_train_per_class=4, n_test_per_class=2)
    xtr, ytr = splits["train"]
    xte, yte = splits["test"]
    assert len(xtr) == 12 and len(xte) == 6
    for cls in DEFECT_CLASSES:
        assert int(np.any(ytr == cls, axis=(1, 2)).sum()) == 4
        assert int(np.any(yte == cls, axis=(1, 2)).sum()) == 2
    # disjoint generator seeds => no identical train/test image
    train_bytes = set(xtr.tobytes()[i * xtr[0].nbytes:(i + 1) * xtr[0].nbytes]
                      for i in range(len(xtr)))
    test_bytes = [xte[i].tobytes() for i in range(len(xte))]
    assert not any(b in train_bytes for b in test_bytes)
