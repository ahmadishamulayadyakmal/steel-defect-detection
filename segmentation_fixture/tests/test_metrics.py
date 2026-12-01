import numpy as np

from defectseg.metrics import dice_per_class, mean_defect_dice


def test_dice_exact_values():
    y_true = np.array([[0, 0, 1, 1], [2, 2, 2, 0]])
    y_pred = np.array([[0, 1, 1, 1], [2, 2, 0, 0]])
    d = dice_per_class(y_true, y_pred, classes=(0, 1, 2))
    # class 0: truth={0,1,7}, pred={0,6,7} -> inter={0,7}=2, dice=4/6=2/3
    assert np.isclose(d[0], 2 / 3)
    # class 1: truth={2,3}, pred={1,2,3} -> inter=2, dice=4/5=0.8
    assert np.isclose(d[1], 0.8)
    # class 2: truth={4,5,6}, pred={4,5} -> inter=2, dice=4/5=0.8
    assert np.isclose(d[2], 0.8)


def test_dice_empty_and_extremes():
    y = np.array([[0, 1], [1, 0]])
    assert dice_per_class(y, y, classes=(0, 1)) == {0: 1.0, 1: 1.0}
    assert dice_per_class(y, 1 - y, classes=(0, 1)) == {0: 0.0, 1: 0.0}
    absent = np.zeros_like(y)
    assert dice_per_class(absent, absent, classes=(0, 5)) == {0: 1.0, 5: 1.0}


def test_mean_defect_dice_excludes_background():
    d = {0: 1.0, 1: 0.6, 2: 0.4, 3: 0.2}
    assert np.isclose(mean_defect_dice(d), 0.4)
