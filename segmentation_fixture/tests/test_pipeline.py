import numpy as np

from defectseg.data import generate_split
from defectseg.metrics import dice_per_class
from defectseg.model import TinyUNet
from defectseg.run import predict, train


def test_short_training_run_improves_loss_and_predicts_valid_classes():
    x, y = generate_split(2, seed=3)
    model = TinyUNet(seed=0)
    history = train(model, x, y, epochs=2, batch_size=4, lr=0.02,
                    momentum=0.9, seed=0)
    assert len(history) == 2
    assert np.isfinite(history).all()
    assert history[-1] < history[0]
    pred = np.stack([predict(model, image) for image in x[:4]])
    assert pred.shape == (4, 48, 48)
    assert set(np.unique(pred)) <= {0, 1, 2, 3}
    assert set(dice_per_class(y[:4], pred, classes=range(4))) == {0, 1, 2, 3}
