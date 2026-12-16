import numpy as np

from defectseg.model import TinyUNet


def _smooth_model(seed=1):
    """Model with small weights and positive biases: no ReLU kinks, so
    central finite differences are reliable for the gradient check."""
    rng = np.random.default_rng(seed)
    model = TinyUNet(seed=seed, num_classes=4, base=2)
    for key, value in model.params.items():
        if key.endswith(".w"):
            model.params[key] = (value * 0.01).astype(np.float64)
        else:
            model.params[key] = (value + 1.0).astype(np.float64)
    x = rng.normal(0, 1, (1, 8, 8))
    dout = rng.normal(0, 1, (4, 8, 8))
    return model, x, dout


def test_forward_shape_and_determinism():
    model, x, _ = _smooth_model()
    out1, _ = model.forward(x)
    out2, _ = model.forward(x)
    assert out1.shape == (4, 8, 8)
    assert np.array_equal(out1, out2)


def test_backprop_matches_finite_differences():
    model, x, dout = _smooth_model()
    _, cache = model.forward(x)
    grads = model.backward(dout, cache)

    def loss():
        return float((model.forward(x)[0] * dout).sum())

    eps = 1e-6
    for key, grad in grads.items():
        arr = model.params[key]
        idx = np.unravel_index(np.argmax(np.abs(grad)), grad.shape)
        original = arr[idx]
        arr[idx] = original + eps
        plus = loss()
        arr[idx] = original - eps
        minus = loss()
        arr[idx] = original
        fd = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(float(grad[idx]), fd, rtol=1e-4, atol=1e-8,
                                   err_msg=f"gradient mismatch for {key}")


def test_parameter_update_changes_logits():
    model, x, _ = _smooth_model()
    before, _ = model.forward(x)
    grads = {k: np.ones_like(v) * 1e-3 for k, v in model.params.items()}
    model.update(grads, lr=0.1, momentum=0.0)
    after, _ = model.forward(x)
    assert not np.allclose(before, after)
