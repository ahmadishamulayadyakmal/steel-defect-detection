"""Small NumPy-only U-Net-style baseline for steel surface-defect segmentation.

No plant data and no deep-learning framework are used. The model is a compact
encoder/decoder trained with hand-written backpropagation so the whole case
study runs from a clean checkout with only numpy + pytest installed.
"""

__version__ = "0.1.0"
