"""Where the ONNX models live, and whether they are here yet.

Model-dependent tests skip with a clear reason when the models are absent, so a
fresh clone can run the suite before fetch_models.py has been run.
"""

import os

import pytest

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
YUNET = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
R50 = os.path.join(MODEL_DIR, "w600k_r50.onnx")
MODELS_PRESENT = os.path.isfile(YUNET) and os.path.isfile(R50)
needs_models = pytest.mark.skipif(not MODELS_PRESENT, reason="run fetch_models.py first")
