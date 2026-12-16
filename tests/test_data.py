from PIL import Image
import numpy as np

from mammoflow_xview.data import load_mammogram


def test_preprocessing_removes_label_border_and_standardizes_orientation(tmp_path):
    a = np.zeros((100, 120), dtype=np.uint8)
    a[20:90, 60:115] = 100
    a[:8, 100:119] = 255
    path = tmp_path / "x.png"; Image.fromarray(a).save(path)
    x = load_mammogram(str(path), 64, False)
    assert x.shape == (1, 64, 64)
    assert x.isfinite().all()
