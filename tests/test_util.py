import pytest
import numpy as np
import xarray as xr
from scipy.ndimage import label
from PyConv import util


def test_dz():
    z = np.array([100, 300, 600, 1000])
    dz = util._dz(z, add_0=True)
    assert len(dz) == len(z)
    assert dz[0] == 0.0


def test_merge_labels():
    mask = np.array([
        [0, 1, 2],
        [0, 1, 2],
        [0, 0, 0]
    ])
    merged = util._merge_labels(mask)
    assert merged.shape == mask.shape


def test_merge_labels_periodic():
    mask = np.array([
        [False, False, True, True, True],
        [True, True, False, True, False],
        [False, False, False, False, False],
        [False, True, True, False, True],
        [False, True, True, False, False]
    ])
    labeled, num_features = label(mask)
    merged = util._merge_labels_periodic(labeled)
    assert merged.shape == mask.shape
    assert np.max(merged) <= num_features


def test_keep_touching_labels():
    mask1 = np.array([
        [0, 1, 1],
        [0, 0, 0],
        [2, 2, 0]
    ])
    mask2 = np.array([
        [0, 1, 0],
        [0, 0, 0],
        [0, 0, 0]
    ])
    result = util._keep_touching_labels(mask1, mask2)
    assert np.any(result == 1)
    assert not np.any(result == 2)


def test_create_discrete_colormap():
    cmap = util.create_discrete_colormap(cmap="viridis", num_colors=5)
    assert cmap is not None

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
