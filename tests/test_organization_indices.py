import pytest
import numpy as np
from PyConv import organization_indices


def test_get_centroids():
    mask = np.zeros((30, 30), dtype=bool)
    mask[5:8, 5:8] = True
    mask[15:18, 15:18] = True

    centroids, nobj = organization_indices._get_centroids(
        cnv_idx=mask,
        periodic_BCs=True,
        periodic_zonal=False,
        clustering_algo=True,
    )
    assert centroids.shape == (2, 2)
    assert nobj == 2


def test_get_domain_dimensions():
    mask = np.zeros((20, 30))
    dxy = 100.0
    nx, ny, lx, ly = organization_indices._get_domain_dimensions(dxy=dxy, cnv_idx=mask)
    assert nx == 30
    assert ny == 20


def test_compute_organization():
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:7, 5:7] = True
    mask[15:17, 15:17] = True
    mask[25:27, 25:27] = True

    dxy = 100.0
    rmax = 4000.0
    bins = np.linspace(0, 4000, 40)

    result = organization_indices._compute_organization(
        dxy=dxy,
        cnv_idx=mask,
        rmax=rmax,
        bins=bins,
        periodic_BCs=True,
        periodic_zonal=False,
        clustering_algo=False,
        binomial_continuous=False,
        binomial_discrete=True,
        edge_mode="none",
    )
    assert "I_org" in result
    assert "L_org" in result
    assert isinstance(result["I_org"], (float, np.floating))

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
