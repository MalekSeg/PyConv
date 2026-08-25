import pytest
import numpy as np
import xarray as xr
from PyConv import physics


def test_density(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    assert rho.shape == ds.TABS.shape
    assert (rho.values > 0).all()


def test_precipitable_water(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    pw = physics._precipitable_water(dim_z="z", QV=ds.QV, rho=rho, verbose=False)
    assert pw.shape == (len(ds.time), len(ds.y), len(ds.x))
    assert (pw.values > 0).all()


def test_sigma_PW(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    pw = physics._precipitable_water(dim_z="z", QV=ds.QV, rho=rho, verbose=False)
    sigma = physics._sigma_PW(PW=pw, dim_x="x", dim_y="y", verbose=False)
    assert len(sigma) == len(ds.time)
    assert (sigma.values >= 0).all()


def test_liquid_water_path(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    lwp = physics._liquid_water_path(dim_z="z", QC=ds.QC, rho=rho, verbose=False)
    assert lwp.shape == (len(ds.time), len(ds.y), len(ds.x))
    assert (lwp.values >= 0).all()


def test_ice_water_path(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    iwp = physics._ice_water_path(dim_z="z", QI=ds.QI, rho=rho, verbose=False)
    assert iwp.shape == (len(ds.time), len(ds.y), len(ds.x))
    assert (iwp.values >= 0).all()


def test_precipitation(sample_dataset):
    ds = sample_dataset
    rho = physics._density(T=ds.TABS, P=ds.p + ds.PP, verbose=False)
    precip = physics._precipitation(QR=ds.QR, rho=rho, verbose=False)
    assert precip.shape == ds.QR.shape
    assert (precip.values >= 0).all()

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
