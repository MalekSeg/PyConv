import pytest
from pathlib import Path
import xarray as xr
from PyConv import netcdf


@pytest.fixture(scope="session")
def test_nc_path():
    path = Path(__file__).parent / "test.nc"
    if not path.exists():
        pytest.skip("tests/test.nc is not present on disk")
    return path


@pytest.fixture(scope="session")
def sample_dataset(test_nc_path):
    ds, filename = netcdf._open(file_index=0, path=test_nc_path.parent, rule="test.nc")
    ds = netcdf._standardize_units(
        ds=ds,
        units={
            'p': {'factor': 100, 'to': 'Pa'},
            'QV': {'factor': 1/1000, 'to': 'kg/kg'},
            'QR': {'factor': 1/1000, 'to': 'kg/kg'},
            'QC': {'factor': 1/1000, 'to': 'kg/kg'},
            'QI': {'factor': 1/1000, 'to': 'kg/kg'},
        },
        verbose=False,
    )
    return ds
