"""Huang et al. | A global map of root biomass across the world's forests

license: CC BY 4.0

year: ~2010 (the year of the main covariate AGB)

Huang, Y., Ciais, P., Santoro, M., et al. (2021). A global map of root biomass across the world's forests. Earth System Science Data, 13, 4263-4274. https://doi.org/10.5194/essd-13-4263-2021
Huang, Yuanyuan; Ciais, Phillipe; Santoro, Maurizio; Makowski, David; Chave, Jerome; Schepaschenko, Dmitry; et al. (2020). Supporting data and code for A global map of root biomass across the world's forests. figshare. Dataset. https://doi.org/10.6084/m9.figshare.12199637.v1

https://essd.copernicus.org/articles/13/4263/2021/

# Methodology

- Labels from 10k field measurements across 465 species and 10 biomes
- Random forest regressor
- 47 covariates: shoot biomass, height, soil properties, climate aggregates, water table properties
"""

import logging
import os
import tempfile
import zipfile

import numpy
import rasterio
import rasterio.transform
import xarray

from jdluc import tiling, utils
from jdluc.datasets import base

logger = logging.getLogger(__name__)


# All tiles share one (expensive) download, so cache it
@utils.threadsafe_cache
def _get_dataarray() -> xarray.DataArray:
    with tempfile.TemporaryDirectory() as local_dir:
        path_to_zip = os.path.join(local_dir, "data.zip")
        utils.save_remote_url_to_local_path(
            local_path=path_to_zip,
            params={},
            remote_url="https://ndownloader.figshare.com/files/22432460",
        )
        logger.info(f"Extracting .nc from {path_to_zip=:s}")
        path_to_nc: str | None = None
        with zipfile.ZipFile(file=path_to_zip) as zf:
            for name in zf.namelist():
                if name.endswith("pergridarea_bgb.nc"):
                    path_to_nc = zf.extract(name, local_dir)
                    break
        assert path_to_nc is not None
        logger.info(f"Loading {path_to_nc=:s} into xarray")
        ds: xarray.Dataset = xarray.open_dataset(path_to_nc)
        return ds["AROOT"].fillna(0).load()


def _save_tile_id_to_local_path(local_path: str, tile_id: str) -> None:
    da = _get_dataarray()
    max_lat, min_lon = tiling.get_lat_lon_for_tile_id(tile_id=tile_id)
    cells_per_degree = 120
    cells_per_tile = 10 * cells_per_degree
    # NB: count cells by index; the source's corner labels, with float error, make label slices miss by a column
    first_column = round((min_lon - float(da.LON[0])) * cells_per_degree)
    north_row = round((max_lat - float(da.LAT[0])) * cells_per_degree)
    assert abs(float(da.LON[first_column]) - min_lon) < 1e-6, f"{tile_id=:s}"
    assert abs(float(da.LAT[north_row]) - max_lat) < 1e-6, f"{tile_id=:s}"
    # The source stops at 56°S; tiles reaching past it keep 0 (no roots) there
    south_row = max(north_row - cells_per_tile + 1, 0)
    roots = numpy.zeros((cells_per_tile, cells_per_tile), dtype=numpy.float32)
    # Flip the source's south-to-north rows
    roots[: north_row - south_row + 1] = da.isel(
        LAT=slice(south_row, north_row + 1),
        LON=slice(first_column, first_column + cells_per_tile),
    ).values[::-1]
    logger.info(f"Saving {tile_id=:s} to {local_path=:s}")
    with rasterio.open(
        count=1,
        crs=4326,
        dtype=DATASET.dtype,
        fp=local_path,
        height=cells_per_tile,
        mode="w",
        transform=rasterio.transform.from_origin(
            north=max_lat,
            west=min_lon,
            xsize=1 / cells_per_degree,
            ysize=1 / cells_per_degree,
        ),
        width=cells_per_tile,
    ) as dataset:
        dataset.write(roots, 1)


DATASET = base.RasterDataset(
    band_names=["belowground-biomass-mg-per-ha"],
    band_type=base.BandType.INTENSIVE,
    dtype="float32",
    no_data=None,
    partitioning=tiling.Partitioning.TEN_DEGREE_TILE,
    product_name="bgb",
    save_tile_id_to_local_path=_save_tile_id_to_local_path,
    source_name="huang",
    # v1: fix a one-cell offset by cutting tiles by index, and pad the 50S tiles to full height
    version="v1",
)
