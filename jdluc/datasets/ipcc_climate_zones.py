"""Intergovernmental Panel on Climate Change | Climate Zones

license: no access and use limitations, per its metadata

year: ~static

Audebert, P., Tullis, J. A., Ogle, S. M., Bernoux, M., & Schiettecatte, L.-S. (2021). IPCC climate zones 1985-2015 [Data set]. IPCC Task Force on National Greenhouse Gas Inventories. -- an updated version of Figure 3A.5.1 in Volume 4, Chapter 3 of the 2019 Refinement.
Calvo Buendia, E et al. (2019). 2019 Refinement to the 2006 IPCC Guidelines for National Greenhouse Gas Inventories. IPCC, Switzerland. -- its Figure 3A.5.2 is the decision tree the raster implements.

https://www.ipcc-nggip.iges.or.jp/faq/img/IPCC_Climate_Zones_Map_raster.zip, linked from https://www.ipcc-nggip.iges.or.jp/learn-explore/faqs/

# Methodology

- each 0.5° cell's zone comes from the Figure 3A.5.2 decision tree, applied to CRU TS4.00 monthly
  temperature and precipitation for 1985-2015 and to GTOPO30 elevation aggregated to CRU's cells
- the tree has 12 zones, coded 1 to 12; `Zone` names the first 10, which `emit`'s factor tables
  cover, and leaves out polar moist (11) and polar dry (12)
"""

import enum

import rasterio
import rasterio.transform

from jdluc import config, storage, tiling
from jdluc.datasets import base


def _save_tile_id_to_local_path(local_path: str, tile_id: str) -> None:
    # NB: the IPCC's server refuses automated downloads (a Cloudflare JavaScript challenge), so the
    # zip is downloaded by hand in a browser and copied, unchanged, to this path in the ingest root
    path_to_zip = storage.join_uri(
        prefix="source/ipcc/climate-zones/IPCC_Climate_Zones_Map_raster.zip",
        root=config.Config.from_dot_env().ingest_root,
    )
    # The global 0.5° grid of the CRU climate data. The source's stored transform is slightly off it
    # (a pixel size of 0.500000026° and a top edge at 90.0000094°, at most 2 m out anywhere), so the
    # zones are written on this exact grid instead
    transform = rasterio.transform.from_origin(
        north=90, west=-180, xsize=0.5, ysize=0.5
    )
    with rasterio.open(
        fp=f"/vsizip/{storage.to_gdal_path(uri=path_to_zip):s}/Raster/ipcc_climate_1985-2015.tif"
    ) as source:
        assert source.crs.to_epsg() == 4326, f"{source.crs=:}"
        assert (source.height, source.width) == (360, 720), f"{source.shape=:}"
        assert source.nodata == DATASET.no_data, f"{source.nodata=:}"
        # A tolerance of 0.0001° (11 m): far finer than a 0.5° cell, but loose enough to accept the
        # source's slightly-off transform
        assert source.transform.almost_equals(transform, precision=1e-4), (
            f"{source.transform=:}"
        )
        zones = source.read(1)
    with rasterio.open(
        count=1,
        crs=4326,
        dtype=DATASET.dtype,
        fp=local_path,
        height=zones.shape[0],
        mode="w",
        nodata=DATASET.no_data,
        transform=transform,
        width=zones.shape[1],
    ) as dataset:
        dataset.write(zones, 1)


DATASET = base.RasterDataset(
    band_names=["climate-zone"],
    band_type=base.BandType.CATEGORICAL,
    dtype="uint8",
    no_data=(1 << 8) - 1,
    partitioning=tiling.Partitioning.WHOLE_WORLD,
    product_name="climate-zones",
    save_tile_id_to_local_path=_save_tile_id_to_local_path,
    source_name="ipcc",
    # v1: migrated from Lewis (2022) to the IPCC's own raster (Audebert et al. 2021)
    version="v1",
)


class Zone(enum.IntEnum):
    TROPICAL_MONTANE = enum.auto()
    TROPICAL_WET = enum.auto()
    TROPICAL_MOIST = enum.auto()
    TROPICAL_DRY = enum.auto()
    WARM_TEMPERATE_MOIST = enum.auto()
    WARM_TEMPERATE_DRY = enum.auto()
    COOL_TEMPERATE_MOIST = enum.auto()
    COOL_TEMPERATE_DRY = enum.auto()
    BOREAL_MOIST = enum.auto()
    BOREAL_DRY = enum.auto()
