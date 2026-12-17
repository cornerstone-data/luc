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
- the climate data cover only the cells they count as land, so cells holding small islands or a
  strip of coast often have no zone; each such cell takes the nearest zone if one lies within
  `BUFFER_CELLS` cells
"""

import enum

import numpy
import rasterio
import rasterio.transform

from jdluc import config, storage, tiling
from jdluc.datasets import base

# A cell with no zone takes the nearest zone if one lies within this many 0.5° cells. It was chosen
# offline by how much of the land and crop in cells with no zone each buffer reaches: 12.61 Mha of
# land inside the World Bank admin-0 boundaries and 509 kha of CROPGRIDS crop area (its 173 crops
# summed). That land includes lakes and inland seas inside the boundaries, where the climate data
# have no values either.
#
#   buffer     land reached            crop reached
#    cells   new (kha)  cumulative   new (kha)  cumulative
#        0           0       0.00%         0.0       0.00%
#        1      11,320      89.81%       501.4      98.47%
#        2         793      96.10%         7.8     100.00%
#        3         196      97.66%         0.0     100.00%
#        4         110      98.53%         0.0     100.00%
#        5          68      99.07%         0.0     100.00%
#
# 2 cells reach all of this crop. Beyond 2 lie only remote islands with no CROPGRIDS crop, where the
# nearest zone is a poorer guess: when known zones were hidden and filled in this way, the nearest
# zone was right about 78% of the time 2 cells away and half the time 10 cells away
BUFFER_CELLS = 2


def fill_nearest_zone(
    max_cells: int, no_data: int, zones: numpy.ndarray
) -> numpy.ndarray:
    """Give each no-data cell the zone of the nearest cell that has one, if that cell lies within
    `max_cells` cells; cells farther away keep no data. Distance is Euclidean and counted in
    cells, and columns wrap around the antimeridian.

    The result is exact, found in two passes: first the nearest zone straight up or down each
    column, then the nearest of those across each row. Ties go first to the cell straight up or
    down (the upper one), then to the nearer column, west before east.
    """
    height, _ = zones.shape
    has_zone = zones != no_data
    rows = numpy.arange(height)[:, None]
    # Where a column has no zone above (or below) a cell, the row points past the grid's edge, so
    # it is never within max_cells
    above = numpy.maximum.accumulate(numpy.where(has_zone, rows, -height), axis=0)
    below = numpy.minimum.accumulate(
        numpy.where(has_zone, rows, 2 * height)[::-1], axis=0
    )[::-1]
    nearest_row = numpy.where(rows - above <= below - rows, above, below)
    row_offset = numpy.minimum(numpy.abs(nearest_row - rows), max_cells + 1)
    column_zone = numpy.take_along_axis(
        zones, numpy.clip(nearest_row, 0, height - 1), axis=0
    )
    best_squared = row_offset**2
    best_zone = column_zone
    for column_offset in range(1, max_cells + 1):
        # Rolling by +k looks at the column k cells to the west, and by -k the one k cells east
        for shift in (column_offset, -column_offset):
            squared = column_offset**2 + numpy.roll(row_offset, shift, axis=1) ** 2
            closer = squared < best_squared
            best_squared = numpy.where(closer, squared, best_squared)
            best_zone = numpy.where(
                closer, numpy.roll(column_zone, shift, axis=1), best_zone
            )
    return numpy.where(best_squared <= max_cells**2, best_zone, no_data).astype(
        zones.dtype
    )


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
        dataset.write(
            fill_nearest_zone(max_cells=BUFFER_CELLS, no_data=NO_DATA, zones=zones), 1
        )


NO_DATA = (1 << 8) - 1


DATASET = base.RasterDataset(
    band_names=["climate-zone"],
    band_type=base.BandType.CATEGORICAL,
    dtype="uint8",
    no_data=NO_DATA,
    partitioning=tiling.Partitioning.WHOLE_WORLD,
    product_name="climate-zones",
    save_tile_id_to_local_path=_save_tile_id_to_local_path,
    source_name="ipcc",
    # v1: migrated from Lewis (2022) to the IPCC's own raster (Audebert et al. 2021)
    # v2: a cell with no zone takes the nearest zone within 2 cells
    version="v2",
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
