"""Place one ingested source tile per dataset onto a common grid and harmonize them.

For a single ten-degree tile, each raster dataset's tile becomes one GDAL VRT on the shared
grid, with all of its bands, held as XML text rather than written to a file, and returned as an
xarray.Dataset with one variable per source band.
Whole-world datasets are windowed onto the same grid. The result is cached.

The tile set comes from the positional ISO 3166 alpha-3 codes -- or, with `--backfill`,
from `tiling.GLOBAL_NATURE_WATCH_TILE_IDS`. Each stack is built on its own grid. `--stack`
narrows which stacks are built, so a cache can be warmed ahead of the stage that reads it.

Example invocations:
  uv run python jdluc/harmonize.py USA
  uv run python jdluc/harmonize.py --backfill --stack GLOBAL_CROP_MASK_SUPPLEMENTS
  uv run python jdluc/harmonize.py USA --stack JURISDICTIONAL_DIRECT_ATTRIBUTION
"""

import argparse
import collections
import collections.abc
import dataclasses
import enum
import logging
import typing

import numpy
import rasterio
import rasterio.enums
import rioxarray
import xarray

from jdluc import config, geo, ingest, storage, tiling, utils
from jdluc.datasets import NAME_TO_CLS, DatasetName, base, worldbank_jurisdictions

logger = logging.getLogger(__name__)


RIO_TO_GDAL_DTYPE = {
    "uint8": "Byte",
    "uint16": "UInt16",
    "int16": "Int16",
    "uint32": "UInt32",
    "int32": "Int32",
    "float32": "Float32",
    "float64": "Float64",
}


@dataclasses.dataclass
class Tile:
    band_type: base.BandType
    dtype: str
    no_data: float | int | None
    resolution: tiling.XY
    uri: str

    @classmethod
    def from_dataset_tile_id(
        cls, dataset: base.RasterDataset, root: str, tile_id: str
    ) -> typing.Self:
        uri = storage.join_uri(prefix=dataset.get_prefix(tile_id=tile_id), root=root)
        with rasterio.open(fp=uri) as ds:
            rio_dtype = next(iter(ds.dtypes))
            return cls(
                band_type=dataset.band_type,
                dtype=RIO_TO_GDAL_DTYPE[rio_dtype],
                no_data=ds.nodata,
                resolution=tiling.XY(x=ds.width, y=ds.height).validated(),
                uri=uri,
            )

    @property
    def gdal_path(self) -> str:
        return storage.to_gdal_path(uri=self.uri)


def iter_vrt_band_header(
    band_idx: int, band_name: str, dtype: str, no_data: int | float | None
) -> collections.abc.Iterator[str]:
    yield f'  <VRTRasterBand dataType="{dtype:s}" band="{band_idx:d}">'
    yield f"    <Description>{band_name:s}</Description>"
    if no_data is not None:
        yield f"    <NoDataValue>{no_data}</NoDataValue>"


def iter_vrt_band_content(
    band_idx: int,
    dest_resolution: tiling.XY,
    path_to_tile: str,
    resampling: rasterio.enums.Resampling,
    src_offset: tiling.XY,
    src_resolution: tiling.XY,
) -> collections.abc.Iterator[str]:
    yield f'    <SimpleSource resampling="{resampling.name:}">'
    yield f'      <SourceFilename relativeToVRT="0">{path_to_tile:s}</SourceFilename>'
    yield f"      <SourceBand>{band_idx:d}</SourceBand>"
    yield f'      <SrcRect xOff="{src_offset.x:d}" yOff="{src_offset.y:d}" xSize="{src_resolution.x:d}" ySize="{src_resolution.y:d}"/>'
    # NB: a VRT covers exactly one tile, so the destination rect always starts at the origin
    yield f'      <DstRect xOff="0" yOff="0" xSize="{dest_resolution.x:d}" ySize="{dest_resolution.y:d}"/>'
    yield "    </SimpleSource>"


@dataclasses.dataclass
class Grid:
    origin: tiling.XY
    resolution: tiling.XY

    @property
    def epsg(self) -> int:
        return 4326

    @classmethod
    def from_tile_id_resolution(
        cls, tile_id: str, resolution: tiling.XY
    ) -> typing.Self:
        lat, lon = tiling.get_lat_lon_for_tile_id(tile_id=tile_id)
        return cls(
            origin=tiling.XY(x=lon, y=lat),
            # NB: sanitize the provided resolution to the class we want
            resolution=tiling.XY(x=resolution.x, y=resolution.y),
        )

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.origin.x,
            10 / self.resolution.x,
            0,
            self.origin.y,
            0,
            -10 / self.resolution.y,
        )

    @property
    def iter_preamble(self) -> collections.abc.Iterator[str]:
        yield f'<VRTDataset rasterXSize="{self.resolution.x:d}" rasterYSize="{self.resolution.y:d}">'
        yield f"  <SRS>EPSG:{self.epsg:d}</SRS>"
        yield f"  <GeoTransform>{', '.join(map(str, self.transform))}</GeoTransform>"

    def get_offset_for_world(self, resolution: tiling.XY, span: tiling.XY) -> tiling.XY:
        pixels_per_degree = tiling.XY(
            x=resolution.x // span.x,
            y=resolution.y // span.y,
        ).validated()
        return tiling.XY(
            x=(self.origin.x + span.x // 2) * pixels_per_degree.x,
            y=(span.y // 2 - self.origin.y) * pixels_per_degree.y,
        ).validated()

    def get_resolution_for_world(
        self, resolution: tiling.XY, span: tiling.XY
    ) -> tiling.XY:
        return tiling.XY(
            x=resolution.x * 10 // span.x,
            y=resolution.y * 10 // span.y,
        ).validated()

    @staticmethod
    def get_resampling_for_band_type(
        band_type: base.BandType,
        dest_resolution: tiling.XY,
        src_resolution: tiling.XY,
    ) -> rasterio.enums.Resampling:
        if src_resolution == dest_resolution:
            return rasterio.enums.Resampling.nearest
        elif (
            src_resolution.x > dest_resolution.x
            and src_resolution.y > dest_resolution.y
        ):
            match band_type:
                case base.BandType.CATEGORICAL:
                    # Although mode is the natural choice, we choose nearest because
                    # it is an unbiased estimate over area -- mode systematically shrinks
                    # the minority class
                    return rasterio.enums.Resampling.nearest
                case base.BandType.EXTENSIVE:
                    raise NotImplementedError("GDAL doesn't implement sum resampling")
                case base.BandType.INTENSIVE:
                    return rasterio.enums.Resampling.average
                case _:
                    raise ValueError(band_type)
        else:
            match band_type:
                case base.BandType.CATEGORICAL:
                    return rasterio.enums.Resampling.nearest
                case base.BandType.EXTENSIVE:
                    raise NotImplementedError(
                        "GDAL doesn't implement distribution resampling"
                    )
                case base.BandType.INTENSIVE:
                    return rasterio.enums.Resampling.bilinear
                case _:
                    raise ValueError(band_type)


def get_vrt_for_dataset_tile_id(
    dataset: base.RasterDataset,
    grid: Grid,
    ignore_missing_tiles: bool,
    root: str,
    tile_id: str,
) -> str:
    lines = list(grid.iter_preamble)

    logger.info(f"Processing {dataset=}")
    if dataset.partitioning == tiling.Partitioning.TEN_DEGREE_TILE:
        uri = storage.join_uri(prefix=dataset.get_prefix(tile_id=tile_id), root=root)
        if storage.path_exists(uri=uri):
            tile = Tile.from_dataset_tile_id(
                dataset=dataset,
                root=root,
                tile_id=tile_id,
            )
            resampling = grid.get_resampling_for_band_type(
                band_type=tile.band_type,
                dest_resolution=grid.resolution,
                src_resolution=tile.resolution,
            )
            for band_idx, band_name in enumerate(
                dataset.fully_qualified_band_names, start=1
            ):
                lines.extend(
                    iter_vrt_band_header(
                        band_idx=band_idx,
                        band_name=band_name,
                        dtype=tile.dtype,
                        no_data=tile.no_data,
                    )
                )
                lines.extend(
                    iter_vrt_band_content(
                        band_idx=band_idx,
                        dest_resolution=grid.resolution,
                        path_to_tile=tile.gdal_path,
                        resampling=resampling,
                        src_offset=tiling.XY(x=0, y=0),
                        src_resolution=tile.resolution,
                    )
                )
                lines.append("  </VRTRasterBand>")
        elif ignore_missing_tiles:
            logger.warning(
                f"{tile_id=:s} is missing for {dataset=} but due to {ignore_missing_tiles=} we are emitting all-no-data bands"
            )
            # Bands with no source read as no-data everywhere
            for band_idx, band_name in enumerate(
                dataset.fully_qualified_band_names, start=1
            ):
                lines.extend(
                    iter_vrt_band_header(
                        band_idx=band_idx,
                        band_name=band_name,
                        dtype="Float32",
                        no_data=dataset.no_data,
                    )
                )
                lines.append("  </VRTRasterBand>")
        else:
            raise FileNotFoundError(uri)
    elif dataset.partitioning == tiling.Partitioning.WHOLE_WORLD:
        tile = Tile.from_dataset_tile_id(
            dataset=dataset,
            root=root,
            tile_id=tiling.WHOLE_WORLD_TILE_ID,
        )
        world_span = tiling.XY(x=360, y=180)
        src_offset = grid.get_offset_for_world(
            resolution=tile.resolution, span=world_span
        )
        src_resolution = grid.get_resolution_for_world(
            resolution=tile.resolution, span=world_span
        )
        resampling = grid.get_resampling_for_band_type(
            band_type=tile.band_type,
            dest_resolution=grid.resolution,
            src_resolution=src_resolution,
        )
        for band_idx, band_name in enumerate(
            dataset.fully_qualified_band_names, start=1
        ):
            lines.extend(
                iter_vrt_band_header(
                    band_idx=band_idx,
                    band_name=band_name,
                    dtype=tile.dtype,
                    no_data=tile.no_data,
                )
            )
            lines.extend(
                iter_vrt_band_content(
                    band_idx=band_idx,
                    dest_resolution=grid.resolution,
                    path_to_tile=tile.gdal_path,
                    resampling=resampling,
                    src_offset=src_offset,
                    src_resolution=src_resolution,
                )
            )
            lines.append("  </VRTRasterBand>")
    else:
        raise ValueError(dataset.partitioning)
    lines.append("</VRTDataset>")
    return "\n".join(lines)


def get_dset_for_output(
    datasets: list[base.RasterDataset],
    grid: Grid,
    ignore_missing_tiles: bool,
    root: str,
    tile_id: str,
) -> xarray.Dataset:
    darrays: list[xarray.DataArray] = []
    chunk_size = geo.get_chunk_size(
        dtypes=[numpy.dtype("float32")]
        * sum(len(dataset.fully_qualified_band_names) for dataset in datasets)
    )
    for dataset in datasets:
        logger.debug(f"Opening the VRT for {dataset=} with {chunk_size=:d}")
        # NB: GDAL opens a VRT from its XML text, so no file is written. Every band is in each
        # chunk, because a pixel-interleaved source decompresses all of its bands to read any one
        darray = rioxarray.open_rasterio(
            chunks={"band": -1, "x": chunk_size, "y": chunk_size},
            filename=get_vrt_for_dataset_tile_id(
                dataset=dataset,
                grid=grid,
                ignore_missing_tiles=ignore_missing_tiles,
                root=root,
                tile_id=tile_id,
            ),
            lock=False,
        )
        assert isinstance(darray, xarray.DataArray)
        assert darray.sizes["band"] == len(dataset.fully_qualified_band_names)
        darray.attrs.pop("long_name")
        for band_idx, band_name in enumerate(dataset.fully_qualified_band_names):
            darrays.append(
                geo.unify_dtype_and_no_data(
                    darray=darray.isel(band=band_idx, drop=True).rename(band_name)
                )
            )

    return xarray.Dataset({darray.name: darray for darray in darrays})


@storage.cache_to_zarr(ignored_args=["ignore_missing_tiles", "skip_ingest"], version=0)
def workflow(
    dataset_names: tuple[DatasetName, ...],
    ignore_missing_tiles: bool,
    skip_ingest: bool,
    tile_id: str,
    tile_resolution: tiling.XY,
) -> xarray.Dataset:
    logger.info(
        f"Running the harmonize workflow for {dataset_names=:} and {tile_id=:s}"
    )
    datasets = list(map(NAME_TO_CLS.__getitem__, dataset_names))
    cfg = config.Config.from_dot_env()

    if not skip_ingest:
        for dataset in datasets:
            ingest.workflow(
                concurrency=1,
                dataset=dataset,
                overwrite=False,
                root=cfg.ingest_root,
                tile_ids=(tile_id,),
            )

    logger.info(f"Constructing common grid for {tile_resolution=:}")
    grid = Grid.from_tile_id_resolution(resolution=tile_resolution, tile_id=tile_id)
    return get_dset_for_output(
        datasets=[
            dataset for dataset in datasets if isinstance(dataset, base.RasterDataset)
        ],
        grid=grid,
        ignore_missing_tiles=ignore_missing_tiles,
        root=cfg.ingest_root,
        tile_id=tile_id,
    )


@dataclasses.dataclass(frozen=True)
class DatasetsOnGrid:
    dataset_names: tuple[DatasetName, ...]
    tile_resolution: tiling.TileResolution


@enum.unique
class Stack(enum.Enum):
    LAND_CONVERSION_AND_EMISSIONS = DatasetsOnGrid(
        dataset_names=(
            DatasetName.GNW_GLOBAL_PEATLANDS,
            DatasetName.GNW_HARRIS_AGB,
            DatasetName.GNW_TREE_COVER_LOSS,
            DatasetName.GPW_GRASSLAND,
            DatasetName.HUANG_BGB,
            DatasetName.IPCC_CLIMATE_ZONES,
            DatasetName.LIAO_GACED30,
            DatasetName.SOILGRIDS_OCS,
        ),
        tile_resolution=tiling.TileResolution.GLAD,
    )
    GLOBAL_CROP_MASK_SUPPLEMENTS = DatasetsOnGrid(
        dataset_names=(
            DatasetName.DESCALS_OIL_PALM,
            DatasetName.FDAP_COCOA,
            DatasetName.FDAP_COFFEE,
        ),
        tile_resolution=tiling.TileResolution.GLAD,
    )
    STATISTICAL_ALLOCATION = DatasetsOnGrid(
        dataset_names=(
            DatasetName.IFPRI_MAPSPAM_PHYSICAL_AREA_2000,
            DatasetName.IFPRI_MAPSPAM_PHYSICAL_AREA_2005,
            DatasetName.IFPRI_MAPSPAM_PHYSICAL_AREA_2010,
            DatasetName.IFPRI_MAPSPAM_PHYSICAL_AREA_2020,
            DatasetName.IFPRI_MAPSPAM_PRODUCTION_2000,
            DatasetName.IFPRI_MAPSPAM_PRODUCTION_2005,
            DatasetName.IFPRI_MAPSPAM_PRODUCTION_2010,
            DatasetName.IFPRI_MAPSPAM_PRODUCTION_2020,
            DatasetName.GPW_LIVESTOCK,
        ),
        tile_resolution=tiling.TileResolution.MAPSPAM,
    )
    JURISDICTIONAL_DIRECT_PROXY_ALLOCATION = DatasetsOnGrid(
        dataset_names=(DatasetName.GPW_LIVESTOCK, DatasetName.TANG_CROPGRIDS_CROP_AREA),
        tile_resolution=tiling.TileResolution.CROPGRIDS,
    )
    # CDL covers only USA's tiles
    JURISDICTIONAL_DIRECT_ATTRIBUTION = DatasetsOnGrid(
        dataset_names=(DatasetName.USDA_NASS_CDL,),
        tile_resolution=tiling.TileResolution.GLAD,
    )


def all_unique(it: collections.abc.Iterable[str]) -> bool:
    return len(values := list(it)) == len(set(values))


# The stacks on one grid are merged with each other, so their band names must not collide
tile_resolution_to_band_names: collections.defaultdict[
    tiling.TileResolution, list[str]
] = collections.defaultdict(list)
for stack in Stack:
    tile_resolution_to_band_names[stack.value.tile_resolution].extend(
        band_name
        for dataset in map(NAME_TO_CLS.__getitem__, stack.value.dataset_names)
        if isinstance(dataset, base.RasterDataset)
        for band_name in dataset.fully_qualified_band_names
    )
for tile_resolution, band_names in tile_resolution_to_band_names.items():
    assert all_unique(it=band_names), tile_resolution


def main() -> int:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "iso_3166s",
        help="cover exactly the tiles these countries' boundaries touch",
        nargs=argparse.ZERO_OR_MORE,
        type=worldbank_jurisdictions.iso_3166_str,
    )
    parser.add_argument("--backfill", action="store_true", help="cover all GNW tiles")
    parser.add_argument("--ignore-missing-tiles", action="store_true")
    parser.add_argument(
        "--modulus",
        default=1,
        type=int,
        help="split the tiles into this many disjoint shards",
    )
    parser.add_argument(
        "--residues",
        action="append",
        type=int,
        help="build only these shards, each in [0, --modulus); repeatable, all by default",
    )
    parser.add_argument(
        "--stack",
        action="append",
        choices=sorted(stack.name for stack in Stack),
        help="build only this stack, on its own grid; repeatable, and every stack by default",
    )
    parser.add_argument("--skip-ingest", action="store_true")
    args = parser.parse_args()
    assert bool(args.iso_3166s) ^ bool(args.backfill), (
        "pass either one-or-more iso_3166s or --backfill"
    )

    stacks = tuple(Stack[name] for name in args.stack) if args.stack else tuple(Stack)
    for stack in stacks:
        for tile_id in utils.iter_sharded(
            modulus=int(args.modulus),
            residues=args.residues,
            values=(
                tiling.GLOBAL_NATURE_WATCH_TILE_IDS
                if args.backfill
                else worldbank_jurisdictions.get_ten_degree_tile_ids_for_iso_3166s(
                    iso_3166s=args.iso_3166s
                )
            ),
        ):
            workflow(
                dataset_names=stack.value.dataset_names,
                ignore_missing_tiles=args.ignore_missing_tiles,
                skip_ingest=args.skip_ingest,
                tile_id=tile_id,
                tile_resolution=stack.value.tile_resolution,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
