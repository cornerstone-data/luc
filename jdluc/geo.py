import collections.abc
import dataclasses
import logging
import math

import numpy
import rasterio
import rasterio.enums
import rasterio.shutil
import rasterio.transform
import shapely
import xarray

logger = logging.getLogger(__name__)


def set_band_names_for_geotiff(
    band_names: collections.abc.Sequence[str], path_to_geotiff: str
) -> None:
    logger.info(f"Setting {band_names=:} for {path_to_geotiff=:s}")
    with rasterio.open(fp=path_to_geotiff, mode="r+") as dataset:
        for idx, band_name in enumerate(band_names, start=1):
            dataset.set_band_description(idx, band_name)


def get_overview_level(height: int, width: int, minimum_pixels: int = 64) -> int:
    if (pixel_ratio := min(height, width) // minimum_pixels) > 0:
        return math.floor(math.log2(pixel_ratio))
    else:
        return 0


def convert_geotiff_to_cog(
    metadata: dict[str, str],
    no_data: float | int | None,
    path_to_cog: str,
    path_to_geotiff: str,
) -> None:
    logger.info(f"Setting {no_data=:} and {metadata=:} for {path_to_geotiff=:s}")
    # NB: build the overviews in a separate file that stores the bands pixel by pixel.  Inside a
    # GeoTIFF that stores each band on its own, as FDaP's does, GDAL picks different pixels for
    # an overview whose size does not divide the tile's evenly, so the same values would get
    # different overviews depending on how their GeoTIFF was written
    with (
        rasterio.Env(
            COMPRESS_OVERVIEW="DEFLATE",
            GDAL_NUM_THREADS="ALL_CPUS",
            INTERLEAVE_OVERVIEW="PIXEL",
            TIFF_USE_OVR=True,
        ),
        rasterio.open(fp=path_to_geotiff, mode="r+") as dataset,
    ):
        if no_data is not None:
            dataset.nodata = no_data
        dataset.update_tags(OVERVIEW_RESAMPLING="NEAREST", **metadata)
        overview_level = get_overview_level(height=dataset.height, width=dataset.width)
        logger.info(f"Building {overview_level=:d} overviews for {path_to_geotiff=:s}")
        dataset.build_overviews(
            factors=[1 << level for level in range(1, overview_level + 1)],
            resampling=rasterio.enums.Resampling.nearest,
        )
    logger.info(f"Converting from {path_to_geotiff=:s} to {path_to_cog=:s}")
    rasterio.shutil.copy(
        path_to_geotiff,
        path_to_cog,
        BIGTIFF="IF_SAFER",
        BLOCKSIZE=512,
        COMPRESS="DEFLATE",
        NUM_THREADS="ALL_CPUS",
        OVERVIEWS="FORCE_USE_EXISTING",
        driver="COG",
    )


# NB: an equal-area projection, so that parts of one jurisdiction can be ranked by size
EQUAL_AREA_CRS = 6933


def convert_vector_to_flatgeobuf(
    id_column_names: tuple[str, ...],
    name_column_names: tuple[str, ...],
    path_to_flatgeobuf: str,
    path_to_vector: str,
) -> None:
    import geopandas

    def maybe_repair_mojibake(name: str) -> str:
        try:
            return name.encode("latin-1").decode("utf-8")
        except UnicodeError:
            return name

    logger.info(
        f"Opening {path_to_vector=:s} for {id_column_names=:} and {name_column_names=:}"
    )
    gdf: geopandas.GeoDataFrame = geopandas.read_file(
        columns=id_column_names + name_column_names, filename=path_to_vector
    )
    logger.info(
        f"Forming {id_column_names=:} and {name_column_names=:}, dissolving, and saving to {path_to_flatgeobuf=:s}"
    )
    (
        geopandas.GeoDataFrame(
            crs=gdf.crs,
            data={
                "id": gdf[list(id_column_names)].astype(str).agg(" | ".join, axis=1),
                "name": gdf[list(name_column_names)]
                .astype(str)
                .map(maybe_repair_mojibake)
                .agg(" | ".join, axis=1),
                # NB: so that dissolve can inherit values from the largest regions
                "square_meters": gdf.geometry.to_crs(crs=EQUAL_AREA_CRS).area,
            },
            geometry=gdf.geometry,
        )
        .sort_values(ascending=False, by="square_meters")
        .dissolve(by="id")
        .drop(columns="square_meters")
        .reset_index(drop=False)
        .to_file(path_to_flatgeobuf, SPATIAL_INDEX=True, driver="FlatGeobuf")
    )


def validate_geotiff(dtype: str, path_to_geotiff: str) -> None:
    logger.info(f"Validating integrity of {path_to_geotiff=:s}")
    with rasterio.open(path_to_geotiff) as dataset:
        assert isinstance(dataset, rasterio.DatasetReader)
        assert dataset.crs is not None
        assert dataset.crs.to_epsg() == 4326
        assert set(dataset.dtypes) == {dtype}
        assert dataset.height > 0
        assert dataset.width > 0
        assert dataset.transform.a > 0
        assert dataset.transform.e < 0
        assert rasterio.enums.ColorInterp.alpha not in dataset.colorinterp


def get_chunk_size(
    dtypes: collections.abc.Iterable[numpy.dtype],
    # 1 GiB
    max_bytes_per_chunk: int = 1 << 30,
    number_of_dimensions: int = 2,
) -> int:
    # Sum over all the variables
    bytes_per_pixel = sum(dtype.itemsize for dtype in dtypes)
    pixels_per_chunk = max_bytes_per_chunk / bytes_per_pixel
    # Round down to nearest power of two
    return 1 << int(math.log2(pixels_per_chunk) / number_of_dimensions)


ATTRS_TO_MOVE = ("_FillValue", "scale_factor", "add_offset", "dtype", "missing_value")


def unify_dtype_and_no_data(darray: xarray.DataArray) -> xarray.DataArray:
    import rioxarray  # noqa

    if (no_data := darray.rio.nodata) is not None:
        darray = darray.where(darray != no_data, other=numpy.nan)
    darray = darray.astype(numpy.float32).rio.write_nodata(numpy.nan)
    assert isinstance(darray, xarray.DataArray)
    for key in ATTRS_TO_MOVE:
        if key in darray.attrs:
            darray.encoding[key] = darray.attrs.pop(key)
    return darray.transpose(..., "y", "x")


def clip_dset(dset: xarray.Dataset, geometry: shapely.Geometry) -> xarray.Dataset:
    """`dset` clipped to `geometry` in one rioxarray call, not one per variable."""
    assert isinstance(geometry, shapely.Polygon | shapely.MultiPolygon)
    import rioxarray  # noqa

    stacked = dset.to_dataarray()
    # NB: the stack has one dtype and fills NaN outside the geometry
    assert numpy.issubdtype(stacked.dtype, numpy.floating)
    assert all(
        darray.dims == ("y", "x")
        and darray.dtype == stacked.dtype
        and (darray.rio.nodata is None or numpy.isnan(darray.rio.nodata))
        # NB: the stack drops each variable's attributes
        and not darray.attrs
        for darray in dset.data_vars.values()
    )
    overlap = geometry.intersection(shapely.box(*dset.rio.bounds()))
    if overlap.area == 0:
        logger.warning("Geometry and Dataset don't overlap; returning an empty array")
        assert set(dset.dims) == {"x", "y"}
        return dset.isel(x=slice(0, 0), y=slice(0, 0))
    return (
        stacked.rio.clip_box(*overlap.bounds, allow_one_dimensional_raster=True)
        .rio.clip([overlap], drop=True)
        .to_dataset(dim="variable")
    )


def exact_merge(*dsets: xarray.Dataset) -> xarray.Dataset:
    return xarray.merge(
        list(dsets),
        combine_attrs="identical",
        compat="identical",
        join="exact",
    ).unify_chunks()


@dataclasses.dataclass
class AxisOverlaps:
    coarse_cells: slice
    weights: numpy.ndarray


def get_overlap_weights(
    coarse_size: int, fine_size: int, fine_start: int, fine_stop: int
) -> AxisOverlaps:
    """Along one axis, the share of each fine cell that falls inside each coarse cell.

    The axis is cut into `coarse_size` equal coarse cells and, separately, into `fine_size` equal
    fine cells. Only the fine cells from `fine_start` up to `fine_stop` are looked at. The result
    names the coarse cells those fine cells fall in, and for every pair of coarse and fine cell
    gives the share of the fine cell inside the coarse cell: 1 when it lies wholly inside, 0 when
    it lies outside, and a fraction when the coarse cell's edge cuts through it.
    """
    first = fine_start * coarse_size // fine_size
    # fine_stop is exclusive, so when the last fine cell ends exactly on a coarse cell edge, the
    # coarse cell that starts at that edge isn't included
    last = (fine_stop * coarse_size - 1) // fine_size
    edges = numpy.arange(first, last + 2) * (fine_size / coarse_size)
    fine = numpy.arange(fine_start, fine_stop)[numpy.newaxis, :]
    overlaps = numpy.minimum(fine + 1, edges[1:, numpy.newaxis]) - numpy.maximum(
        fine, edges[:-1, numpy.newaxis]
    )
    return AxisOverlaps(
        coarse_cells=slice(first, last + 1), weights=overlaps.clip(min=0)
    )


def get_weighted_sums(
    block: numpy.ndarray,
    column_weights: numpy.ndarray,
    nodata: float | None,
    row_weights: numpy.ndarray,
) -> numpy.ndarray:
    """The weighted sum of the valid values in `block` and the weighted count of them, as a
    (2, coarse rows, coarse columns) array, each fine cell counted by its share of the coarse cell.
    A value is valid when it is finite and not `nodata`.

    The rows are summed over 128 columns of `block` at a time. Temporaries the size of the whole
    block are fresh memory the kernel zeroes page by page, which threads summing at once wait on;
    a strip's temporaries are small enough to be reused.
    """
    row_sums = numpy.empty(shape=(2, row_weights.shape[0], block.shape[1]))
    strip = 1 << 7  # 128
    for start in range(0, block.shape[1], strip):
        part = block[:, start : start + strip]
        valid = numpy.isfinite(part)
        if nodata is not None:
            valid &= part != nodata
        values_and_counts = numpy.stack([numpy.where(valid, part, 0), valid]).astype(
            numpy.float64
        )
        row_sums[:, :, start : start + strip] = row_weights @ values_and_counts
    return row_sums @ column_weights.T


def downscale_dset(
    dset: xarray.Dataset,
    epsg: int,
    height: int,
    resampling: rasterio.enums.Resampling,
    transform: tuple[float, float, float, float, float, float],
    width: int,
) -> xarray.Dataset:
    """Average every variable of `dset` onto a coarser grid that covers the same area.

    `transform`, `height` and `width` describe the coarser grid. Each coarse cell gets the mean of
    the fine cells inside it, skipping missing (NaN) ones. A fine cell that the edge of a coarse
    cell cuts through counts only by the share of it inside that coarse cell. A coarse cell with
    no non-missing fine cell inside it is NaN. This matches GDAL's average resampling.

    The fine grid is read one window at a time, every variable's window computed together, so
    variables derived from the same inputs share their reads and derivations. Each variable's
    weighted sum and weighted count over the window are computed alongside its reads, on dask's
    threads, and only those small sums come back. They are added to the coarse cells the window
    overlaps, and the means are taken once every window is added in. So only one window of each
    variable is in memory at once, never the whole fine grid.
    """
    import dask
    from rioxarray.rioxarray import affine_to_coords

    assert resampling == rasterio.enums.Resampling.average
    assert dset.rio.crs.to_epsg() == epsg
    assert all(darray.dims == ("y", "x") for darray in dset.data_vars.values())
    affine = rasterio.transform.Affine.from_gdal(*transform)
    # Weights by row and column index need both grids to run north to south and west to east.
    assert all(grid.a > 0 and grid.e < 0 for grid in (dset.rio.transform(), affine))
    assert numpy.allclose(
        dset.rio.bounds(),
        rasterio.transform.array_bounds(height=height, transform=affine, width=width),
    )

    logger.info(f"Downscaling {len(dset.data_vars):d} variables")
    fine_height, fine_width = dset.sizes["y"], dset.sizes["x"]
    name_to_nodata = {
        name: darray.rio.nodata for name, darray in dset.data_vars.items()
    }
    name_to_sums = {
        name: numpy.zeros(shape=(2, height, width)) for name in dset.data_vars
    }
    window = 1 << 12  # 4k
    for row_start in range(0, fine_height, window):
        row_stop = min(row_start + window, fine_height)
        rows = get_overlap_weights(
            coarse_size=height,
            fine_size=fine_height,
            fine_start=row_start,
            fine_stop=row_stop,
        )
        for column_start in range(0, fine_width, window):
            column_stop = min(column_start + window, fine_width)
            columns = get_overlap_weights(
                coarse_size=width,
                fine_size=fine_width,
                fine_start=column_start,
                fine_stop=column_stop,
            )
            window_sums = dask.compute(
                *(
                    dask.delayed(get_weighted_sums)(
                        block=dset[name].data[
                            row_start:row_stop, column_start:column_stop
                        ],
                        column_weights=columns.weights,
                        nodata=name_to_nodata[name],
                        row_weights=rows.weights,
                    )
                    for name in name_to_sums
                )
            )
            for sums, sums_in_window in zip(
                name_to_sums.values(), window_sums, strict=True
            ):
                sums[:, rows.coarse_cells, columns.coarse_cells] += sums_in_window
        logger.info(f"Downscaled rows {row_stop:d} of {fine_height:d}")

    coords = affine_to_coords(affine=affine, height=height, width=width)
    name_to_darray: dict[collections.abc.Hashable, xarray.DataArray] = {}
    for name, (numerator, denominator) in name_to_sums.items():
        mean = numpy.full(fill_value=numpy.nan, shape=(height, width))
        numpy.divide(numerator, denominator, out=mean, where=denominator > 0)
        name_to_darray[name] = unify_dtype_and_no_data(
            darray=xarray.DataArray(
                coords=coords,
                data=mean.astype(numpy.float32),
                dims=("y", "x"),
                name=name,
            ).chunk()
        )
    return xarray.Dataset(name_to_darray)


M2_PER_HECTARE = 10_000


def get_hectares_per_pixel(darray: xarray.DataArray) -> xarray.DataArray:
    """Each pixel's area on the WGS 84 ellipsoid, in hectares, from its row's latitude.

    A pixel's area is the difference between the areas from the equator to its row's two edges,
    scaled by its share of a radian of longitude. That area from the equator is half the
    semi-major axis squared times q(φ), the ellipsoid's equal-area ("authalic") latitude function.
    """
    # the WGS 84 ellipsoid
    semi_major_axis_meters = 6_378_137.0
    flattening = 1 / 298.257223563
    eccentricity_squared = flattening * (2 - flattening)
    eccentricity = math.sqrt(eccentricity_squared)

    # NB: coords are 1-D and tiny, so reducing them to scalar spacings is cheap/greedy
    delta_longitude_degrees = abs(float(darray.x.diff("x").mean()))
    delta_latitude_degrees = abs(float(darray.y.diff("y").mean()))

    def get_area_from_equator(latitude_degrees: xarray.DataArray) -> xarray.DataArray:
        """Square meters between the equator and `latitude_degrees`, per radian of longitude."""
        sine = xarray.ufuncs.sin(xarray.ufuncs.radians(latitude_degrees))
        return (
            semi_major_axis_meters**2
            / 2
            * (1 - eccentricity_squared)
            * (
                sine / (1 - eccentricity_squared * sine**2)
                + xarray.ufuncs.log(
                    (1 + eccentricity * sine) / (1 - eccentricity * sine)
                )
                / (2 * eccentricity)
            )
        )

    return (
        (
            math.radians(delta_longitude_degrees)
            # coords are pixel centers, so a row spans half a spacing to either side
            * abs(
                get_area_from_equator(
                    latitude_degrees=darray.y + delta_latitude_degrees / 2
                )
                - get_area_from_equator(
                    latitude_degrees=darray.y - delta_latitude_degrees / 2
                )
            )
            / M2_PER_HECTARE
            # broadcast across x while inheriting darray's aligned 2-D chunking
            * xarray.ones_like(darray)
        )
        .astype(numpy.float32)
        .rename("ha")
    )
