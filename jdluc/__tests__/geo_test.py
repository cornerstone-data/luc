import contextlib
import math
import pathlib

import numpy
import pytest
import rasterio
import rasterio.enums
import rasterio.transform
import rasterio.warp
import shapely
import xarray
from rioxarray.rioxarray import affine_to_coords

from jdluc.geo import (
    clip_dset,
    convert_geotiff_to_cog,
    convert_vector_to_flatgeobuf,
    downscale_dset,
    get_chunk_size,
    get_hectares_per_pixel,
    get_overlap_weights,
    get_overview_level,
    get_weighted_sums,
    validate_geotiff,
)


@pytest.mark.parametrize(
    ("written", "declared", "fails"),
    (
        ("uint8", "uint8", False),
        ("uint8", "uint16", True),
        ("float32", "float32", False),
        ("int16", "uint16", True),
    ),
)
def test_validate_geotiff_holds_a_dataset_to_its_declared_dtype(
    tmp_path: pathlib.Path, written: str, declared: str, fails: bool
) -> None:
    path_to_geotiff = str(tmp_path / "geotiff.tif")
    with rasterio.open(
        path_to_geotiff,
        "w",
        count=2,
        crs=4326,
        driver="GTiff",
        dtype=written,
        height=4,
        transform=rasterio.transform.from_origin(0, 10, 0.1, 0.1),
        width=4,
    ) as dataset:
        for band_idx in (1, 2):
            dataset.write(numpy.zeros((4, 4), dtype=written), band_idx)

    with pytest.raises(AssertionError) if fails else contextlib.nullcontext():
        validate_geotiff(dtype=declared, path_to_geotiff=path_to_geotiff)


@pytest.mark.parametrize(
    ("photometric", "fails"),
    (
        pytest.param(None, True, id="four-uint8-bands-default-to-rgba"),
        pytest.param("MINISBLACK", False, id="minisblack-has-no-alpha"),
    ),
)
def test_validate_geotiff_rejects_an_alpha_band(
    tmp_path: pathlib.Path, photometric: str | None, fails: bool
) -> None:
    path_to_geotiff = str(tmp_path / "geotiff.tif")
    with rasterio.open(
        path_to_geotiff,
        "w",
        count=4,
        crs=4326,
        driver="GTiff",
        dtype="uint8",
        height=4,
        transform=rasterio.transform.from_origin(0, 10, 0.1, 0.1),
        width=4,
        **({} if photometric is None else {"photometric": photometric}),
    ) as dataset:
        dataset.write(numpy.zeros((4, 4, 4), dtype="uint8"))

    with pytest.raises(AssertionError) if fails else contextlib.nullcontext():
        validate_geotiff(dtype="uint8", path_to_geotiff=path_to_geotiff)


@pytest.mark.parametrize(
    ("height", "width", "minimum_pixels", "expected"),
    (
        (1024, 1024, 1024, 0),
        (2, 2, 1, 1),
        (1024, 1024, 1, 10),
        (1 << 32, 1 << 24, 1 << 6, 18),
    ),
)
def test_get_overview_level(
    height: int, width: int, minimum_pixels: int, expected: int
) -> None:
    assert (
        get_overview_level(height=height, minimum_pixels=minimum_pixels, width=width)
        == expected
    )


# NB: 450 is not a whole multiple of the coarsest overview factor, 4
FOUR_BAND_SIZE = 450


def get_four_band_data() -> numpy.ndarray:
    data = numpy.random.default_rng(seed=0).integers(
        0, 100, dtype="uint8", size=(4, FOUR_BAND_SIZE, FOUR_BAND_SIZE)
    )
    # Band 4 is all zero, which an RGBA reading would take for a transparent alpha band
    data[3] = 0
    # A pixel missing from band 1 only
    data[0, 0, 0] = 255
    return data


def convert_four_band_geotiff(
    data: numpy.ndarray, interleave: str, tmp_path: pathlib.Path
) -> str:
    path_to_geotiff = str(tmp_path / f"{interleave:s}-geotiff.tif")
    with rasterio.open(
        path_to_geotiff,
        "w",
        count=4,
        crs=4326,
        driver="GTiff",
        dtype="uint8",
        height=FOUR_BAND_SIZE,
        interleave=interleave,
        photometric="MINISBLACK",
        tiled=True,
        transform=rasterio.transform.from_origin(0, 10, 0.01, 0.01),
        width=FOUR_BAND_SIZE,
    ) as dataset:
        dataset.write(data)
    path_to_cog = str(tmp_path / f"{interleave:s}-cog.tif")
    convert_geotiff_to_cog(
        metadata={"cornerstone-source-name": "test"},
        no_data=255,
        path_to_cog=path_to_cog,
        path_to_geotiff=path_to_geotiff,
    )
    return path_to_cog


@pytest.mark.parametrize(
    "interleave",
    (
        pytest.param("band", id="band-interleaved"),
        pytest.param("pixel", id="pixel-interleaved"),
    ),
)
def test_convert_geotiff_to_cog_keeps_bands_values_and_metadata(
    interleave: str, tmp_path: pathlib.Path
) -> None:
    data = get_four_band_data()
    path_to_cog = convert_four_band_geotiff(
        data=data, interleave=interleave, tmp_path=tmp_path
    )

    with rasterio.open(path_to_cog) as dataset:
        assert rasterio.enums.ColorInterp.alpha not in dataset.colorinterp
        assert dataset.nodata == 255
        assert dataset.tags()["cornerstone-source-name"] == "test"
        assert dataset.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
        assert [dataset.overviews(idx) for idx in dataset.indexes] == [[2, 4]] * 4
        numpy.testing.assert_array_equal(dataset.read(), data)
    with rasterio.open(path_to_cog, overview_level=0) as dataset:
        numpy.testing.assert_array_equal(dataset.read(), data[:, ::2, ::2])
    # Each level rounds its size up from the full resolution, rather than down from the level
    # before it
    with rasterio.open(path_to_cog, overview_level=1) as dataset:
        assert dataset.shape == (math.ceil(FOUR_BAND_SIZE / 4),) * 2


def test_convert_geotiff_to_cog_samples_overviews_alike_for_either_interleave(
    tmp_path: pathlib.Path,
) -> None:
    data = get_four_band_data()
    path_to_band_cog = convert_four_band_geotiff(
        data=data, interleave="band", tmp_path=tmp_path
    )
    path_to_pixel_cog = convert_four_band_geotiff(
        data=data, interleave="pixel", tmp_path=tmp_path
    )

    with (
        rasterio.open(path_to_band_cog, overview_level=1) as band,
        rasterio.open(path_to_pixel_cog, overview_level=1) as pixel,
    ):
        numpy.testing.assert_array_equal(band.read(), pixel.read())


@pytest.mark.parametrize(
    ("dtypes", "number_of_dimensions", "chunk_size"),
    (
        ([numpy.dtype("uint8")], 1, 1 << 32),
        ([numpy.dtype("uint8")], 2, 1 << 16),
        ([numpy.dtype("uint8")], 3, 1 << 10),
        ([numpy.dtype("uint8")], 4, 1 << 8),
        ([numpy.dtype("uint16")], 1, 1 << 31),
        ([numpy.dtype("uint16")], 2, 1 << 15),
        ([numpy.dtype("uint16")], 3, 1 << 10),
        ([numpy.dtype("uint16")], 4, 1 << 7),
        ([numpy.dtype("float32")], 1, 1 << 30),
        ([numpy.dtype("float32")], 2, 1 << 15),
        ([numpy.dtype("float32")], 3, 1 << 10),
        ([numpy.dtype("float32")], 4, 1 << 7),
        ([numpy.dtype("float32")] * 1, 2, 1 << 15),
        ([numpy.dtype("float32")] * 2, 2, 1 << 14),
        ([numpy.dtype("float32")] * 3, 2, 1 << 14),
        ([numpy.dtype("float32")] * 4, 2, 1 << 14),
        ([numpy.dtype("float32")] * 5, 2, 1 << 13),
        ([numpy.dtype("float32")] * 6, 2, 1 << 13),
        ([numpy.dtype("float32")] * 7, 2, 1 << 13),
        ([numpy.dtype("float32")] * 8, 2, 1 << 13),
        ([numpy.dtype("float32")] * 9, 2, 1 << 13),
        ([numpy.dtype("float32")] * 10, 2, 1 << 13),
    ),
)
def test_get_chunk_size(
    dtypes: list[numpy.dtype], number_of_dimensions: int, chunk_size: int
) -> None:
    assert (
        get_chunk_size(
            dtypes=dtypes,
            max_bytes_per_chunk=1 << 32,
            number_of_dimensions=number_of_dimensions,
        )
        == chunk_size
    )


@pytest.mark.parametrize(
    ("geometry", "expected"),
    (
        pytest.param(shapely.box(-5, -5, +5, +5), 9, id="much larger than dset"),
        pytest.param(shapely.box(-1.5, -1.5, +1.5, +1.5), 9, id="matching bounds"),
        pytest.param(shapely.box(-0.5, -0.5, +0.5, +0.5), 1, id="middle pixel"),
        pytest.param(shapely.box(-1.5, -1.5, +0.5, +0.5), 4, id="lower-left quadrant"),
        pytest.param(shapely.box(-1.5, -1.5, +0.5, +0.5), 4, id="lower-left quadrant"),
        pytest.param(shapely.box(+1.5, +1.5, +2.5, +2.5), 0, id="touch at corner"),
        pytest.param(shapely.box(+2.5, +2.5, +3.5, +3.5), 0, id="non-overlapping"),
    ),
)
def test_clip_dset(geometry: shapely.Polygon, expected: int) -> None:
    dset = (
        xarray.DataArray(
            coords={"y": [-1, 0, +1], "x": [-1, 0, +1]},
            data=numpy.ones(dtype=numpy.float32, shape=(3, 3)),
            dims=("y", "x"),
        )
        .rio.write_crs(4326)
        .to_dataset(name="var")
    )
    result = clip_dset(dset=dset, geometry=geometry)
    assert int(result["var"].count()) == expected


@pytest.mark.parametrize(
    "geometry",
    (
        pytest.param(
            shapely.Polygon(
                [
                    (-0.5, -0.5),
                    (5.5, -0.5),
                    (5.5, 5.5),
                    (3.5, 5.5),
                    (3.5, 1.5),
                    (1.5, 1.5),
                    (1.5, 5.5),
                    (-0.5, 5.5),
                ]
            ),
            id="concave",
        ),
        pytest.param(
            shapely.MultiPolygon(
                [shapely.box(-0.5, -0.5, 1.5, 1.5), shapely.box(3.5, 3.5, 5.5, 5.5)]
            ),
            id="two-parts",
        ),
        pytest.param(shapely.box(3.5, -3, 9, 2.5), id="partly-outside"),
        pytest.param(shapely.Polygon([(0, 0), (5, 0), (0, 5)]), id="triangle"),
    ),
)
def test_clip_dset_matches_rioxarray(
    geometry: shapely.Polygon | shapely.MultiPolygon,
) -> None:
    values = numpy.arange(36, dtype=numpy.float32).reshape(6, 6)
    values[2, 1] = numpy.nan
    dset = xarray.Dataset(
        coords={"y": numpy.arange(5, -1, -1), "x": numpy.arange(6)},
        data_vars={"first": (("y", "x"), values), "second": (("y", "x"), -values)},
    ).rio.write_crs(4326)

    result = clip_dset(dset=dset, geometry=geometry)

    expected = dset.rio.clip([geometry], drop=True)
    xarray.testing.assert_identical(result, expected)
    assert result.dtypes == expected.dtypes


@pytest.mark.parametrize(
    ("fine_start", "fine_stop", "fine_size", "coarse_cells", "weights"),
    (
        pytest.param(
            0,
            10,
            10,
            slice(0, 3),
            [
                [1, 1, 1, 1 / 3, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 2 / 3, 1, 1, 2 / 3, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 1 / 3, 1, 1, 1],
            ],
            id="the whole axis",
        ),
        pytest.param(
            3,
            7,
            10,
            slice(0, 3),
            [[1 / 3, 0, 0, 0], [2 / 3, 1, 1, 2 / 3], [0, 0, 0, 1 / 3]],
            id="fine cells cut by two coarse cell edges",
        ),
        pytest.param(
            4, 6, 10, slice(1, 2), [[1, 1]], id="fine cells inside one coarse cell"
        ),
        pytest.param(
            0, 4, 12, slice(0, 1), [[1] * 4], id="first coarse cell, ending on its edge"
        ),
        pytest.param(
            4,
            8,
            12,
            slice(1, 2),
            [[1] * 4],
            id="middle coarse cell, both ends on edges",
        ),
        pytest.param(11, 12, 12, slice(2, 3), [[1]], id="last fine cell"),
    ),
)
def test_get_overlap_weights(
    fine_start: int,
    fine_stop: int,
    fine_size: int,
    coarse_cells: slice,
    weights: list[list[float]],
) -> None:
    result = get_overlap_weights(
        coarse_size=3, fine_size=fine_size, fine_start=fine_start, fine_stop=fine_stop
    )
    assert result.coarse_cells == coarse_cells
    numpy.testing.assert_allclose(result.weights, weights)
    # Each fine cell's shares across the coarse cells add up to the whole cell
    numpy.testing.assert_allclose(result.weights.sum(axis=0), 1)


@pytest.mark.parametrize(
    ("block", "expected"),
    (
        pytest.param(
            [[numpy.nan, numpy.nan], [numpy.nan, numpy.nan]], [0, 0], id="all missing"
        ),
        pytest.param([[2, 4], [6, 8]], [10.5, 2.25], id="fractional weights"),
        pytest.param([[2, numpy.nan], [6, 8]], [6.5, 1.25], id="unequal valid counts"),
    ),
)
def test_get_weighted_sums(block: list[list[float]], expected: list[float]) -> None:
    values = numpy.asarray(block)
    actual = get_weighted_sums(
        block=values,
        column_weights=numpy.array([[0.5, 1.0]]),
        nodata=None,
        row_weights=numpy.array([[1.0, 0.5]]),
    )
    # Assert the weighted sum and count before either is divided.
    numpy.testing.assert_allclose(actual[:, 0, 0], expected)


@pytest.mark.parametrize(
    ("fine_size", "coarse_size"),
    (
        pytest.param(
            1_000,
            3,
            id="coarse cell edges cut through fine cells, as 30 m to 1/12° does",
        ),
        pytest.param(900, 3, id="coarse cell edges fall on fine cell edges"),
        pytest.param(4_099, 3, id="multiple chunks with short final chunks"),
    ),
)
def test_downscale_dset_matches_a_gdal_average_warp(
    coarse_size: int, fine_size: int
) -> None:
    generator = numpy.random.default_rng(seed=0)
    values = generator.random(dtype=numpy.float32, size=(fine_size, fine_size))
    values[generator.random(size=values.shape) < 0.3] = numpy.nan
    # Every fine cell inside the top-left coarse cell is missing
    values[: fine_size // 2, : fine_size // 2] = numpy.nan
    # Set the short last chunks apart, so a chunk that is dropped or put in the wrong place
    # changes the result (a no-op when the grid fits in one 4096-cell chunk)
    values[4_096:, :] = 1_000
    values[:, 4_096:] = 2_000
    fine_transform = rasterio.transform.from_origin(
        north=20, west=-90, xsize=10 / fine_size, ysize=10 / fine_size
    )
    coarse_transform = rasterio.transform.from_origin(
        north=20, west=-90, xsize=10 / coarse_size, ysize=10 / coarse_size
    )
    # Doubling is exact in floating point, so the second variable averages to exactly twice the first
    dset = xarray.Dataset(
        coords=affine_to_coords(
            affine=fine_transform, height=fine_size, width=fine_size
        ),
        data_vars={"var": (("y", "x"), values), "doubled": (("y", "x"), 2 * values)},
    ).rio.write_crs(4326)

    expected = numpy.full(
        dtype=numpy.float32, fill_value=numpy.nan, shape=(coarse_size, coarse_size)
    )
    rasterio.warp.reproject(
        destination=expected,
        dst_crs=4326,
        dst_nodata=numpy.nan,
        dst_transform=coarse_transform,
        resampling=rasterio.enums.Resampling.average,
        source=values,
        src_crs=4326,
        src_nodata=numpy.nan,
        src_transform=fine_transform,
    )
    result = downscale_dset(
        dset=dset,
        epsg=4326,
        height=coarse_size,
        resampling=rasterio.enums.Resampling.average,
        transform=coarse_transform.to_gdal(),
        width=coarse_size,
    )

    assert numpy.isnan(result["var"].values[0, 0])
    numpy.testing.assert_array_equal(result["var"].values, expected)
    numpy.testing.assert_array_equal(result["doubled"].values, 2 * expected)


def test_downscale_dset_respects_each_variable_source_nodata() -> None:
    def get_source(nodata: float) -> xarray.DataArray:
        values = numpy.array(
            [
                [nodata, nodata, 1, 3],
                [nodata, nodata, 5, 7],
                [2, nodata, 10, 20],
                [4, 6, 30, 40],
            ],
            dtype=numpy.float32,
        )
        return (
            xarray.DataArray(values, dims=("y", "x"))
            .rio.write_crs(4326)
            .rio.write_transform(rasterio.transform.from_origin(0, 4, 1, 1))
            .rio.write_nodata(nodata)
        )

    result = downscale_dset(
        dset=xarray.Dataset(
            {
                "nan": get_source(nodata=numpy.nan),
                "sentinel": get_source(nodata=-9999.0),
            }
        ),
        epsg=4326,
        height=2,
        resampling=rasterio.enums.Resampling.average,
        transform=rasterio.transform.from_origin(0, 4, 2, 2).to_gdal(),
        width=2,
    )
    for name in ("nan", "sentinel"):
        numpy.testing.assert_allclose(
            result[name].values, [[numpy.nan, 4.0], [4.0, 25.0]], equal_nan=True
        )


def get_dissolved_names(
    records: list[tuple[str, str, float]], tmp_path: pathlib.Path
) -> dict[str, str]:
    """`convert_vector_to_flatgeobuf` over one box per (id, name, side length)."""
    import geopandas

    path_to_vector, path_to_flatgeobuf = (
        str(tmp_path / "in.gpkg"),
        str(tmp_path / "out.fgb"),
    )
    geopandas.GeoDataFrame(
        crs=4326,
        data={
            "ISO_A3": [iso for iso, _, _ in records],
            "NAM_0": [name for _, name, _ in records],
        },
        geometry=[shapely.box(0, 0, side, side) for _, _, side in records],
    ).to_file(path_to_vector, driver="GPKG")
    convert_vector_to_flatgeobuf(
        id_column_names=("ISO_A3",),
        name_column_names=("NAM_0",),
        path_to_flatgeobuf=path_to_flatgeobuf,
        path_to_vector=path_to_vector,
    )
    gdf = geopandas.read_file(path_to_flatgeobuf)
    return dict(zip(gdf["id"], gdf["name"], strict=True))


def test_convert_vector_to_flatgeobuf_names_a_country_after_its_largest_part(
    tmp_path: pathlib.Path,
) -> None:
    # `dissolve` keeps the first row of each group, and the admin-0 layer lists Spain's
    # exclaves before Spain.  Ordering by size is what stops the country taking an exclave's
    # name; neither the first row nor the modal name would.
    assert get_dissolved_names(
        records=[
            ("ESP", "Ceuta (Sp.)", 1.0),
            ("ESP", "Melilla (Sp.)", 1.0),
            ("ESP", "Spain", 9.0),
        ],
        tmp_path=tmp_path,
    ) == {"ESP": "Spain"}


@pytest.mark.parametrize(
    ("stored", "expected"),
    (
        # The admin-0 layer stores `Türkiye` as the UTF-8 encoding of `TÃ¼rkiye`, so the file
        # is valid UTF-8 and no `encoding=` on the read undoes it
        ("TÃ¼rkiye", "Türkiye"),
        ("CuraÃ§ao (Neth.)", "Curaçao (Neth.)"),
        # ... while a name that was never mangled must not survive the Latin-1 round trip
        ("Spain", "Spain"),
        ("Andalucía", "Andalucía"),
        ("日本", "日本"),
    ),
)
def test_convert_vector_to_flatgeobuf_repairs_only_mojibake(
    expected: str, stored: str, tmp_path: pathlib.Path
) -> None:
    assert get_dissolved_names(records=[("AAA", stored, 1.0)], tmp_path=tmp_path) == {
        "AAA": expected
    }


@pytest.mark.parametrize(
    ("southern_edge_degrees", "expected"),
    [
        # Expected values are pyproj.Geod(ellps="WGS84").polygon_area_perimeter of the cell
        pytest.param(0, 0.07693170049547832, id="glad-cell-at-the-equator"),
        pytest.param(60, 0.038854890504479406, id="glad-cell-at-60-degrees-north"),
    ],
)
def test_get_hectares_per_pixel(southern_edge_degrees: int, expected: float) -> None:
    spacing = 1 / 4000
    result = get_hectares_per_pixel(
        darray=xarray.DataArray(
            coords={
                "y": [
                    southern_edge_degrees + spacing * 3 / 2,
                    southern_edge_degrees + spacing / 2,
                ],
                "x": [spacing / 2, spacing * 3 / 2],
            },
            data=numpy.zeros(shape=(2, 2)),
            dims=("y", "x"),
        )
    )
    assert result.name == "ha"
    numpy.testing.assert_allclose(result.data[1], [expected, expected], rtol=1e-6)
