import numpy
import pytest

from jdluc.datasets.ipcc_climate_zones import NO_DATA, fill_nearest_zone


@pytest.mark.parametrize(
    ("cell", "expected"),
    (
        pytest.param((6, 6), 1, id="five-cells-east-is-filled"),
        pytest.param(
            (6, 16), 1, id="five-cells-west-across-the-antimeridian-is-filled"
        ),
        pytest.param((2, 4), 1, id="four-up-and-three-across-is-five-cells"),
        pytest.param((2, 5), NO_DATA, id="four-up-and-four-across-is-too-far"),
        pytest.param((6, 15), NO_DATA, id="six-cells-west-is-too-far"),
    ),
)
def test_fill_nearest_zone_reaches_cells_within_a_euclidean_distance(
    cell: tuple[int, int], expected: int
) -> None:
    zones = numpy.full((13, 20), NO_DATA, dtype=numpy.uint8)
    zones[6, 1] = 1
    filled = fill_nearest_zone(max_cells=5, no_data=NO_DATA, zones=zones)
    assert filled[cell] == expected


@pytest.mark.parametrize("seed", range(3))
def test_fill_nearest_zone_matches_a_search_over_every_zone(seed: int) -> None:
    rng = numpy.random.default_rng(seed)
    zones = numpy.where(
        rng.random((15, 24)) < 0.05, rng.integers(1, 4, (15, 24)), NO_DATA
    ).astype(numpy.uint8)
    filled = fill_nearest_zone(max_cells=5, no_data=NO_DATA, zones=zones)
    zone_rows, zone_columns = numpy.nonzero(zones != NO_DATA)
    for row, column in numpy.ndindex(zones.shape):
        column_offsets = numpy.abs(zone_columns - column)
        squared = (zone_rows - row) ** 2 + numpy.minimum(
            column_offsets, zones.shape[1] - column_offsets
        ) ** 2
        nearest = set(zones[zone_rows, zone_columns][squared == squared.min()])
        assert filled[row, column] in (nearest if squared.min() <= 25 else {NO_DATA})
