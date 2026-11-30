"""Roll up per-pixel emissions to per-(jurisdiction, commodity) totals.

Dispatches each ten-degree tile to a per-methodology workflow once per overlapping ISO
3166 country and sums the partials, since a jurisdiction may straddle a tile boundary:
  - STATISTICAL (default): downscales the per-pixel emissions to the MAPSPAM grid and
    attributes them across commodities by their shares of each cell's expansion.
  - JURISDICTIONAL_DIRECT: masks the per-pixel emissions to each crop's CDL codes.
  - JURISDICTIONAL_DIRECT_PROXY: downscales the per-pixel emissions to the CROPGRIDS grid, split
    by whether each pixel became cropland or pasture, and divides cropland's part among CROPGRIDS'
    crops by their 2020 crop-area shares and pasture's part among grazers.
All three clip to provincial (World Bank admin-1) polygons and sum commodity area, peatland
commodity area, peatland-occupation emissions, and total emissions. Returns a pandas.DataFrame
indexed by `INDEX_NAMES`, (admin_id, admin_level, assessment_year, commodity_name, methodology);
the per-(country, tile) sub-workflows are cached and `--concurrency` bounds how many tiles are in
flight at once.

The countries come from the positional ISO 3166 alpha-3 codes, or -- with `--backfill` --
from every country in the World Bank admin-0 layer.

Example invocations:
  uv run python jdluc/attribute.py --methodology-name STATISTICAL USA
  uv run python jdluc/attribute.py --assessment-year 2020 --assessment-year 2024 --methodology-name STATISTICAL --backfill
"""

import argparse
import collections.abc
import concurrent.futures
import enum
import logging

import pandas

from jdluc import (
    emit,
    jurisdictional_direct,
    jurisdictional_direct_proxy,
    statistical,
)
from jdluc.datasets import gpw_livestock, worldbank_jurisdictions

logger = logging.getLogger(__name__)


class Methodology(enum.IntEnum):
    JURISDICTIONAL_DIRECT = enum.auto()
    JURISDICTIONAL_DIRECT_PROXY = enum.auto()
    STATISTICAL = enum.auto()


INDEX_NAMES = (
    "admin_id",
    "admin_level",
    "assessment_year",
    "commodity_name",
    "methodology",
)


def merge_dfs(*dfs: pandas.DataFrame) -> pandas.DataFrame:
    combined = pandas.concat(list(dfs))
    jurisdiction_name = (
        combined["jurisdiction_name"].groupby(level=combined.index.names).first()
    )
    return (
        combined.select_dtypes("number")
        .groupby(level=combined.index.names)
        .sum()
        .assign(jurisdiction_name=jurisdiction_name)
    )


def workflow(
    assessment_year: int,
    commodity_names: tuple[str, ...],
    concurrency: int,
    iso_3166s: collections.abc.Iterable[str],
    methodology: Methodology,
) -> pandas.DataFrame:
    match methodology:
        case Methodology.JURISDICTIONAL_DIRECT:
            workflow_for_tile = jurisdictional_direct.workflow
        case Methodology.JURISDICTIONAL_DIRECT_PROXY:
            workflow_for_tile = jurisdictional_direct_proxy.workflow
        case Methodology.STATISTICAL:
            workflow_for_tile = statistical.workflow
        case _:
            raise ValueError(methodology)

    # NB: have each thread handle a tile, to avoid races in harmonize, emit, or downscale
    tile_id_to_iso_3166s: dict[str, list[str]] = collections.defaultdict(list)
    for iso_3166 in sorted(iso_3166s):
        for tile_id in sorted(
            worldbank_jurisdictions.get_ten_degree_tile_ids_for_admin_id(
                admin_id=iso_3166,
                admin_level=worldbank_jurisdictions.AdminLevel.NATIONAL,
            )
        ):
            tile_id_to_iso_3166s[tile_id].append(iso_3166)

    def workflow_for_tile_id(tile_id: str) -> list[pandas.DataFrame]:
        return [
            workflow_for_tile(
                assessment_year=assessment_year,
                commodity_names=commodity_names,
                iso_3166=iso_3166,
                tile_id=tile_id,
            )
            for iso_3166 in tile_id_to_iso_3166s[tile_id]
        ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(workflow_for_tile_id, tile_id=tile_id)
            for tile_id in sorted(tile_id_to_iso_3166s)
        ]
        dfs = [df for future in futures for df in future.result()]

    # NB: ensure empty jurisdictions aren't dropped
    all_jurisdiction_commodities = pandas.DataFrame.from_records(
        data=[
            {
                "admin_level": jurisdiction.level,
                "admin_id": jurisdiction.id,
                "commodity_name": commodity_name,
                "jurisdiction_name": jurisdiction.name,
            }
            for tile_id, iso_3166s_for_tile in sorted(tile_id_to_iso_3166s.items())
            for iso_3166 in iso_3166s_for_tile
            for jurisdiction in worldbank_jurisdictions.iter_jurisdiction_for_iso_3166_tile_id(
                admin_level=worldbank_jurisdictions.AdminLevel.PROVINCIAL,
                iso_3166=iso_3166,
                tile_id=tile_id,
            )
            for commodity_name in (
                *commodity_names,
                *(non_commodity.name for non_commodity in emit.NonCommodity),
            )
        ]
    ).set_index(keys=["admin_level", "admin_id", "commodity_name"])

    ret = (
        merge_dfs(all_jurisdiction_commodities, *dfs)
        .assign(assessment_year=assessment_year, methodology=methodology.name)
        .set_index(["assessment_year", "methodology"], append=True)
        .reorder_levels(list(INDEX_NAMES))
        .sort_index()
    )
    assert not ret.index.duplicated().any()
    return ret


def get_commodity_names(methodology: Methodology) -> tuple[str, ...]:
    match methodology:
        case Methodology.JURISDICTIONAL_DIRECT:
            return tuple(sorted(e.name for e in jurisdictional_direct.Crop))
        case Methodology.JURISDICTIONAL_DIRECT_PROXY:
            return tuple(
                sorted(
                    e.name
                    for e in (
                        *jurisdictional_direct_proxy.CROPS,
                        *gpw_livestock.Livestock,
                    )
                )
            )
        case Methodology.STATISTICAL:
            return tuple(
                sorted(e.name for e in (*statistical.Crop, *gpw_livestock.Livestock))
            )
        case _:
            raise ValueError(methodology)


DEFAULT_CONCURRENCY = 4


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
        nargs=argparse.ZERO_OR_MORE,
        type=worldbank_jurisdictions.iso_3166_str,
    )
    parser.add_argument(
        "--assessment-year",
        action="append",
        choices=emit.ASSESSMENT_YEARS,
        help=f"attribute this year; repeatable, {emit.DEFAULT_ASSESSMENT_YEAR:d} by default",
        type=int,
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="attribute every country in the World Bank admin-0 layer",
    )
    parser.add_argument("--concurrency", default=DEFAULT_CONCURRENCY, type=int)
    parser.add_argument("--display-results", action="store_true")
    parser.add_argument(
        "--methodology-name",
        choices=sorted(e.name for e in Methodology),
        default=Methodology.STATISTICAL.name,
    )
    args = parser.parse_args()
    assert bool(args.iso_3166s) ^ bool(args.backfill), (
        "pass either one-or-more iso_3166s or --backfill"
    )

    assessment_years = (
        tuple(args.assessment_year)
        if args.assessment_year
        else (emit.DEFAULT_ASSESSMENT_YEAR,)
    )
    methodology = Methodology[str(args.methodology_name)]
    df = pandas.concat(
        [
            workflow(
                assessment_year=assessment_year,
                commodity_names=get_commodity_names(methodology=methodology),
                concurrency=int(args.concurrency),
                iso_3166s=(
                    worldbank_jurisdictions.get_all_iso_3166s()
                    if args.backfill
                    else args.iso_3166s
                ),
                methodology=methodology,
            )
            for assessment_year in assessment_years
        ]
    )
    if args.display_results:
        print(df.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
