"""Read the pulled anchors into the frames `report` renders, and check them against each other.

The anchors are WRI's factors and yield factors, Orbae's export, CALUE's land-use emissions and
FAOSTAT's production. Our side is
a `trace` table, which `read_trace_table` reads from the parquet the command line names.

  Transforms only; `python -m validation` runs them and renders the result.
"""

import collections.abc
import csv
import dataclasses
import enum
import io
import json
import logging
import pathlib
import string
import zipfile
from xml.etree import ElementTree

import iso3166
import pandas

from jdluc import attribute, statistical, taxonomy, trace
from jdluc.datasets import faostat, ifpri_mapspam
from validation import pull, schema, targets

logger = logging.getLogger(__name__)

# The comparison year: FAOSTAT's harvested area for the deforestation share is read for it, unless
# `--year` names another.
#
# It is also the WRI *reporting* year to read, and that is a match of windows rather than a
# convention: a reporting year names where the LSRS 20-year window sits, so 2020 covers loss years
# 2001-2020, which is the span our own lookback covers. See WRI_REPORTING_YEARS.
REFERENCE_YEAR = 2020
# Below this a median is one or two countries and says more about them than about the crop.
MINIMUM_COUNTRIES = 5
# Below this two sources are not describing the same ordering, applied to the NATIONAL,
# cross-country agreement per crop that `get_anchor_shape_agreement` measures. Set well under WRI's
# +0.961 self-agreement across the same offset, so only a real method difference trips it.
#
# The provincial, within-country correlations `iter_orbae_wri_comparisons` yields are a different
# quantity and are deliberately NOT gated on this -- they are floored on MINIMUM_PROVINCES alone. A
# control measures movement, not agreement, so a weakly-agreeing pair still guards: USA soybean is
# frozen at +0.443 precisely so that a change in how much the two anchors disagree surfaces on every
# run.
MINIMUM_CROSS_COUNTRY_RANK_AGREEMENT = 0.5
# Below this a rank correlation says more about which provinces happen to be shared than about the two
# sources. BOL soybean has three and is deliberately left uncompared.
MINIMUM_PROVINCES = 5
# WRI's two file families use different MapSPAM taxonomies within one release: the emissions-factor
# files use Crop2005's 42 codes, the yield factors Crop2020's 46. Only two codes differ, ACOF and SMIL
# against COFF and MILL, and losing them loses every row for those crops, so `read_wri_yields` reads
# the yield files back onto the factor files' codes.
YIELD_TAXONOMY_YEAR = 2020
# WRI's five columns are one reporting-year series, not five estimates of one quantity. The reporting
# year names the position of the LSRS 20-year window, so 2024 covers loss years 2005-2024: each column
# drops the oldest loss year, adds a real new one, and reweights the rest by the linear discount --
# 9.75% for the reporting year itself, falling 0.5pt/yr to 0.25% nineteen years back. The denominator
# moves with it: SPAM 2020 production rescaled by the FAOSTAT national ratio for that year, and for
# 2024 by a random forest, FAOSTAT not having published 2024 when WRI built it.
#
# That the window slides over new loss data rather than re-discounting a fixed 2001-2020 series is
# measurable in the published files: re-discounting bounds LD_2024/LD_2020 at 31/39 = 0.795 for any
# non-negative series, and 62% of pairs exceed it, 864 of them rising monotonically. So the spread
# across the five is the price of leaving the reporting year unpinned, not evidence that WRI disagrees
# with itself -- and REFERENCE_YEAR selects a column rather than averaging them.
#
# The crop side does not move with the reporting year at all: allocation comes from crop-area
# expansion between SPAM snapshots, and the 2010-2020 snapshot allocates every loss year from 2011 to
# 2024. That is why all 42 crops appear in all five columns; see docs/validation.md.
WRI_REPORTING_YEARS = (2020, 2021, 2022, 2023, 2024)
# Where the ingested FAOSTAT parquet is kept once fetched. 1.3 MiB against the 33 MiB archive it
# replaces, and cached so the report keeps running offline after the first read.
FAOSTAT_CACHE = pull.CACHE / "faostat.parquet"
FAOSTAT_LIVESTOCK_CACHE = pull.CACHE / "faostat-livestock.parquet"
# How much of a revision or digest identifies an anchor in a `source_version`. Long enough not to
# collide, short enough that a stale-baseline message is readable.
SOURCE_VERSION_LENGTH = 12
# The one part of eligibility that cannot be computed from the pinned anchors: which countries
# intersect a GNW tile, which needs a spatial join against a 93 MiB GeoPackage. 229 ISO codes, so
# `tools/build-tiled-countries.py` commits this and `get_eligible` derives the rest here.
#
# The shortlist itself is deliberately NOT committed. Every other column in it -- WRI's
# deforestation emissions, FAOSTAT's
# production, WRI's provincial unit counts -- is already pinned by sha256 in sources.lock.json, and
# committing a second copy would break the rule the lock rests on: the lock is committed, the bytes are
# not. Recomputing all 925 pairs from those anchors takes about a tenth of a second, and it cannot go
# stale against the pin because it is read from whatever the pin currently names.
TILED_ISO_3166S = pull.DATA / "tiled_iso_3166s.json"
# E4. An emissions factor that cannot move a companywide number is not worth a target.
MINIMUM_PRODUCTION_KG = 100 * 1_000 * 1_000
# E3. Land area, a proxy for cropland weighting. Cropland weighting would need a `trace` table, and
# eligibility is computed from the anchors alone.
MINIMUM_AREA_COVERAGE = 0.5
# The FAOSTAT item, or `taxonomy`'s own code, of each crop the statistical leg models
STATISTICAL_CROP_TO_COMMODITY_ID = {
    crop: taxonomy.METHODOLOGY_TO_COMMODITY_NAME_TO_COMMODITY_ID[
        attribute.Methodology.STATISTICAL
    ][crop.name]
    for crop in statistical.Crop
}
# WRI keys its crops on MapSPAM codes, and every comparison here keys on the commodity ids `trace`
# writes: a FAOSTAT item, or `taxonomy`'s code for a group. This takes each WRI crop to its id: the
# statistical leg's crops through `taxonomy` -- arabica and robusta both to coffee, pearl and small
# millet both to millet, as FAOSTAT carries them -- and the three WRI publishes that the statistical
# leg does not model.
WRI_CROP_CODE_TO_COMMODITY_ID = {
    crop.value: commodity_id
    for crop, commodity_id in STATISTICAL_CROP_TO_COMMODITY_ID.items()
} | {
    ifpri_mapspam.CANONICAL_CROP_CLS.COCO.name: 661,
    ifpri_mapspam.CANONICAL_CROP_CLS.TEAS.name: 667,
    ifpri_mapspam.CANONICAL_CROP_CLS.TOBA.name: 826,
}
# WRI's groups of several FAOSTAT items, which have no one id and so are not compared
WRI_GROUP_CROP_CODES = frozenset(
    {
        ifpri_mapspam.CANONICAL_CROP_CLS.OCER.name,
        ifpri_mapspam.CANONICAL_CROP_CLS.OFIB.name,
        ifpri_mapspam.CANONICAL_CROP_CLS.ORTS.name,
        ifpri_mapspam.CANONICAL_CROP_CLS.REST.name,
        ifpri_mapspam.CANONICAL_CROP_CLS.TEMF.name,
        ifpri_mapspam.CANONICAL_CROP_CLS.TROF.name,
        ifpri_mapspam.CANONICAL_CROP_CLS.VEGE.name,
    }
)
assert (
    set(pull.WRI_CROP_CODES)
    == set(WRI_CROP_CODE_TO_COMMODITY_ID) | WRI_GROUP_CROP_CODES
)
WRI_COMMODITY_IDS = frozenset(WRI_CROP_CODE_TO_COMMODITY_ID.values())
# Each commodity WRI publishes as one crop, to that crop's code. Coffee and millet, which WRI
# publishes as two crops each, have no single factor file to read.
COMMODITY_ID_TO_WRI_CROP_CODE = {
    commodity_id: crop_code
    for crop_code, commodity_id in WRI_CROP_CODE_TO_COMMODITY_ID.items()
    if list(WRI_CROP_CODE_TO_COMMODITY_ID.values()).count(commodity_id) == 1
}
# Orbae's commodities, by its own spelling, to their commodity ids. Coffee is green coffee, as
# FAOSTAT's item is, and beef cattle the cattle meat `trace` prices the herd in, though Orbae's beef
# factor is per kg of live weight where ours is per kg of carcass: a level does not compare, a rank
# within a country does. Coconuts are the same: Orbae's are dehusked, FAOSTAT's in the shell. Only the
# proxy leg models almonds, apples and oranges, so only it is compared on them.
ORBAE_COMMODITY_TO_COMMODITY_ID = {
    "Almonds": 221,
    "Apples": 515,
    "Barley": 44,
    "Beef cattle": faostat.SPECIES_TO_MEAT_ITEM_CODE[faostat.Species.CATTLE],
    "Cocoa": 661,
    "Coconuts": 249,
    "Coffee": 656,
    "Corn": 56,
    "Cotton": 328,
    "Oats": 75,
    "Oranges": 490,
    "Palm": 254,
    "Peanuts": 242,
    "Potatoes": 116,
    "Rapeseed": 270,
    "Soy": 236,
    "Sugarcane": 156,
    "Sunflower": 267,
    "Wheat": 15,
}
# The commodities compared: every one WRI or Orbae anchors
COMPARED_COMMODITY_IDS = WRI_COMMODITY_IDS | frozenset(
    ORBAE_COMMODITY_TO_COMMODITY_ID.values()
)
# Woody perennials with no destination layer of their own; oil palm has Descals, and cocoa and coffee
# have FDaP, so none of the three is here. Forest cleared for one is identified and dated, but
# GACED30 recovers little of a young plantation and Global Pasture Watch none of it, so the carbon is
# reported in `dropped-emissions` rather than charged, while MapSPAM keeps the production in the
# denominator: the pipeline attributes close to zero to these crops. They stay eligible on purpose: a
# pair we would rank highly and cannot compute is the finding, not a filtering mistake.
PERENNIAL_COMMODITY_IDS = frozenset(
    {STATISTICAL_CROP_TO_COMMODITY_ID[statistical.Crop.COCONUT]}
)
# Three herbaceous perennials are deliberately absent, and they are the test of whether this list
# tracks the canopy rather than the word "perennial". Sugarcane is ratooned; banana and plantain are
# giant herbs with a pseudostem rather than wood. A cropland mask sees all three, so the pipeline
# should resolve them and they are not part of the detection gap.
for _herbaceous in (
    statistical.Crop.SUGARCANE,
    statistical.Crop.BANANA,
    statistical.Crop.PLANTAIN,
):
    assert STATISTICAL_CROP_TO_COMMODITY_ID[_herbaceous] not in PERENNIAL_COMMODITY_IDS
# docs/further_research.md headings. The register measures that document's entries rather than
# keeping a second list, so a slug here is a heading there, verbatim.
PERENNIAL_RESEARCH_SLUG = "Woody perennial crops resolve to no destination"


def read_wri_yields(grain_name: str) -> pandas.DataFrame:
    """WRI's yield per country and crop, as published.

    `yield_kg` is kg/ha and `yield_factor_kg` its reciprocal; only the former is read, since the
    reciprocal carries no information the comparison needs.

    The crop set is asserted rather than trusted, because this file is the only place a change in what
    WRI publishes would show up cheaply. It carries 46 crops against the factor files' 42 -- the
    Crop2020 taxonomy against Crop2005's -- and the difference has to be exactly the two renames plus
    `pull.WRI_CROPS_WITHOUT_FACTORS`. A release that gave rubber a factor, or dropped one we pull,
    would otherwise leave `WRI_CROP_CODES` quietly describing the wrong release: every count in the
    report would still reconcile, over a crop list no longer matching the anchor.
    """
    path = pull.get_pulled_path(remote=pull.get_wri_yield_remote(grain_name=grain_name))
    frame = pandas.read_csv(path)
    assert len(frame), f"{path} is empty"
    expected = {
        ifpri_mapspam.get_reported_crop_name(
            canonical_crop_name=crop_code, year=YIELD_TAXONOMY_YEAR
        )
        for crop_code in pull.WRI_CROP_CODES
    } | set(pull.WRI_CROPS_WITHOUT_FACTORS)
    published = set(frame["crop"])
    assert published == expected, (
        f"{path} carries a different crop set than {len(pull.WRI_CROP_CODES):d} factor families "
        f"plus {len(pull.WRI_CROPS_WITHOUT_FACTORS):d} factorless crops describe: "
        f"{sorted(published - expected)} unexpected, {sorted(expected - published)} missing. WRI has "
        f"changed what it publishes, so WRI_CROP_CODES and WRI_CROPS_WITHOUT_FACTORS need updating "
        f"against the new revision rather than this assertion relaxing"
    )
    renamed = frame.rename(
        columns={"GID_0": "iso_3166", "GID_1": "gadm_id", "crop": "crop_name"}
    )
    renamed["crop_name"] = renamed["crop_name"].replace(
        {
            ifpri_mapspam.get_reported_crop_name(
                canonical_crop_name=crop_code, year=YIELD_TAXONOMY_YEAR
            ): crop_code
            for crop_code in pull.WRI_CROP_CODES
        }
    )
    # gadm_id only exists at the provincial grain; callers select what they need.
    return renamed[
        [
            name
            for name in ("iso_3166", "gadm_id", "crop_name", "yield_kg")
            if name in renamed
        ]
    ]


def read_wri_national_emissions(gas_scope: str = "CO2") -> pandas.DataFrame:
    """WRI's national figures, long over its five reporting years.

    Wide-to-long because WRI publishes `{LD,production,EF}_{2020..2024}` as columns, `LD` being its
    name for linearly discounted deforestation emissions. All five are populated, and they are a
    reporting-year series rather than five estimates of one quantity: each column slides the LSRS
    20-year window forward a year over both the loss series and the production denominator.
    """
    frames = []
    for mapspam_code in pull.WRI_CROP_CODES:
        path = pull.get_pulled_path(
            remote=pull.get_wri_factor_remote(
                crop_code=mapspam_code,
                gas_scope=gas_scope,
                grain=pull.get_grain(grain_name="national"),
            )
        )
        wide = pandas.read_csv(path).rename(columns={"GID_0": "iso_3166"})
        for year in WRI_REPORTING_YEARS:
            frames.append(
                pandas.DataFrame(
                    {
                        "iso_3166": wide["iso_3166"],
                        "crop_name": mapspam_code,
                        "year": year,
                        "gas_scope": gas_scope,
                        "deforestation_tonnes": wide[f"LD_{year:d}"],
                        "production_tonnes": wide[f"production_{year:d}"],
                        "ef_kg_per_kg": wide[f"EF_{year:d}"],
                    }
                )
            )
    return pandas.concat(frames, ignore_index=True)


def get_anchor_stability(emissions: pandas.DataFrame) -> pandas.DataFrame:
    """How much WRI's factor moves across its five reporting years, per country and crop.

    This bounds what a comparison against WRI can resolve *while the reporting year is unpinned*. If
    WRI's 2020 and 2024 factors differ by more than a control's tolerance, then a control firing on
    that pair tells us nothing about our pipeline until the year is pinned -- the movement could be
    entirely the window sliding.

    It is not a measure of WRI's self-consistency, and must not be reported as one: the five columns
    are a series, so most of this spread is real temporal signal -- loss years entering and leaving
    the window, and a denominator rescaled to each year's production.

    Spread is max over min rather than a standard deviation: five points is too few for a moment, and
    the ratio is what compares against a tolerance expressed as a fraction.
    """
    usable = emissions[emissions["ef_kg_per_kg"] > 0]
    grouped = usable.groupby(["iso_3166", "crop_name"])["ef_kg_per_kg"]
    stability = grouped.agg(
        highest="max", lowest="min", median="median", reporting_years="size"
    )
    stability = stability[stability["reporting_years"] == len(WRI_REPORTING_YEARS)]
    stability["spread"] = stability["highest"] / stability["lowest"]
    return stability.sort_values("spread", ascending=False)


def get_stability_findings(
    stability: pandas.DataFrame, tolerance: float
) -> list[schema.Finding]:
    """One finding, sized by how much of the anchor outruns a control's tolerance across the years."""
    beyond = stability[stability["spread"] > 1.0 + tolerance]
    if not len(beyond):
        return []
    return [
        schema.Finding(
            affected_rows=len(beyond),
            confidence=schema.Confidence.HIGH,
            message=(
                f"{len(beyond):,d} of {len(stability):,d} (country, crop) pairs "
                f"({len(beyond) / len(stability):.0%}) have a WRI factor that moves more than the "
                f"{tolerance:.0%} control tolerance across its five reporting years; the median "
                f"spread is {stability['spread'].median():.2f}x and the upper decile "
                f"{stability['spread'].quantile(0.9):.2f}x. Most of that is the LSRS window sliding "
                "rather than anchor noise, so a control firing on such a pair cannot distinguish a "
                "pipeline change from a change of reporting year: the year has to be pinned with the "
                "baseline rather than left implicit"
            ),
            severity=schema.Severity.ADVISORY,
            slug="wri-reporting-year-sensitivity",
        )
    ]


def get_deforestation_share_findings(
    deforestation: pandas.DataFrame,
) -> list[schema.Finding]:
    """Pairs where WRI's deforestation-linked area exceeds the crop's whole harvested area.

    Internally inconsistent in WRI's own release rather than a disagreement with us: a crop cannot be
    grown on more land than it is harvested from. Advisory because it does not invalidate the pairs
    that are consistent, but a pair over 1.0 cannot anchor a share comparison.
    """
    over = deforestation[deforestation["deforestation_share"] > 1.0]
    if not len(over):
        return []
    return [
        schema.Finding(
            affected_iso_3166s=tuple(sorted(set(over["iso_3166"]))[:12]),
            affected_rows=len(over),
            confidence=schema.Confidence.MEDIUM,
            message=(
                f"{len(over):,d} of {len(deforestation):,d} (country, crop) pairs "
                f"({len(over) / len(deforestation):.1%}) give WRI more deforestation-linked area "
                f"than FAOSTAT reports harvested, up to {over['deforestation_share'].max():.1f}x. "
                "A crop cannot be grown on more land than it is harvested from, so these pairs "
                "cannot anchor a share comparison whichever side is wrong"
            ),
            severity=schema.Severity.ADVISORY,
            slug="wri-deforestation-area-exceeds-harvested-area",
        )
    ]


@dataclasses.dataclass(frozen=True)
class Candidate:
    """One eligible (country, crop) pair, with the figures a person needs to judge it."""

    iso_3166: str
    commodity_id: int
    commodity_name: str
    deforestation_tonnes: float
    production_kg: float
    is_perennial: bool
    is_decomposed_group_crop: bool
    provincial_units: int
    area_coverage: float


def read_wri_deforestation(wri_crop_codes: tuple[str, ...]) -> pandas.DataFrame:
    """WRI's deforestation-linked emissions for one compared crop, all countries, summed over the
    WRI crops it merges.

    The CO2 scope rather than CO2e: the two are the same product differing by about half a percent,
    and this figure is read to compare pairs against each other, not as a level.
    """
    frames = [
        pandas.read_csv(
            pull.get_pulled_path(
                remote=pull.get_wri_factor_remote(
                    crop_code=wri_crop_code,
                    gas_scope="CO2",
                    grain=pull.get_grain(grain_name="national"),
                )
            )
        )
        for wri_crop_code in wri_crop_codes
    ]
    return (
        pandas.concat(frames)
        .rename(
            columns={
                "GID_0": "iso_3166",
                f"LD_{REFERENCE_YEAR:d}": "deforestation_tonnes",
            }
        )
        .groupby("iso_3166")["deforestation_tonnes"]
        .sum()
        .reset_index()
    )


def get_provincial_unit_counts(wri_crop_codes: tuple[str, ...]) -> dict[str, int]:
    """How many GADM provinces WRI publishes a factor for, per country, over the WRI crops one
    compared crop merges. E3's first half.

    A country with no provincial row is not eligible at the provincial grain, which is the default
    grain, however large its national figure is.
    """
    frames = [
        pandas.read_csv(
            pull.get_pulled_path(
                remote=pull.get_wri_factor_remote(
                    crop_code=wri_crop_code,
                    gas_scope="CO2",
                    grain=pull.get_grain(grain_name="provincial"),
                )
            )
        )
        for wri_crop_code in wri_crop_codes
    ]
    counts = pandas.concat(frames).groupby("GID_0")["GID_1"].nunique()
    return {str(iso_3166): int(units) for iso_3166, units in counts.items()}


def iter_candidates(
    area_coverage: dict[str, float],
    commodity_id_to_name: dict[int, str],
    production_by_pair: pandas.DataFrame,
    tiled_iso_3166s: set[str],
) -> collections.abc.Iterator[Candidate]:
    """Every pair passing E1 through E4, with its figures attached.

    The filters are applied in E1-to-E4 order, so a rejection is attributable to exactly one of them.
    A pair is a country and a commodity id, so WRI's two coffees and two millets are each one pair,
    as FAOSTAT's production is.
    """
    production = production_by_pair.set_index(["iso_3166", "commodity_id"])[
        "production_kg"
    ]
    for commodity_id in sorted(WRI_COMMODITY_IDS):
        wri_crop_codes = tuple(
            crop_code
            for crop_code, wri_commodity_id in WRI_CROP_CODE_TO_COMMODITY_ID.items()
            if wri_commodity_id == commodity_id
        )
        national = read_wri_deforestation(wri_crop_codes=wri_crop_codes)
        provincial_units = get_provincial_unit_counts(wri_crop_codes=wri_crop_codes)
        for row in national.to_dict("records"):
            iso_3166 = str(row["iso_3166"])
            if iso_3166 not in tiled_iso_3166s:  # E1
                continue
            units = provincial_units.get(iso_3166, 0)
            if (
                not units or area_coverage.get(iso_3166, 0.0) < MINIMUM_AREA_COVERAGE
            ):  # E3
                continue
            production_kg = float(production.get((iso_3166, commodity_id), 0.0))
            if production_kg < MINIMUM_PRODUCTION_KG:  # E4
                continue
            yield Candidate(
                area_coverage=area_coverage.get(iso_3166, 0.0),
                commodity_id=commodity_id,
                commodity_name=commodity_id_to_name[commodity_id],
                deforestation_tonnes=float(row["deforestation_tonnes"]),
                is_decomposed_group_crop=any(
                    crop_code in ifpri_mapspam.CONSTITUENT_TO_GROUP_NAME
                    for crop_code in wri_crop_codes
                ),
                is_perennial=commodity_id in PERENNIAL_COMMODITY_IDS,
                iso_3166=iso_3166,
                production_kg=production_kg,
                provincial_units=units,
            )


def get_eligible(commodity_id_to_name: dict[int, str]) -> pandas.DataFrame:
    """The eligible shortlist, derived from the pinned anchors on every run.

    Derived rather than committed. Every figure here already exists in an anchor the lock pins by
    sha256, so a committed copy would be a second, un-pinned record of the same numbers -- and one
    that goes stale silently the moment the WRI pin moves. Reading it from the pin instead costs
    about a tenth of a second and cannot disagree with what it was derived from.

    The single input that is not derivable this way is `tiled_iso_3166s`, which needs a spatial join
    against a GeoPackage; that is committed, and `tools/build-tiled-countries.py` regenerates it.
    """
    tiled = set(json.loads(TILED_ISO_3166S.read_text())["tiled_iso_3166s"])
    assert tiled, f"{TILED_ISO_3166S} names no countries, so every pair would fail E1"
    key_map = json.loads((pull.DATA / "gadm_to_world_bank_admin_1.json").read_text())
    production = read_faostat_production()
    candidates = tuple(
        iter_candidates(
            area_coverage=key_map["area_coverage"],
            commodity_id_to_name=commodity_id_to_name,
            production_by_pair=production[production["year"] == REFERENCE_YEAR][
                ["iso_3166", "commodity_id", "production_kg"]
            ],
            tiled_iso_3166s=tiled,
        )
    )
    assert candidates, (
        "no pair passed E1-E4, which would mean a filter is mis-specified"
    )
    frame = pandas.DataFrame.from_records(
        [dataclasses.asdict(candidate) for candidate in candidates]
    )
    counted = targets.read_document()["provenance"]["eligible_pairs"]
    assert len(frame) == counted, (
        f"{len(frame):,d} pairs are eligible but {targets.TARGETS} was chosen against "
        f"{counted:,d}; the target set was picked from a different shortlist than this one, so "
        "re-derive it before reading either"
    )
    # Sorted on the anchor's own figure, the one quantity here that is neither ours nor a judgement.
    # Ordering is for reading; the choosing happens in targets.json.
    return frame.sort_values("deforestation_tonnes", ascending=False).reset_index(
        drop=True
    )


def get_perennial_findings(eligible: pandas.DataFrame) -> list[schema.Finding]:
    """What it means that some of the largest eligible pairs are crops the pipeline cannot see.

    Sized from the anchors alone, so it needs no `trace` table: these pairs carry WRI's own deforestation
    attribution while no destination layer resolves what replaced the forest. This survived dropping
    the scorer unchanged, which is the clearest evidence the ranking was never what produced it.

    Nothing here quotes how far the legs land from the anchor. That is read from a `trace` table and
    moves with the emissions model, so it belongs in the comparisons table rather than frozen into
    a finding computed from the anchors alone.

    BLOCKING rather than advisory. For these pairs the pipeline is not disagreeing with an anchor, it
    is structurally unable to produce a comparable number at all.
    """
    perennial = eligible[eligible["is_perennial"]]
    if not len(perennial):
        return []
    at_stake = float(perennial["deforestation_tonnes"].sum())
    largest = perennial.nlargest(1, "deforestation_tonnes").to_dict("records")[0]
    return [
        schema.Finding(
            affected_iso_3166s=tuple(sorted(set(perennial["iso_3166"]))),
            affected_rows=len(perennial),
            confidence=schema.Confidence.HIGH,
            magnitude_tonnes=at_stake,
            message=(
                f"{len(perennial):d} eligible pairs are woody perennials, carrying "
                f"{at_stake / schema.TONNES_PER_MEGATONNE:,.0f} Mt of WRI-attributed deforestation "
                f"between them and led by {largest['iso_3166']!s} {largest['commodity_name']!s} at "
                f"{float(largest['deforestation_tonnes']) / schema.TONNES_PER_MEGATONNE:,.0f} Mt. "
                "None has a destination layer of its own, as oil palm, cocoa and coffee do, so "
                "their clearance is reported as dropped rather than charged while MapSPAM keeps "
                "their production in the denominator"
            ),
            severity=schema.Severity.BLOCKING,
            slug=PERENNIAL_RESEARCH_SLUG,
        ),
    ]


def get_target_anchor_consistency_findings(
    commodity_id_to_name: dict[int, str], deforestation: pandas.DataFrame
) -> list[schema.Finding]:
    """Targets whose own WRI row gives more deforested area than the crop is harvested on.

    Keyed on the target set rather than on the comparisons, which is the whole point. Orbae reaches
    50 pairs and neither affected target is among them, so this check hung off the comparison frame
    would find nothing and its silence would read as agreement -- the failure mode `render_coverage`
    exists to prevent everywhere else.

    `get_deforestation_share_findings` counts the same contradiction across WRI's whole release.
    That count is what decides whether the anchor is broadly usable; this names the rows we chose to
    stand on, and says which of them carries a control. 71 pairs out of 2,349 reads as a rounding
    error right up until one of them is the only armed guard on its row.
    """
    shares = {
        (row["iso_3166"], row["commodity_id"]): row["deforestation_share"]
        for row in deforestation.to_dict("records")
    }
    armed = {control.target.slug for control in targets.iter_controls()}
    findings = []
    for target in targets.iter_targets():
        share = shares.get((target.iso_3166, target.commodity_id))
        if share is None or share <= 1.0:
            continue
        findings.append(
            schema.Finding(
                # The same slug as the release-wide count: one mechanism, so the register groups
                # them rather than ranking the same thing twice.
                affected_iso_3166s=(target.iso_3166,),
                affected_rows=1,
                confidence=schema.Confidence.MEDIUM,
                message=(
                    f"{target.slug:s} ({commodity_id_to_name[target.commodity_id]:s}) stands on a "
                    "WRI row that contradicts itself, giving "
                    f"{float(share):.3f}x more deforestation-linked area than FAOSTAT reports "
                    f"harvested for the crop"
                    + (
                        ", and it carries a control"
                        if target.slug in armed
                        else f", though it is only `{target.basis:s}` and arms nothing"
                    )
                    + ". A crop cannot be grown on more land than it is harvested from, so a "
                    "disagreement on this pair is the anchor's before it is ours"
                ),
                severity=schema.Severity.ADVISORY,
                slug="wri-deforestation-area-exceeds-harvested-area",
            )
        )
    return findings


def get_anchor_shape_agreement() -> pandas.DataFrame:
    """Per crop, whether Orbae and WRI agree on which countries have the highest factor.

    Rank rather than ratio, because most Orbae rows are three or four years from WRI's 2020. That
    offset is affordable for rank and not for level: WRI's own provincial rank holds at +0.961 from
    2020 to 2023 while its national level moves 1.25x at the median, so a rank disagreement here is
    method rather than vintage.

    National grain only. Both sources key countries on ISO 3166, so this needs no key map, where a
    provincial comparison would need a third fuzzy-matched artifact.
    """
    national = read_orbae()
    national = national[national["admin_level"] == schema.NATIONAL]
    rows = []
    for commodity_id, crop_name in COMMODITY_ID_TO_WRI_CROP_CODE.items():
        group = national[national["commodity_id"] == commodity_id]
        wri = read_wri_national_emissions()
        wri = wri[(wri["crop_name"] == crop_name) & (wri["year"] == REFERENCE_YEAR)]
        merged = group[["iso_3166", "ef_kg_per_kg"]].merge(
            wri[wri["ef_kg_per_kg"] > 0][["iso_3166", "ef_kg_per_kg"]],
            on="iso_3166",
            suffixes=("_orbae", "_wri"),
        )
        if len(merged) < MINIMUM_COUNTRIES:
            continue
        rows.append(
            {
                "crop_name": crop_name,
                "countries": len(merged),
                "rank_correlation": merged["ef_kg_per_kg_orbae"]
                .rank()
                .corr(merged["ef_kg_per_kg_wri"].rank()),
                "median_level_ratio": (
                    merged["ef_kg_per_kg_orbae"] / merged["ef_kg_per_kg_wri"]
                ).median(),
            }
        )
    return pandas.DataFrame(rows).sort_values("rank_correlation")


def get_anchor_disagreement_findings(
    agreement: pandas.DataFrame,
) -> list[schema.Finding]:
    """Crops where the two external anchors disagree with each other more than usefully.

    This is an anchor-quality row, not a pipeline gap: it says the two sources cannot corroborate each
    other for these crops, so neither can be treated as independent confirmation of the other. It is
    measurable from the anchors alone, which is why it is seeded rather than waiting.
    """
    weak = agreement[
        agreement["rank_correlation"] < MINIMUM_CROSS_COUNTRY_RANK_AGREEMENT
    ]
    if not len(weak):
        return []
    named = ", ".join(
        f"{row['crop_name']!s} {float(row['rank_correlation']):+.2f} over "
        f"{int(row['countries']):d} countries"
        for row in weak.to_dict("records")
    )
    return [
        schema.Finding(
            affected_rows=int(weak["countries"].sum()),
            confidence=schema.Confidence.MEDIUM,
            message=(
                f"Orbae and WRI barely agree on which countries carry the highest factor for "
                f"{len(weak):d} of {len(agreement):d} shared crops: {named:s}. WRI's own provincial "
                "rank holds at +0.961 across three years of its own, so this is method rather than "
                "vintage. For these crops the two anchors cannot corroborate each other, so an "
                "agreement with either is not independent confirmation, and the Orbae control "
                "measures are rank controls rather than level ones, and `ORBAE_OVER_WRI` is where "
                "this disagreement gets measured on every run"
            ),
            severity=schema.Severity.ADVISORY,
            slug="external-anchors-disagree-on-shape",
        )
    ]


def get_orbae_admin_ids() -> dict[tuple[str, str], str]:
    """(iso_3166, Orbae province name) to the World Bank `admin_id` a `trace` table is keyed on.

    Orbae's provincial ids are opaque strings, so its provinces reach anything else by name through a
    committed, reviewed map -- a strict lookup, with no matching at runtime.
    """
    matched = json.loads((pull.DATA / "orbae_to_world_bank_admin_1.json").read_text())[
        "matched"
    ]
    return {
        (key.split(":", 1)[0], key.split(":", 1)[1]): admin_id
        for key, admin_id in matched.items()
    }


def get_orbae_gadm_ids() -> dict[tuple[str, str], str]:
    """The same provinces carried one hop further, to GADM `GID_1`, for joining against WRI.

    WRI keys on GADM where our own rows never do, so this is the World Bank map above composed with
    the GADM one. A province the second map cannot reach is dropped rather than guessed at; the map's
    own `unmatched` block records which, so the gap is a number and not a surprise.
    """
    keys = json.loads((pull.DATA / "gadm_to_world_bank_admin_1.json").read_text())[
        "matched"
    ]
    world_bank_to_gadm = {
        world_bank_id: gadm_id for gadm_id, world_bank_id in keys.items()
    }
    return {
        key: world_bank_to_gadm[admin_id]
        for key, admin_id in get_orbae_admin_ids().items()
        if admin_id in world_bank_to_gadm
    }


def iter_orbae_wri_comparisons(
    minimum_provinces: int = MINIMUM_PROVINCES,
) -> collections.abc.Iterator[dict[str, object]]:
    """Orbae against WRI, one row per (country, crop), as a provincial rank correlation.

    The only comparison with no term of ours, because both sides are external. Rank rather than
    ratio: most Orbae rows are three or four years from WRI's 2020, and from 2020 to 2023 WRI's own
    provincial level moves 1.36x at the median while its provincial rank holds at +0.961.

    FOREST pool throughout, since WRI is forest-only -- comparing its factor against Orbae's total
    would be the category mismatch that makes the URY 35x and CAN 109x rows meaningless.
    """
    gadm_ids = get_orbae_gadm_ids()
    provincial = read_orbae()
    provincial = provincial[provincial["admin_level"] == schema.PROVINCIAL]
    for commodity_id, crop_code in COMMODITY_ID_TO_WRI_CROP_CODE.items():
        for iso_3166, group in provincial[
            provincial["commodity_id"] == commodity_id
        ].groupby("iso_3166"):
            # A province with no committed key is dropped here rather than joined loosely; the map's
            # own `unmatched` block records which, so the gap is a number and not a surprise.
            resolved = pandas.Series(
                [
                    gadm_ids.get((str(iso_3166), name))
                    for name in group["jurisdiction_name"]
                ],
                dtype="object",
                index=group.index,
            )
            left = group.assign(gadm_id=resolved)
            left = left[resolved.notna() & (left["forest_kg_per_kg"] > 0)]
            path = pull.get_pulled_path(
                remote=pull.get_wri_factor_remote(
                    crop_code=crop_code,
                    gas_scope="CO2",
                    grain=pull.get_grain(grain_name="provincial"),
                )
            )
            wri = pandas.read_csv(path).rename(columns={"GID_1": "gadm_id"})
            merged = left[["gadm_id", "forest_kg_per_kg"]].merge(
                wri[wri[f"EF_{REFERENCE_YEAR:d}"] > 0][
                    ["gadm_id", f"EF_{REFERENCE_YEAR:d}"]
                ],
                on="gadm_id",
            )
            if len(merged) >= minimum_provinces:
                yield {
                    "iso_3166": str(iso_3166),
                    "commodity_id": commodity_id,
                    "emission_pool": schema.EmissionPool.FOREST,
                    "measure": targets.Measure.ORBAE_OVER_WRI,
                    "statistic": schema.Statistic.RANK_CORRELATION,
                    "ratio": float(
                        merged["forest_kg_per_kg"]
                        .rank()
                        .corr(merged[f"EF_{REFERENCE_YEAR:d}"].rank())
                    ),
                    "provinces": len(merged),
                    "comparability": schema.Comparability.PATTERN_ONLY,
                    "aggregation": schema.Aggregation.AS_PUBLISHED,
                    "coverage_fraction": len(merged) / len(group),
                    # Both sides external, so no term of ours is in it; MEDIUM rather than HIGH because rank
                    # is a weaker claim than level and Orbae is a supplied file rather than a pinned pull.
                    "confidence": schema.Confidence.MEDIUM,
                    "worst_tier": schema.SourceTier.SUPPLIED,
                }


def get_orbae_export_version() -> str:
    """The digest of the export the Orbae figures came from, read from the committed lock.

    The bytes rather than the filename: Orbae is `SUPPLIED`, so a new export can arrive under the
    same name, and the digest is the only thing tying a frozen baseline to the data it was set
    against.
    """
    recorded = pull.read_lock().get("orbae", {}).get(ORBAE_EXPORT.name, {})
    digest = recorded.get("sha256")
    assert digest, (
        f"{ORBAE_EXPORT.name} has no digest in {pull.LOCK}; run `--stage pull` to pin it. The "
        "frozen Orbae baselines are identified by these bytes, so a comparison against an "
        "unpinned export cannot say which release it agreed with"
    )
    return str(digest)[:SOURCE_VERSION_LENGTH]


def get_anchor_versions(measure: targets.Measure) -> dict[str, str]:
    """The identity of every external anchor a measure divides, keyed by `schema.Source` name.

    Our own legs are absent rather than null, since the `trace` table identifies them. That
    makes ORBAE_OVER_WRI the case this exists for: it has no term of ours, so these versions are its
    whole identity, and a change in them is the only thing that can move it.
    """
    versions = {}
    for source in (measure.numerator, measure.denominator):
        match source:
            case schema.Source.WRI:
                versions[source.name] = pull.WRI_REVISION[:SOURCE_VERSION_LENGTH]
            case schema.Source.ORBAE:
                versions[source.name] = get_orbae_export_version()
            case schema.Source.SLUC | schema.Source.JDLUC | schema.Source.JDLUC_PROXY:
                continue
            case _:
                raise NotImplementedError(
                    f"{measure.name:s} divides {source.name:s}, which records no version here; "
                    "add one before a control can be frozen against it"
                )
    return versions


def read_trace_table(path: pathlib.Path) -> pandas.DataFrame:
    """A `trace` table's rows, every leg and assessment year it holds.

    A release table, or a branch's `trace` runs merged into one parquet. One table from one run
    cannot mix code versions, so nothing here checks for that. Most comparisons below take only
    `schema.ASSESSMENT_YEAR`'s rows, since they pivot and sum over the other levels and would add
    years together; the Orbae ones take every year, to meet each Orbae row at the nearest of ours.
    """
    table = pandas.read_parquet(path)
    assert table.index.names == list(schema.CANONICAL_KEY), (
        f"{path} is indexed by {table.index.names}, not {schema.CANONICAL_KEY}"
    )
    assert schema.ASSESSMENT_YEAR in set(
        table.index.get_level_values("assessment_year")
    ), f"{path} holds no rows for {schema.ASSESSMENT_YEAR:d}"
    return table


def get_compared_rows(frame: pandas.DataFrame) -> pandas.DataFrame:
    """Only the rows of the commodities compared, by `commodity_id`.

    Some rows have no anchor: the dropped, unattributed and pasture rows (see `emit.NonCommodity`),
    the proxy leg's fodder crops, and every crop neither WRI nor Orbae publishes. This is the one
    place that is said -- stated as what is kept rather than what is removed, so a row added later
    is excluded by default rather than by being remembered here.
    """
    return frame[frame["commodity_id"].isin(COMPARED_COMMODITY_IDS)]


def iter_sluc_jdluc_comparisons(
    table: pandas.DataFrame,
) -> collections.abc.Iterator[dict[str, object]]:
    """The statistical and direct legs' factors against each other, nationally, per crop both model.

    With no external anchor in it, a disagreement proves one of our own legs wrong rather than
    raising a question about a yardstick. It is a filter on `methodology` within one table rather
    than a join between two, which is what `trace.CANONICAL_KEY` carrying `methodology` buys.

    The published emissions factor is the quantity compared, because that is what a control on this
    pair guards. It is not a pure emissions ratio: the legs use different production denominators --
    NASS for jdLUC, MapSPAM for sLUC -- so a movement here is either leg's numerator or either leg's
    denominator. Localizing it further would need the two legs' production compared directly, which
    nothing here does.
    """
    national = get_compared_rows(
        frame=table[
            table.index.get_level_values("admin_level") == schema.NATIONAL
        ].reset_index()
    )
    by_methodology = national.pivot_table(
        columns="methodology",
        index=["admin_id", "commodity_id"],
        values="emissions_factor_kgco2e_per_kg",
    )
    # NB: the jurisdictional-direct leg is US-only, so a table of countries it does not cover has
    # no column for it at all. A head-to-head needs both legs, and holding only one is
    # not a disagreement about anything -- there is simply nothing here to compare.
    if not {schema.STATISTICAL, schema.JURISDICTIONAL_DIRECT}.issubset(
        by_methodology.columns
    ):
        return
    # Pastureland needs no filtering here: jdLUC emits no such row, so requiring both legs drops it
    both = by_methodology.dropna(
        subset=[schema.STATISTICAL, schema.JURISDICTIONAL_DIRECT]
    ).reset_index()
    for row in both.to_dict("records"):
        jdluc = float(row[schema.JURISDICTIONAL_DIRECT])
        if jdluc <= 0:
            # A zero denominator is not a disagreement, it is a leg with nothing to say here.
            # jdLUC carries a NASS yield for every crop it models, so what reaches this is an
            # admin unit where NASS suppressed or never surveyed one, leaving hectares and
            # emissions with no production behind them.
            continue
        yield {
            "iso_3166": str(row["admin_id"]),
            "commodity_id": int(row["commodity_id"]),
            "emission_pool": schema.EmissionPool.TOTAL,
            "measure": targets.Measure.SLUC_OVER_JDLUC,
            "statistic": schema.Statistic.RATIO,
            "ratio": float(row[schema.STATISTICAL]) / jdluc,
            "comparability": schema.Comparability.LEVEL,
            "aggregation": schema.Aggregation.AS_PUBLISHED,
            "coverage_fraction": 1.0,
            # Both sides are ours, measured from ingested rasters, and the comparison carries a level
            # rather than a shape -- the strongest evidence in the design.
            "confidence": schema.Confidence.HIGH,
            "worst_tier": schema.SourceTier.MEASURED,
        }


def get_emissions_by_methodology(
    admin_level: str, table: pandas.DataFrame
) -> pandas.DataFrame:
    """Each crop row's emissions in tonnes, one column per leg. A leg the table does not hold gets
    a column of NaN, so a pair including it compares nothing rather than failing.
    """
    rows = get_compared_rows(
        frame=table[
            table.index.get_level_values("admin_level") == admin_level
        ].reset_index()
    )
    return rows.pivot_table(
        aggfunc="sum",
        columns="methodology",
        index=["admin_id", "commodity_id"],
        values="emissions_mt",
    ).reindex(
        columns=[
            schema.JURISDICTIONAL_DIRECT,
            schema.JURISDICTIONAL_DIRECT_PROXY,
            schema.STATISTICAL,
        ]
    )


def iter_leg_emissions_comparisons(
    table: pandas.DataFrame,
) -> collections.abc.Iterator[dict[str, object]]:
    """Each pair of legs against each other in tonnes, nationally, per crop both model.

    Tonnes leave production out, so a disagreement here is in how a leg splits a country's
    emissions among its crops. A crop the denominator leg gives nothing is left out.
    """
    national = get_emissions_by_methodology(admin_level=schema.NATIONAL, table=table)
    for numerator, denominator, measure in (
        (
            schema.STATISTICAL,
            schema.JURISDICTIONAL_DIRECT,
            targets.Measure.SLUC_OVER_JDLUC_EMISSIONS,
        ),
        (
            schema.JURISDICTIONAL_DIRECT_PROXY,
            schema.STATISTICAL,
            targets.Measure.JDLUC_PROXY_OVER_SLUC_EMISSIONS,
        ),
        (
            schema.JURISDICTIONAL_DIRECT,
            schema.JURISDICTIONAL_DIRECT_PROXY,
            targets.Measure.JDLUC_OVER_JDLUC_PROXY_EMISSIONS,
        ),
    ):
        both = national[[numerator, denominator]].dropna()
        both = both[both[denominator] > 0].reset_index()
        for row in both.to_dict("records"):
            yield {
                "iso_3166": str(row["admin_id"]),
                "commodity_id": int(row["commodity_id"]),
                "emission_pool": schema.EmissionPool.TOTAL,
                "measure": measure,
                "statistic": schema.Statistic.RATIO,
                "ratio": float(row[numerator]) / float(row[denominator]),
                "provinces": 0,
                "comparability": schema.Comparability.LEVEL,
                "aggregation": schema.Aggregation.AS_PUBLISHED,
                "coverage_fraction": 1.0,
                "confidence": schema.Confidence.HIGH,
                "worst_tier": schema.SourceTier.MEASURED,
            }


def iter_leg_province_comparisons(
    table: pandas.DataFrame,
) -> collections.abc.Iterator[dict[str, object]]:
    """The direct leg against each of the other two, ranking the US states by emissions per crop.

    The direct leg places crops by CDL pixels, so it is the reference for where within a country
    the emissions sit. A state either leg gives nothing is left out.
    """
    provincial = get_emissions_by_methodology(
        admin_level=schema.PROVINCIAL, table=table
    )
    provincial["iso_3166"] = provincial.index.get_level_values("admin_id").str[:3]
    for numerator, denominator, measure in (
        (
            schema.STATISTICAL,
            schema.JURISDICTIONAL_DIRECT,
            targets.Measure.SLUC_OVER_JDLUC_EMISSIONS,
        ),
        (
            schema.JURISDICTIONAL_DIRECT,
            schema.JURISDICTIONAL_DIRECT_PROXY,
            targets.Measure.JDLUC_OVER_JDLUC_PROXY_EMISSIONS,
        ),
    ):
        either = provincial[(provincial[numerator] > 0) | (provincial[denominator] > 0)]
        both = either[(either[numerator] > 0) & (either[denominator] > 0)]
        available = (
            either.groupby(["iso_3166", either.index.get_level_values("commodity_id")])
            .size()
            .to_dict()
        )
        groups = [
            (iso_3166, commodity_id, group)
            for (iso_3166, commodity_id), group in both.groupby(
                ["iso_3166", both.index.get_level_values("commodity_id")]
            )
            if len(group) >= MINIMUM_PROVINCES
        ]
        for iso_3166, commodity_id, group in groups:
            yield {
                "iso_3166": str(iso_3166),
                "commodity_id": commodity_id,
                "emission_pool": schema.EmissionPool.TOTAL,
                "measure": measure,
                "statistic": schema.Statistic.RANK_CORRELATION,
                "ratio": float(group[numerator].rank().corr(group[denominator].rank())),
                "provinces": len(group),
                "comparability": schema.Comparability.PATTERN_ONLY,
                "aggregation": schema.Aggregation.AS_PUBLISHED,
                "coverage_fraction": len(group) / available[(iso_3166, commodity_id)],
                "confidence": schema.Confidence.MEDIUM,
                "worst_tier": schema.SourceTier.MEASURED,
            }


def iter_trace_wri_comparisons(
    table: pandas.DataFrame,
) -> collections.abc.Iterator[dict[str, object]]:
    """The statistical and proxy legs' forest emissions against WRI's published deforestation
    emissions, tonnes against tonnes.

    The direct leg is left out: it is US-only, and WRI's US crops sit in its national rows, which
    the statistical and proxy legs already compare.

    Nationally, with no yield, area or production term on either side. A provincial rollup is ruled
    out by arithmetic rather than by preference. WRI's provincial
    factor is a ratio over deforestation-linked production while its yield factor is a
    whole-jurisdiction yield, so the intensity built from the two is emissions over WRI's
    deforestation-linked *area* rather than over the crop's:

        intensity x area == (LD / production_defor) x (production_total / area_total) x area
                         == LD / deforestation_share

    Carrying that on our crop area therefore compares against WRI's own figure multiplied by
    1 / deforestation_share -- 6.55x at the median, 1.02x for CIV COCO but 18.96x for USA MAIZ -- and
    the factor does not cancel in the ratio, because our denominator is all of our production where
    WRI's is the deforested part. A control tolerance frozen on that would be frozen mostly on the
    share. `LD` carries no such basis: it is published in tonnes, and our forest total is the same
    quantity in the same units.

    **The cost is the provincial grain, and WRI's release cannot avoid it.** Provincially it publishes
    a factor and no production, so no provincial `LD` can be recovered -- the intensity was the only
    route to one, and the intensity is what carries the share. The provincial factors keep the one job
    where that does not bite: `iter_orbae_wri_comparisons`, which is anchor against anchor, so the
    share sits on both sides of the ratio and cancels.

    CO2e on both sides, which the national grain is what buys: WRI publishes CO2e nationally and CO2
    only provincially, so only a national comparison matches our own CO2e.

    FOREST throughout, because WRI is forest-only. Against our total this would be the category
    mismatch that makes a grassland-dominated country read as a 35x disagreement.
    """
    wri = read_wri_national_emissions(gas_scope="CO2e")
    wri = wri[
        (wri["year"] == REFERENCE_YEAR)
        & (wri["deforestation_tonnes"] > 0)
        & wri["crop_name"].isin(WRI_CROP_CODE_TO_COMMODITY_ID)
    ]
    # Tonnes add, so WRI's two coffees and two millets sum to the one FAOSTAT item each that our
    # rows carry
    deforestation = (
        wri.assign(
            commodity_id=[
                WRI_CROP_CODE_TO_COMMODITY_ID[crop_code]
                for crop_code in wri["crop_name"]
            ]
        )
        .groupby(["iso_3166", "commodity_id"])["deforestation_tonnes"]
        .sum()
        .reset_index()
    )
    levels = table.index.get_level_values
    national = get_compared_rows(
        frame=table[levels("admin_level") == schema.NATIONAL].reset_index()
    )
    # A leg with no production of a crop in a country attributes nothing to it, and the ratio is a
    # hard zero. That is an absence rather than a disagreement, and would drag any statistic over
    # these rows. A zero ratio where production *is* present stays: attributing nothing to a crop we
    # grow is a finding.
    compared = national[national["production_kg"] > 0].merge(
        deforestation,
        left_on=["admin_id", "commodity_id"],
        right_on=["iso_3166", "commodity_id"],
    )
    for methodology, measure in (
        (schema.STATISTICAL, targets.Measure.SLUC_OVER_WRI),
        (schema.JURISDICTIONAL_DIRECT_PROXY, targets.Measure.JDLUC_PROXY_OVER_WRI),
    ):
        for row in (
            compared[compared["methodology"] == methodology]
            .sort_values(["admin_id", "commodity_id"])
            .to_dict("records")
        ):
            yield {
                "iso_3166": row["admin_id"],
                "commodity_id": int(row["commodity_id"]),
                "emission_pool": schema.EmissionPool.FOREST,
                "measure": measure,
                "statistic": schema.Statistic.RATIO,
                "ratio": float(row["forest_emissions_mt"])
                / float(row["deforestation_tonnes"]),
                # Nothing is joined provincially, so nothing can be dropped: both sides are the
                # whole national figure, and a zero here means "no provinces used" rather than "a
                # thin join".
                "provinces": 0,
                "comparability": schema.Comparability.LEVEL,
                "aggregation": schema.Aggregation.AS_PUBLISHED,
                "coverage_fraction": 1.0,
                # One anchor. It shares the statistical leg's MapSPAM expansion-share family, so for
                # that leg it corroborates the forest pool and carbon density rather than the
                # allocation.
                "confidence": schema.Confidence.MEDIUM,
                "worst_tier": schema.SourceTier.PULLED,
            }


def get_nearest_year(year: int, years: collections.abc.Set[int]) -> int:
    """The one of `years` nearest `year`, the later of two equally near.

    How an Orbae row picks the assessment year of ours it meets: its 2023 rows meet our 2024 rather
    than our 2022, the year its 2024 rows meet too.
    """
    return min(years, key=lambda candidate: (abs(candidate - year), -candidate))


def iter_orbae_trace_comparisons(
    table: pandas.DataFrame,
) -> collections.abc.Iterator[dict[str, object]]:
    """Each of our legs against Orbae, province by province, as a rank correlation of the factor
    and, over the same provinces, of the emissions. The two disagree: in v202611 the proxy leg ranks
    Brazilian soy's emissions closer to Orbae than the statistical leg, and its factor less close.

    `table` holds every assessment year, and each Orbae row meets the nearest of ours
    (`get_nearest_year`): its 2023 and 2024 rows our 2024 where the table has it, its 2020 coconut
    rows our 2020. Rank rather than ratio, permanently: level does not compare even with no offset,
    because our legs sit 2.1-2.3x from Orbae at the median per country and crop, whichever of
    our years Orbae's rows meet.

    LUC_ONLY on both sides, which is what makes the two comparable at all: Orbae's published factor
    and emissions exclude peatland occupation, so ours have to as well. Orbae's own `ef_kg_per_kg`
    is taken as that figure rather than the sum of its pool columns. The pools do not reconcile against the total for
    a large minority of rows -- a third of the schema 2.2.1 rows and a tenth of the 2.0.1 ones, against none
    of the 2.3 ones -- which is
    the mixed-schema defect `get_orbae_findings` already reports, showing up in the decomposition. The
    total is the quantity Orbae publishes; the breakdown is the part that disagrees with itself.

    Orbae's rows are `Method = jdLUC` or `jdLUC beta`, the family the direct and proxy legs belong
    to. The direct leg is US-only; the proxy leg runs wherever Orbae does.
    """
    admin_ids = get_orbae_admin_ids()
    levels = table.index.get_level_values
    years = set(levels("assessment_year"))
    orbae = read_orbae()
    orbae = orbae[
        (orbae["admin_level"] == schema.PROVINCIAL) & (orbae["ef_kg_per_kg"] > 0)
    ].copy()
    orbae["admin_id"] = [
        admin_ids.get((str(iso_3166), str(name)))
        for iso_3166, name in zip(
            orbae["iso_3166"], orbae["jurisdiction_name"], strict=True
        )
    ]
    orbae = orbae.dropna(subset=["admin_id"])
    orbae["assessment_year"] = [
        get_nearest_year(year=year, years=years) for year in orbae["reporting_year"]
    ]

    provincial = get_compared_rows(
        frame=table[levels("admin_level") == schema.PROVINCIAL].reset_index()
    )
    # `admin_id` leads with the ISO, which is the only place the country appears on our rows.
    provincial["iso_3166"] = provincial["admin_id"].str[:3]
    provincial["luc_only_tonnes"] = (
        provincial["emissions_mt"] - provincial["peatland_occupation_emissions_mt"]
    )
    provincial["luc_only_kg_per_kg"] = (
        provincial["luc_only_tonnes"]
        * schema.KG_PER_TONNE
        / provincial["production_kg"]
    )
    provincial = provincial[
        (provincial["production_kg"] > 0) & (provincial["luc_only_kg_per_kg"] > 0)
    ]

    available = orbae.groupby(["iso_3166", "commodity_id"]).size().to_dict()
    for methodology, factor_measure, emissions_measure in (
        (
            schema.STATISTICAL,
            targets.Measure.SLUC_OVER_ORBAE,
            targets.Measure.SLUC_OVER_ORBAE_EMISSIONS,
        ),
        (
            schema.JURISDICTIONAL_DIRECT,
            targets.Measure.JDLUC_OVER_ORBAE,
            targets.Measure.JDLUC_OVER_ORBAE_EMISSIONS,
        ),
        (
            schema.JURISDICTIONAL_DIRECT_PROXY,
            targets.Measure.JDLUC_PROXY_OVER_ORBAE,
            targets.Measure.JDLUC_PROXY_OVER_ORBAE_EMISSIONS,
        ),
    ):
        merged = provincial[provincial["methodology"] == methodology].merge(
            orbae[
                [
                    "admin_id",
                    "assessment_year",
                    "commodity_id",
                    "ef_kg_per_kg",
                    "luc_emissions_tonnes",
                ]
            ],
            on=["admin_id", "assessment_year", "commodity_id"],
        )
        groups = [
            (iso_3166, commodity_id, group)
            for (iso_3166, commodity_id), group in merged.groupby(
                ["iso_3166", "commodity_id"]
            )
            if len(group) >= MINIMUM_PROVINCES
        ]
        for iso_3166, commodity_id, group in groups:
            for measure, ours_column, orbae_column in (
                (factor_measure, "luc_only_kg_per_kg", "ef_kg_per_kg"),
                (emissions_measure, "luc_only_tonnes", "luc_emissions_tonnes"),
            ):
                yield {
                    "iso_3166": str(iso_3166),
                    "commodity_id": commodity_id,
                    "emission_pool": schema.EmissionPool.LUC_ONLY,
                    "measure": measure,
                    "statistic": schema.Statistic.RANK_CORRELATION,
                    "ratio": float(
                        group[ours_column].rank().corr(group[orbae_column].rank())
                    ),
                    "provinces": len(group),
                    "comparability": schema.Comparability.PATTERN_ONLY,
                    "aggregation": schema.Aggregation.AS_PUBLISHED,
                    "coverage_fraction": len(group)
                    / available[(iso_3166, commodity_id)],
                    # Rank is a weaker claim than level, and Orbae is a supplied file rather than a
                    # pinned pull, so this cannot carry what a LEVEL comparison would.
                    "confidence": schema.Confidence.MEDIUM,
                    "worst_tier": schema.SourceTier.SUPPLIED,
                }


def get_comparisons(
    commodity_id_to_name: dict[int, str],
    deforestation: pandas.DataFrame,
    every_year_table: pandas.DataFrame,
    table: pandas.DataFrame,
) -> pandas.DataFrame:
    """Every comparison this run can make, with its control expectation attached.

    One row per (target, pool, measure, statistic). Orbae-against-WRI reads nothing from `table`, both sides
    being external; our legs against Orbae read `every_year_table`, the whole `trace` table; every
    other measure reads `table`, its `schema.ASSESSMENT_YEAR` rows. A measure with no row is absent
    rather than null, so `render_coverage` reports the targets no comparison reached.

    `deforestation` rides along so each row carries whether its own anchor is self-consistent. That
    fact belongs on the row for the same reason `comparability` does: a comparison against a WRI row
    claiming more deforested area than the crop is harvested from looks identical to a sound one once
    it is a number, and it is the row's own anchor that is wrong rather than us.
    """
    frame = pandas.DataFrame.from_records(
        list(iter_orbae_wri_comparisons())
        + list(iter_sluc_jdluc_comparisons(table=table))
        + list(iter_leg_emissions_comparisons(table=table))
        + list(iter_leg_province_comparisons(table=table))
        + list(iter_trace_wri_comparisons(table=table))
        + list(iter_orbae_trace_comparisons(table=every_year_table))
    )
    assert len(frame), "no comparison could be made, which means a join broke"
    # Keyed on the statistic too: one measure can carry a national ratio and a provincial rank for
    # the same pair, and a control guards only the one it was frozen on.
    expectations = {
        (
            control.target.iso_3166,
            control.target.commodity_id,
            control.measure,
            control.statistic,
        ): control
        for control in targets.iter_controls()
    }
    controls = [
        expectations.get(
            (
                row["iso_3166"],
                row["commodity_id"],
                row["measure"],
                row["statistic"],
            )
        )
        for row in frame.to_dict("records")
    ]
    shares = {
        (row["iso_3166"], row["commodity_id"]): row["deforestation_share"]
        for row in deforestation.to_dict("records")
    }
    frame["anchor_deforestation_share"] = [
        shares.get((row["iso_3166"], row["commodity_id"]))
        for row in frame.to_dict("records")
    ]
    frame["commodity_name"] = [
        commodity_id_to_name[commodity_id] for commodity_id in frame["commodity_id"]
    ]
    frame["is_control"] = [control is not None for control in controls]
    # A target pair is what the report is about; everything else is context the comparison happens
    # to reach. `is_control` is narrower -- a target can be compared without carrying an expectation.
    chosen = {
        (target.iso_3166, target.commodity_id) for target in targets.iter_targets()
    }
    frame["is_target"] = [
        (row["iso_3166"], row["commodity_id"]) in chosen
        for row in frame.to_dict("records")
    ]
    frame["baseline"] = [control.baseline if control else None for control in controls]
    frame["tolerance"] = [
        control.tolerance if control else targets.DEFAULT_TOLERANCE
        for control in controls
    ]
    frame["baseline_source_version"] = [
        control.baseline_source_version if control else None for control in controls
    ]
    # Every anchor the row divides, not just WRI: an ORBAE_OVER_WRI ratio moves when either side is
    # revised, and recording one of the two would let an Orbae re-export pass as a pipeline change.
    frame["source_version"] = [
        schema.get_source_version_key(versions=get_anchor_versions(measure=measure))
        for measure in frame["measure"]
    ]
    return frame


def get_uncompared_targets(
    comparisons: pandas.DataFrame, table: pandas.DataFrame
) -> targets.UncomparedTargets:
    """Targets no comparison reached, split by whether `table` holds their country.

    Two silences that read alike and mean opposite things. A target whose country the table holds,
    and which still has no comparison, has no anchor -- a fact about WRI and Orbae that running more
    of our own pipeline cannot change. A target whose country the table lacks says nothing about
    anchors at all, and is answered by a `trace` run that includes it. Reporting the second as the
    first is how a table of a few countries comes to look like an absent yardstick.
    """
    compared = set(
        zip(comparisons["iso_3166"], comparisons["commodity_id"], strict=True)
    )
    traced = {
        str(admin_id)[:3] for admin_id in table.index.get_level_values("admin_id")
    }
    uncompared = [
        target
        for target in targets.iter_targets()
        if (target.iso_3166, target.commodity_id) not in compared
    ]
    return targets.UncomparedTargets(
        not_in_table=tuple(t for t in uncompared if t.iso_3166 not in traced),
        unanchored=tuple(t for t in uncompared if t.iso_3166 in traced),
    )


def get_scope_difference() -> pandas.DataFrame:
    """CO2e against CO2 for the same country, crop and year.

    WRI publishes both as separate directories of the same product, differing by CH4 and N2O. Having
    the ratio means a comparison never has to guess which scope an outside figure came from.
    """
    merged = read_wri_national_emissions(gas_scope="CO2").merge(
        read_wri_national_emissions(gas_scope="CO2e"),
        on=["iso_3166", "crop_name", "year"],
        suffixes=("_co2", "_co2e"),
    )
    merged = merged[merged["ef_kg_per_kg_co2"] > 0]
    merged["scope_ratio"] = merged["ef_kg_per_kg_co2e"] / merged["ef_kg_per_kg_co2"]
    return merged[["iso_3166", "crop_name", "year", "scope_ratio"]]


def get_deforestation_share(
    emissions: pandas.DataFrame, faostat_areas: pandas.DataFrame, year: int
) -> pandas.DataFrame:
    """The share of a crop's harvested area WRI treats as deforestation-linked.

    WRI's `production` column is deforestation-linked production, not national, so dividing it by the
    yield gives the deforestation-linked area. Against FAOSTAT's total harvested area that becomes a
    share, which is the quantity our own expansion share should be compared against -- a share
    against a share, with no emissions term in either.
    """
    wri_yields = read_wri_yields(grain_name="national")
    for_year = emissions[
        (emissions["year"] == year)
        & (emissions["production_tonnes"] > 0)
        & emissions["crop_name"].isin(WRI_CROP_CODE_TO_COMMODITY_ID)
    ]
    merged = for_year.merge(wri_yields, on=["iso_3166", "crop_name"])
    merged = merged[merged["yield_kg"] > 0]
    merged["deforestation_hectares"] = (
        merged["production_tonnes"] * schema.KG_PER_TONNE / merged["yield_kg"]
    )
    # Hectares add, so WRI's two coffees and two millets sum to FAOSTAT's one item each
    merged["commodity_id"] = [
        WRI_CROP_CODE_TO_COMMODITY_ID[crop_code] for crop_code in merged["crop_name"]
    ]
    by_item = (
        merged.groupby(["iso_3166", "commodity_id"])["deforestation_hectares"]
        .sum()
        .reset_index()
        .merge(faostat_areas, on=["iso_3166", "commodity_id"])
    )
    by_item = by_item[by_item["area_hectares"] > 0]
    by_item["deforestation_share"] = (
        by_item["deforestation_hectares"] / by_item["area_hectares"]
    )
    return by_item[
        [
            "iso_3166",
            "commodity_id",
            "deforestation_hectares",
            "area_hectares",
            "deforestation_share",
        ]
    ]


# --- Orbae -----------------------------------------------------------------------------
# Three source-specific decisions stand between the export and any join: a commodity crosswalk, which
# of a commodity's products to read, and a country code whose length depends on the grain.
# **The product is the one that would silently ruin a comparison.** Orbae publishes each commodity as
# up to six products -- palm as fruit bunches, crude and refined palm oil, kernel oil and kernel meal
# -- and each product row is per kg of that product: the commodity's factor times the product's
# conversion factor, with the same production and emissions on every row. WRI and FAOSTAT are on the
# commodity itself, so only the product whose conversion factor is 1 is read, and every commodity has
# exactly one. Reading crude palm oil instead would put palm's factor 3.94x high; reading every
# product would count each jurisdiction several times over.
# **Everything here is PATTERN_ONLY.** Each row carries its own assessment year -- 2023 for most,
# 2024 for beef, coffee, most cocoa and some corn, rapeseed, sunflower and wheat, 2020 for coconuts --
# and our legs meet it at the nearest of ours (`get_nearest_year`). Level does not compare even with no
# offset: in the v202612 table the statistical and proxy legs sit 2.1-2.3x from Orbae at the median
# per country and crop, whether Orbae's rows meet our 2024 or our 2020, against 1.08-1.13x for one
# year of WRI's own movement. The difference is method rather than vintage.
# Orbae against WRI reads WRI's 2020, three or four years from most Orbae rows. Across 2020 to 2023
# WRI's own factors move 1.25x at the median and 2.30x at the upper decile nationally, and 1.36x and
# 2.91x provincially, while their provincial rank holds at +0.961 at the median over 3,186 (country,
# crop) pairs, 95% of them above +0.7 and 14 below +0.3, and between +0.936 and +0.995 for every pair
# with an Orbae control. So a rank comparison survives the offset and a ratio does not.
# The export mixes schema versions, and the methods `jdLUC` and `jdLUC beta`, in one file, so a
# cross-country comparison drawn from it spans anchor versions; that is recorded rather than fixed.
# Provincial ids are opaque Orbae strings (`AUS-20230119-1`), so its provinces reach a World Bank
# `admin_id` by name, through the committed `orbae_to_world_bank_admin_1.json` that
# `get_orbae_admin_ids` reads.


ORBAE_EXPORT = pull.RAW / "orbae" / "20261204_orbae_export.zip"
ORBAE_MEMBER_NAME = "20261204_orbae_export.csv"


ORBAE_TRACEABILITY_TO_ADMIN_LEVEL = {
    "0. Jurisdiction - Country": schema.NATIONAL,
    "1. State (ADM1)-level": schema.PROVINCIAL,
}
ORBAE_YEAR_COLUMN = "Assessment year"
ORBAE_LUC_FACTOR_COLUMN = "LUC emission factor [kg CO2e / kg product]"
ORBAE_LUC_INTENSITY_COLUMN = "LUC emission factor [kg CO2e / hectare]"
# The LUC factor times production: no peatland occupation, and tonnes, so no conversion factor
ORBAE_LUC_EMISSIONS_COLUMN = "Total LUC emissions in assessment year [tons CO2e]"
ORBAE_CONVERSION_FACTOR_COLUMN = (
    "Product conversion factor [kg input product per kg of output product]"
)
ORBAE_POOL_TO_COLUMN = {
    schema.EmissionPool.FOREST: "Forest conversion emission factor [kg CO2e / kg product]",
    schema.EmissionPool.PEATLAND_CONVERSION: (
        "Peatland conversion emission factor [kg CO2e / kg product]"
    ),
    schema.EmissionPool.PEATLAND_OCCUPATION: (
        "Peatland occupation emission factor [kg CO2e / kg product]"
    ),
}
# Orbae splits grassland where we derive a single remainder, so both parts are read and summed rather
# than one being chosen. Ours is a single derived remainder with no such split, so the comparison is
# undefined and is not attempted.
ORBAE_GRASSLAND_COLUMNS = (
    "Natural grassland conversion emission factor [kg CO2e / kg product]",
    "Pastureland conversion emission factor [kg CO2e / kg product]",
)


@dataclasses.dataclass(frozen=True)
class OrbaeRow:
    """One Orbae figure for a commodity, keyed the way the rest of the tool keys things."""

    iso_3166: str
    admin_level: str
    country_name: str
    jurisdiction_name: str
    commodity_id: int
    reporting_year: int
    schema_version: str
    ef_kg_per_kg: float
    intensity_tonnes_per_ha: float
    luc_emissions_tonnes: float
    forest_kg_per_kg: float
    grassland_kg_per_kg: float
    peatland_conversion_kg_per_kg: float
    peatland_occupation_kg_per_kg: float


def get_orbae_country(admin_level: str, jurisdiction_id: str) -> iso3166.Country | None:
    """The country an Orbae jurisdiction id names, or None where it names none.

    The grains use different code lengths: a country row's id is ISO alpha-2 (`AR`), a provincial row's
    is prefixed with alpha-3 (`AUS-20230119-1`). Reading both as alpha-2 mis-files seven countries,
    because one alpha-3's first two letters are another country's alpha-2 -- CHN reads as Switzerland,
    MEX as Montenegro, PRY as Puerto Rico -- and drops POL and URY entirely.
    """
    if admin_level == schema.NATIONAL:
        return iso3166.countries_by_alpha2.get(jurisdiction_id[:2])
    return iso3166.countries_by_alpha3.get(jurisdiction_id.split("-")[0])


def get_float(row: dict[str, str], column: str) -> float:
    value = row.get(column, "")
    return float(value) if value else 0.0


def iter_orbae_rows(path_to_zip: pathlib.Path) -> collections.abc.Iterator[OrbaeRow]:
    """Every national or provincial row carrying a factor, for the commodity itself.

    Rows without a factor are skipped: 40% of the export carries one, the rest being jurisdictions
    listed for completeness. So are the processed products, whose rows repeat the commodity's
    figures times a conversion factor, and ADM2 and ADM3 rows -- nothing here joins below the
    provincial grain.
    """
    with (
        zipfile.ZipFile(file=path_to_zip) as archive,
        archive.open(ORBAE_MEMBER_NAME) as member,
    ):
        rows = (
            row
            for row in csv.DictReader(
                io.TextIOWrapper(member, encoding="utf8", errors="replace")
            )
            if row[ORBAE_LUC_FACTOR_COLUMN]
            and get_float(column=ORBAE_CONVERSION_FACTOR_COLUMN, row=row) == 1.0
        )
        for row in rows:
            admin_level = ORBAE_TRACEABILITY_TO_ADMIN_LEVEL.get(
                row["Traceability level"]
            )
            if admin_level is None:
                continue
            country = get_orbae_country(
                admin_level=admin_level, jurisdiction_id=row["Jurisdiction ID"]
            )
            if country is None:
                continue
            yield OrbaeRow(
                admin_level=admin_level,
                commodity_id=ORBAE_COMMODITY_TO_COMMODITY_ID[row["Commodity"]],
                country_name=row["Administrative level 0"],
                ef_kg_per_kg=get_float(column=ORBAE_LUC_FACTOR_COLUMN, row=row),
                forest_kg_per_kg=get_float(
                    column=ORBAE_POOL_TO_COLUMN[schema.EmissionPool.FOREST], row=row
                ),
                grassland_kg_per_kg=sum(
                    get_float(column=column, row=row)
                    for column in ORBAE_GRASSLAND_COLUMNS
                ),
                intensity_tonnes_per_ha=(
                    get_float(column=ORBAE_LUC_INTENSITY_COLUMN, row=row)
                    / schema.KG_PER_TONNE
                ),
                iso_3166=country.alpha3,
                jurisdiction_name=row["Administrative level 1"]
                or row["Administrative level 0"],
                luc_emissions_tonnes=get_float(
                    column=ORBAE_LUC_EMISSIONS_COLUMN, row=row
                ),
                peatland_conversion_kg_per_kg=get_float(
                    column=ORBAE_POOL_TO_COLUMN[
                        schema.EmissionPool.PEATLAND_CONVERSION
                    ],
                    row=row,
                ),
                peatland_occupation_kg_per_kg=get_float(
                    column=ORBAE_POOL_TO_COLUMN[
                        schema.EmissionPool.PEATLAND_OCCUPATION
                    ],
                    row=row,
                ),
                reporting_year=int(row[ORBAE_YEAR_COLUMN]),
                schema_version=row["Version"],
            )


def pin_orbae_export(path_to_zip: pathlib.Path = ORBAE_EXPORT) -> None:
    """Record the export's digest, because every Orbae control's baseline derives from these bytes.

    Orbae is `SUPPLIED` rather than `PULLED` -- a file placed on the operator's machine, with no URL to
    re-retrieve it from -- so the digest is the only thing tying a baseline to the data it was set
    against. Swap the export and the Orbae/WRI baselines silently describe a different release.
    """
    # No `origin`: a supplied file was never retrieved from anywhere, and its absence says so.
    pull.record_digest(key=path_to_zip.name, path=path_to_zip, source="orbae")


def read_orbae(path_to_zip: pathlib.Path = ORBAE_EXPORT) -> pandas.DataFrame:
    """The export as a frame, with the comparability it is limited to attached to every row.

    `comparability` is a column rather than a caveat because a `PATTERN_ONLY` ratio and a `LEVEL` one
    look identical once they are numbers, and averaging the two together is the mistake this prevents.
    """
    frame = pandas.DataFrame.from_records(
        [dataclasses.asdict(row) for row in iter_orbae_rows(path_to_zip=path_to_zip)]
    )
    assert len(frame), f"{path_to_zip} yielded no usable rows"
    # One ISO per Orbae country name and one name per ISO. This is the check that would have caught
    # the alpha-2 truncation: the mis-mapped rows kept Orbae's own country name while their resolved
    # ISO said something else, so the pairing was two-to-one.
    pairs = frame.groupby("country_name")["iso_3166"].nunique()
    ambiguous = sorted(pairs[pairs > 1].index)
    assert not ambiguous, (
        f"country names resolving to several ISOs: {', '.join(ambiguous)}"
    )
    reverse = frame.groupby("iso_3166")["country_name"].nunique()
    shared = sorted(reverse[reverse > 1].index)
    assert not shared, f"ISOs claimed by several country names: {', '.join(shared)}"
    # A jurisdiction published for two assessment years keeps the later. Cote d'Ivoire's cocoa is the
    # one case, with a row for 2023 and one for 2024, and keeping both would count it twice.
    jurisdiction = ["admin_level", "iso_3166", "jurisdiction_name", "commodity_id"]
    frame = frame[
        frame["reporting_year"]
        == frame.groupby(jurisdiction)["reporting_year"].transform("max")
    ].copy()
    assert not frame.duplicated(subset=jurisdiction).any(), (
        f"{path_to_zip} has jurisdictions published twice for one assessment year"
    )

    frame["source"] = schema.Source.ORBAE
    frame["comparability"] = schema.Comparability.PATTERN_ONLY
    frame["discount_basis"] = schema.DiscountBasis.GHGP_LINEAR
    frame["gas_scope"] = schema.GasScope.CO2E
    return frame


def get_orbae_findings(
    assessment_years: collections.abc.Set[int], frame: pandas.DataFrame
) -> list[schema.Finding]:
    """The two things about this export that limit every comparison drawn from it.

    `assessment_years` are the years of ours a run compares against, so the offset stated is the one
    the run has.
    """
    versions = sorted(set(frame["schema_version"]))
    offsets = ", ".join(
        f"{year:d} against our {get_nearest_year(year=year, years=assessment_years):d} "
        f"({rows:d} rows)"
        for year, rows in sorted(
            collections.Counter(frame["reporting_year"].tolist()).items()
        )
    )
    return [
        schema.Finding(
            affected_iso_3166s=tuple(sorted(set(frame["iso_3166"]))),
            affected_rows=len(frame),
            confidence=schema.Confidence.HIGH,
            message=(
                f"Each Orbae row meets the nearest of our assessment years: {offsets:s}. Level "
                "does not compare even with no offset: our legs sit 2.1-2.3x from Orbae at the "
                "median per country and crop, whether Orbae's rows meet our 2024 or our 2020, so the difference is method "
                "rather than year, and every Orbae measure is PATTERN_ONLY. Orbae against WRI reads "
                f"WRI's {REFERENCE_YEAR:d}, three or four years from most Orbae rows; over the three "
                "years to 2023 WRI's own provincial factors move 1.36x at the median while their "
                "rank holds at "
                "+0.961. Every control against Orbae therefore holds a rank expectation, with a "
                "tolerance in correlation units"
            ),
            severity=schema.Severity.BLOCKING,
            slug="orbae-vintage-offset",
        ),
        schema.Finding(
            affected_rows=len(frame),
            confidence=schema.Confidence.MEDIUM,
            message=(
                f"The export mixes {len(versions):d} schema versions "
                f"({', '.join(versions)}) in one file, so a cross-country comparison drawn from it "
                "spans anchor versions"
            ),
            severity=schema.Severity.ADVISORY,
            slug="orbae-mixed-schema-version",
        ),
    ]


def read_faostat_crops() -> pandas.DataFrame:
    """FAOSTAT's ingested crop table, cached locally and pinned by digest.

    Read from the ingest rather than from a copy of the upstream archive: the dataset is the single
    record of what this data is, and duplicating it here duplicated its provenance too. The first read
    fetches from `ingest_root`; every read after it is local, which is what keeps the report fast.
    """
    if not FAOSTAT_CACHE.exists():
        logger.info(f"Fetching the ingested FAOSTAT parquet to {FAOSTAT_CACHE}")
        FAOSTAT_CACHE.parent.mkdir(exist_ok=True, parents=True)
        faostat.load(dataset=faostat.CROP_DATASET).to_parquet(FAOSTAT_CACHE)
        pull.record_digest(
            key="faostat.parquet",
            origin=faostat.CROP_DATASET.get_prefix(tile_id="world"),
            path=FAOSTAT_CACHE,
            source="faostat",
        )
    return pandas.read_parquet(FAOSTAT_CACHE)


def read_faostat_livestock() -> pandas.DataFrame:
    """FAOSTAT's ingested livestock table, cached locally and pinned by digest as the crop table is."""
    if not FAOSTAT_LIVESTOCK_CACHE.exists():
        logger.info(
            f"Fetching the ingested FAOSTAT livestock parquet to {FAOSTAT_LIVESTOCK_CACHE}"
        )
        FAOSTAT_LIVESTOCK_CACHE.parent.mkdir(exist_ok=True, parents=True)
        faostat.load(dataset=faostat.LIVESTOCK_DATASET).to_parquet(
            FAOSTAT_LIVESTOCK_CACHE
        )
        pull.record_digest(
            key="faostat-livestock.parquet",
            origin=faostat.LIVESTOCK_DATASET.get_prefix(tile_id="world"),
            path=FAOSTAT_LIVESTOCK_CACHE,
            source="faostat",
        )
    return pandas.read_parquet(FAOSTAT_LIVESTOCK_CACHE)


def read_faostat_production() -> pandas.DataFrame:
    """FAOSTAT's production and area of the crops compared, per country, item and year."""
    frame = read_faostat_crops().reset_index()
    frame = frame[frame["commodity_id"].isin(COMPARED_COMMODITY_IDS)]
    return frame.rename(columns={"admin_id": "iso_3166"})


def get_commodity_id_to_name() -> dict[int, str]:
    """The name of every commodity id, as `trace` names it: FAOSTAT's, and `taxonomy`'s for our own
    codes."""
    return trace.get_commodity_id_to_name(
        crops=read_faostat_crops(), livestock=read_faostat_livestock()
    )


def read_faostat_areas(year: int) -> pandas.DataFrame:
    """FAOSTAT's harvested area per country and crop for one year."""
    frame = read_faostat_production()
    return frame[frame["year"] == year][["iso_3166", "commodity_id", "area_hectares"]]


# --- Totals against outside figures --------------------------------------------------------------
# Each leg's totals by pool, nationally and for the world, beside published totals: FAOSTAT's
# Emissions Totals for every country and the world, the Global Carbon Budget for the world, and EPA's
# inventory for the USA. A report section rather than controls, because no ratio between them is
# expected to hold still. Ours are 20 years of conversions linearly discounted, with weights summing
# to one, so at a steady clearing rate they compare to an annual flux weighted toward recent years;
# the outside figures are annual, and FAOSTAT's and the Global Carbon Budget's cover every cause of
# forest loss, not only agriculture.


class FaostatEmissionsItem(enum.IntEnum):
    """The FAOSTAT Emissions Totals items set beside our pools."""

    NET_FOREST_CONVERSION = 6750
    DRAINED_ORGANIC_SOILS = 6729


FAOSTAT_EMISSIONS_ITEM_TO_POOL = {
    FaostatEmissionsItem.NET_FOREST_CONVERSION: schema.EmissionPool.FOREST,
    FaostatEmissionsItem.DRAINED_ORGANIC_SOILS: schema.EmissionPool.PEATLAND_OCCUPATION,
}
FAOSTAT_EMISSIONS_MEMBER_NAME = "Emissions_Totals_E_All_Data_(Normalized).csv"
# CO2e at AR5's warming potentials, as our CO2e is
FAOSTAT_CO2E_AR5_ELEMENT_CODE = 723113
# FAO's own estimate rather than countries' submissions to the UNFCCC, so every country is on one
# method
FAOSTAT_TIER_1_SOURCE = "FAO TIER 1"
FAOSTAT_WORLD_M49_CODE = "'001"
# The pools a `trace` table carries as columns. Their sum is a row's total, on every row but
# DROPPED's, which has a total and no pools.
POOL_TO_COLUMN = {
    schema.EmissionPool.FOREST: "forest_emissions_mt",
    schema.EmissionPool.GRASSLAND: "grassland_emissions_mt",
    schema.EmissionPool.PEATLAND_CONVERSION: "peatland_conversion_emissions_mt",
    schema.EmissionPool.PEATLAND_OCCUPATION: "peatland_occupation_emissions_mt",
}
TONNES_CO2_PER_TONNE_C = 44 / 12


@dataclasses.dataclass(frozen=True)
class OutsideTotal:
    """A published total transcribed by hand, beside the pool of ours it is read against."""

    label: str
    pool: schema.EmissionPool
    scope: str
    source: schema.Source
    tonnes: float


# The Global Carbon Budget 2025 (Friedlingstein et al., Earth System Science Data 18, 3211, 2026):
# 2015-2024 means in GtC a year. EPA: 2020, in MMT CO2 Eq., from chapter 6 of the Inventory of U.S.
# Greenhouse Gas Emissions and Sinks: 1990-2022, read in its February 2024 public-review draft.
TRANSCRIBED_TOTALS = (
    OutsideTotal(
        label="gross deforestation, 1.9 GtC a year",
        pool=schema.EmissionPool.FOREST,
        scope=schema.WORLD,
        source=schema.Source.GLOBAL_CARBON_BUDGET,
        tonnes=1.9e9 * TONNES_CO2_PER_TONNE_C,
    ),
    OutsideTotal(
        label="net land-use change, 1.4 GtC a year",
        pool=schema.EmissionPool.TOTAL,
        scope=schema.WORLD,
        source=schema.Source.GLOBAL_CARBON_BUDGET,
        tonnes=1.4e9 * TONNES_CO2_PER_TONNE_C,
    ),
    OutsideTotal(
        label="forest land converted to cropland (Table 6-40)",
        pool=schema.EmissionPool.FOREST,
        scope="USA",
        source=schema.Source.EPA,
        tonnes=19.7e6,
    ),
    OutsideTotal(
        label="forest land converted to grassland (Table 6-51)",
        pool=schema.EmissionPool.FOREST,
        scope="USA",
        source=schema.Source.EPA,
        tonnes=46.8e6,
    ),
    OutsideTotal(
        label="grassland converted to cropland (Table 6-40)",
        pool=schema.EmissionPool.GRASSLAND,
        scope="USA",
        source=schema.Source.EPA,
        tonnes=10.6e6,
    ),
    OutsideTotal(
        label="organic soils, cropland remaining cropland (Table 6-36)",
        pool=schema.EmissionPool.PEATLAND_OCCUPATION,
        scope="USA",
        source=schema.Source.EPA,
        tonnes=29.4e6,
    ),
    OutsideTotal(
        label="organic soils, grassland remaining grassland (Table 6-43)",
        pool=schema.EmissionPool.PEATLAND_OCCUPATION,
        scope="USA",
        source=schema.Source.EPA,
        tonnes=5.5e6,
    ),
    OutsideTotal(
        label="land converted to cropland (Table 6-1)",
        pool=schema.EmissionPool.TOTAL,
        scope="USA",
        source=schema.Source.EPA,
        tonnes=29.3e6,
    ),
    OutsideTotal(
        label="land converted to grassland (Table 6-1)",
        pool=schema.EmissionPool.TOTAL,
        scope="USA",
        source=schema.Source.EPA,
        tonnes=28.7e6,
    ),
)


def read_faostat_emissions_totals(year: int) -> pandas.DataFrame:
    """FAOSTAT's net forest conversion and drained organic soils for every country and the world,
    one row per (scope, pool), in the shape of `TRANSCRIBED_TOTALS`."""
    path = pull.get_pulled_path(remote=pull.get_faostat_emissions_remote())
    with (
        zipfile.ZipFile(file=path) as archive,
        archive.open(FAOSTAT_EMISSIONS_MEMBER_NAME) as member,
    ):
        frame = pandas.read_csv(
            member,
            encoding="latin-1",
            engine="pyarrow",
            usecols=[
                "Area Code (M49)",
                "Item Code",
                "Element Code",
                "Year",
                "Source",
                "Value",
            ],
        )
    frame = frame[
        frame["Item Code"].isin(list(FaostatEmissionsItem))
        & (frame["Element Code"] == FAOSTAT_CO2E_AR5_ELEMENT_CODE)
        & (frame["Source"] == FAOSTAT_TIER_1_SOURCE)
        & (frame["Year"] == year)
    ]
    frame["scope"] = [
        schema.WORLD
        if m49_code == FAOSTAT_WORLD_M49_CODE
        else faostat.get_iso_3166(m49_code=m49_code)
        for m49_code in frame["Area Code (M49)"]
    ]
    # Regions other than the world have no ISO code, and are not read
    frame = frame.dropna(subset=["scope"])
    items = [FaostatEmissionsItem(code) for code in frame["Item Code"]]
    return pandas.DataFrame(
        {
            "label": [item.name.lower().replace("_", " ") for item in items],
            "pool": [FAOSTAT_EMISSIONS_ITEM_TO_POOL[item] for item in items],
            "scope": frame["scope"].to_numpy(),
            "source": schema.Source.FAOSTAT,
            # Published in kilotonnes
            "tonnes": frame["Value"].to_numpy() * schema.KG_PER_TONNE,
        }
    )


def get_outside_totals(year: int) -> pandas.DataFrame:
    """Every outside total, FAOSTAT's read from its file and the rest transcribed."""
    return pandas.concat(
        [
            read_faostat_emissions_totals(year=year),
            pandas.DataFrame.from_records(
                [dataclasses.asdict(total) for total in TRANSCRIBED_TOTALS]
            ),
        ],
        ignore_index=True,
    )


def get_leg_totals(table: pandas.DataFrame) -> pandas.DataFrame:
    """Each leg's totals by pool, in tonnes, per country and for the world.

    Indexed by (scope, pool), one column per leg. TOTAL sums the four pools over every row but
    DROPPED, which is its own pool. The world sums the statistical and proxy legs' countries; the
    direct leg is US-only, so it has no world total.
    """
    national = table[
        table.index.get_level_values("admin_level") == schema.NATIONAL
    ].reset_index()
    dropped = national["commodity_id"] == taxonomy.InventedCommodityId.DROPPED
    by_country = (
        national[~dropped]
        .groupby(["admin_id", "methodology"])[list(POOL_TO_COLUMN.values())]
        .sum()
        .rename(columns={column: pool for pool, column in POOL_TO_COLUMN.items()})
    )
    by_country[schema.EmissionPool.TOTAL] = by_country[list(POOL_TO_COLUMN)].sum(axis=1)
    by_country[schema.EmissionPool.DROPPED] = (
        national[dropped]
        .groupby(["admin_id", "methodology"])["emissions_mt"]
        .sum()
        .reindex(by_country.index, fill_value=0.0)
    )
    world = (
        by_country[
            by_country.index.get_level_values("methodology")
            != schema.JURISDICTIONAL_DIRECT
        ]
        .groupby(level="methodology")
        .sum()
        .assign(admin_id=schema.WORLD)
        .set_index("admin_id", append=True)
        .reorder_levels(["admin_id", "methodology"])
    )
    return (
        pandas.concat([world, by_country])
        .rename_axis(index=["scope", "methodology"])
        .reset_index()
        .melt(id_vars=["scope", "methodology"], value_name="tonnes", var_name="pool")
        .pivot_table(columns="methodology", index=["scope", "pool"], values="tonnes")
    )


# --- CALUE ---------------------------------------------------------------------------------------
# The Comprehensive Accounting of Land-Use Emissions (Hong et al. 2021, Nature 589, 554-561, CC BY
# 4.0): land-use emissions by country, process, product group and gas, 1961-2017. Its land-use
# change is the BLUE bookkeeping model's: each year's flux from every past conversion, with no window
# and no discount, and gross of regrowth on abandoned land, which is a process of its own. Ours are
# 20 years of conversions linearly discounted, so a level does not compare and an ordering of
# countries does. Within a country it splits cropland clearing among crops by FAOSTAT harvested
# area, and pasture clearing among livestock by head counts over livestock density, so its split
# among product groups is a national area share with nothing placing a clearing within the country.
# The methods are read from the authors' code (github.com/ChaopengHong/Land-use_Emissions,
# `LUE_Mainline.m`) and the paper's Extended Data Tables 1 and 2.

CALUE_SHEET_NAME = "GHG_emis_tCO2-eq_GWP-100"
# Its last year, three years before REFERENCE_YEAR
CALUE_YEAR = 2017
# The countries whose split among product groups is tabulated: the largest by CALUE's cropland
# clearing
CALUE_SHARE_COUNTRIES = 10
# A product group under this share of a country's crop emissions on every side is not tabulated
MINIMUM_TABULATED_SHARE = 0.05
SPREADSHEET_NAMESPACE = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELATIONSHIP_ID = (
    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
)


class CalueProcess(enum.StrEnum):
    """The CALUE processes compared, as it spells them: land-use change by its destination.

    Its peatland process is not read. It is FAOSTAT's drained organic soils, which the totals
    section reads from FAOSTAT itself, and peat fires.
    """

    LUC_CROPS = "LUC-Crops"
    LUC_PASTURE = "LUC-Pasture"


class CalueProductGroup(enum.StrEnum):
    """The CALUE product groups our commodities fall in, as it spells them."""

    BEEF = "Beef"
    CEREALS = "Cereals"
    DAIRY = "Dairy"
    FIBER = "Fiber"
    FRUIT = "Fruit"
    OIL_CROPS = "Oil Crops"
    PULSES = "Pulses"
    SPICES = "Spices"
    SUGAR = "Sugar"
    VEG = "Veg"


CALUE_PRODUCT_GROUP_TO_PROCESS = {
    CalueProductGroup.BEEF: CalueProcess.LUC_PASTURE,
    CalueProductGroup.CEREALS: CalueProcess.LUC_CROPS,
    CalueProductGroup.DAIRY: CalueProcess.LUC_PASTURE,
    CalueProductGroup.FIBER: CalueProcess.LUC_CROPS,
    CalueProductGroup.FRUIT: CalueProcess.LUC_CROPS,
    CalueProductGroup.OIL_CROPS: CalueProcess.LUC_CROPS,
    CalueProductGroup.PULSES: CalueProcess.LUC_CROPS,
    CalueProductGroup.SPICES: CalueProcess.LUC_CROPS,
    CalueProductGroup.SUGAR: CalueProcess.LUC_CROPS,
    CalueProductGroup.VEG: CalueProcess.LUC_CROPS,
}
# The commodities in each group, from the paper's Extended Data Table 2, for every commodity a leg
# emits. Several sit where their names do not suggest: seed cotton is an oil crop; coffee, cocoa,
# tea, maté and tobacco are spices; natural rubber and kapok are fibers; nuts are pulses; roots,
# tubers and melons are vegetables. OTHER_OILCROPS and OTHER_PULSES hold items of one group each.
CALUE_PRODUCT_GROUP_TO_COMMODITY_IDS: dict[CalueProductGroup, tuple[int, ...]] = {
    CalueProductGroup.BEEF: (
        faostat.SPECIES_TO_MEAT_ITEM_CODE[faostat.Species.CATTLE],
    ),
    CalueProductGroup.CEREALS: (
        15,  # wheat
        27,  # rice
        44,  # barley
        56,  # maize (corn)
        71,  # rye
        75,  # oats
        79,  # millet
        83,  # sorghum
        89,  # buckwheat
        92,  # quinoa
        94,  # fonio
        97,  # triticale
        101,  # canary seed
        103,  # mixed grain
        108,  # cereals n.e.c.
    ),
    CalueProductGroup.DAIRY: (
        faostat.SPECIES_TO_MILK_ITEM_CODE[faostat.Species.CATTLE],
    ),
    CalueProductGroup.FIBER: (
        310,  # kapok fruit
        771,  # flax, raw or retted
        777,  # true hemp, raw or retted
        780,  # jute, raw or retted
        782,  # kenaf, and other textile bast fibres, raw or retted
        788,  # ramie, raw or retted
        789,  # sisal, raw
        800,  # agave fibres, raw, n.e.c.
        809,  # abaca, manila hemp, raw
        821,  # other fibre crops, raw, n.e.c.
        836,  # natural rubber in primary forms
    ),
    CalueProductGroup.FRUIT: (
        461,  # locust beans (carobs)
        486,  # bananas
        489,  # plantains and cooking bananas
        490,  # oranges
        495,  # tangerines, mandarins, clementines
        497,  # lemons and limes
        507,  # pomelos and grapefruits
        512,  # other citrus fruit, n.e.c.
        515,  # apples
        521,  # pears
        523,  # quinces
        526,  # apricots
        530,  # sour cherries
        531,  # cherries
        534,  # peaches and nectarines
        536,  # plums and sloes
        541,  # other stone fruits
        544,  # strawberries
        547,  # raspberries
        549,  # gooseberries
        550,  # currants
        552,  # blueberries
        554,  # cranberries
        558,  # other berries and fruits of the genus vaccinium n.e.c.
        560,  # grapes
        569,  # figs
        571,  # mangoes, guavas and mangosteens
        572,  # avocados
        574,  # pineapples
        577,  # dates
        587,  # persimmons
        591,  # cashewapple
        592,  # kiwi fruit
        600,  # papayas
        603,  # other tropical fruits, n.e.c.
        619,  # other fruits, n.e.c.
    ),
    CalueProductGroup.OIL_CROPS: (
        taxonomy.InventedCommodityId.OTHER_OILCROPS,
        236,  # soya beans
        242,  # groundnuts, excluding shelled
        249,  # coconuts, in shell
        254,  # oil palm fruit
        260,  # olives
        263,  # karite nuts (sheanuts)
        265,  # castor oil seeds
        267,  # sunflower seed
        270,  # rape or colza seed
        275,  # tung nuts
        280,  # safflower seed
        289,  # sesame seed
        292,  # mustard seed
        296,  # poppy seed
        299,  # melonseed
        328,  # seed cotton, unginned
        333,  # linseed
        336,  # hempseed
        339,  # other oil seeds, n.e.c.
    ),
    CalueProductGroup.PULSES: (
        taxonomy.InventedCommodityId.OTHER_PULSES,
        176,  # beans, dry
        181,  # broad beans and horse beans, dry
        187,  # peas, dry
        191,  # chick peas, dry
        195,  # cow peas, dry
        197,  # pigeon peas, dry
        201,  # lentils, dry
        203,  # bambara beans, dry
        205,  # vetches
        210,  # lupins
        211,  # other pulses n.e.c.
        216,  # brazil nuts, in shell
        217,  # cashew nuts, in shell
        220,  # chestnuts, in shell
        221,  # almonds, in shell
        222,  # walnuts, in shell
        223,  # pistachios, in shell
        225,  # hazelnuts, in shell
        234,  # other nuts (excluding wild edible nuts and groundnuts), in shell, n.e.c.
    ),
    CalueProductGroup.SPICES: (
        224,  # kola nuts
        226,  # areca nuts
        459,  # chicory roots
        656,  # coffee, green
        661,  # cocoa beans
        667,  # tea leaves
        671,  # maté leaves
        677,  # hop cones
        687,  # pepper (Piper spp.), raw
        689,  # chillies and peppers, dry (Capsicum spp., Pimenta spp.), raw
        692,  # vanilla, raw
        693,  # cinnamon and cinnamon-tree flowers, raw
        698,  # cloves (whole stems), raw
        702,  # nutmeg, mace, cardamoms, raw
        711,  # anise, badian, coriander, cumin, caraway, fennel and juniper berries, raw
        720,  # ginger, raw
        723,  # other stimulant, spice and aromatic crops, n.e.c.
        748,  # peppermint, spearmint
        754,  # pyrethrum, dried flowers
        826,  # unmanufactured tobacco
    ),
    CalueProductGroup.SUGAR: (
        156,  # sugar cane
        157,  # sugar beet
        161,  # other sugar crops n.e.c.
    ),
    CalueProductGroup.VEG: (
        116,  # potatoes
        122,  # sweet potatoes
        125,  # cassava, fresh
        135,  # yautia
        136,  # taro
        137,  # yams
        149,  # edible roots and tubers with high starch or inulin content, n.e.c., fresh
        358,  # cabbages
        366,  # artichokes
        367,  # asparagus
        372,  # lettuce and chicory
        373,  # spinach
        388,  # tomatoes
        393,  # cauliflowers and broccoli
        394,  # pumpkins, squash and gourds
        397,  # cucumbers and gherkins
        399,  # eggplants (aubergines)
        401,  # chillies and peppers, green (Capsicum spp. and Pimenta spp.)
        402,  # onions and shallots, green
        403,  # onions and shallots, dry (excluding dehydrated)
        406,  # green garlic
        414,  # other beans, green
        417,  # peas, green
        420,  # broad beans and horse beans, green
        423,  # string beans
        426,  # carrots and turnips
        430,  # okra
        446,  # green corn (maize)
        449,  # mushrooms and truffles
        463,  # other vegetables, fresh n.e.c.
        567,  # watermelons
        568,  # cantaloupes and other melons
    ),
}
COMMODITY_ID_TO_CALUE_PRODUCT_GROUP = {
    commodity_id: product_group
    for product_group, commodity_ids in CALUE_PRODUCT_GROUP_TO_COMMODITY_IDS.items()
    for commodity_id in commodity_ids
}
assert len(COMMODITY_ID_TO_CALUE_PRODUCT_GROUP) == sum(
    len(commodity_ids)
    for commodity_ids in CALUE_PRODUCT_GROUP_TO_COMMODITY_IDS.values()
), "a commodity is in two CALUE product groups"
# Every commodity a leg emits has a group, except our own codes: what no commodity is charged with,
# the pasture no grazer takes, and the proxy leg's fodder crops, which are not among CALUE's
# crops. OTHER_OILCROPS and OTHER_PULSES are our codes for FAOSTAT items, so they do.
assert set(COMMODITY_ID_TO_CALUE_PRODUCT_GROUP) == (
    {
        commodity_id
        for commodity_name_to_commodity_id in (
            taxonomy.METHODOLOGY_TO_COMMODITY_NAME_TO_COMMODITY_ID.values()
        )
        for commodity_id in commodity_name_to_commodity_id.values()
    }
    - set(taxonomy.InventedCommodityId)
) | {
    taxonomy.InventedCommodityId.OTHER_OILCROPS,
    taxonomy.InventedCommodityId.OTHER_PULSES,
}
# The pasture no grazer takes is pasture clearing all the same, so it counts toward the national
# pasture total though it has no group
COMMODITY_ID_TO_CALUE_PROCESS = {
    commodity_id: CALUE_PRODUCT_GROUP_TO_PROCESS[product_group]
    for commodity_id, product_group in COMMODITY_ID_TO_CALUE_PRODUCT_GROUP.items()
} | {taxonomy.InventedCommodityId.PASTURE: CalueProcess.LUC_PASTURE}
# CALUE's countries by FAOSTAT's 2019 names: those `iso3166` does not know by its own
CALUE_AREA_TO_ISO_3166 = {
    "Bolivia (Plurinational State of)": "BOL",
    "British Virgin Islands": "VGB",
    "China, Hong Kong SAR": "HKG",
    "China, Macao SAR": "MAC",
    "China, Taiwan Province of": "TWN",
    "China, mainland": "CHN",
    "Czech Republic": "CZE",
    "Democratic People's Republic of Korea": "PRK",
    "Democratic Republic of the Congo": "COD",
    "Iran (Islamic Republic of)": "IRN",
    "Micronesia (Federated States of)": "FSM",
    "Nauru": "NRU",
    "Occupied Palestinian Territory": "PSE",
    "Republic of Korea": "KOR",
    "Republic of Moldova": "MDA",
    "Swaziland": "SWZ",
    "The former Yugoslav Republic of Macedonia": "MKD",
    "Turkey": "TUR",
    "United Kingdom": "GBR",
    "United Republic of Tanzania": "TZA",
    "United States Virgin Islands": "VIR",
    "Venezuela (Bolivarian Republic of)": "VEN",
    "Wallis and Futuna Islands": "WLF",
}
# States dissolved before CALUE_YEAR, which carry nothing in it
CALUE_DISSOLVED_AREAS = frozenset(
    {
        "Belgium-Luxembourg",
        "Czechoslovakia",
        "Ethiopia PDR",
        "Netherlands Antilles",
        "Pacific Islands Trust Territory",
        "Serbia and Montenegro",
        "Sudan (former)",
        "USSR",
        "Yugoslav SFR",
    }
)


def get_xlsx_cells(
    row: ElementTree.Element, shared_strings: list[str]
) -> dict[str, str]:
    """One row's values, keyed by column letters.

    A text cell holds an index into the shared strings and a number cell holds the number; a cell
    with no type is a number. A cell of any other type, or holding nothing, is not expected and
    fails here.
    """
    cells = {}
    for cell in row:
        value = cell.findtext(f"{SPREADSHEET_NAMESPACE:s}v")
        attributes = {"t": "n"} | cell.attrib
        assert value is not None and attributes["t"] in {"n", "s"}, (
            f"cell {attributes['r']:s} is of type {attributes['t']:s} holding {value!r}; "
            "only text and numbers are read"
        )
        cells[attributes["r"].rstrip(string.digits)] = (
            shared_strings[int(value)] if attributes["t"] == "s" else value
        )
    return cells


def iter_xlsx_rows(
    path: pathlib.Path, sheet_name: str
) -> collections.abc.Iterator[dict[str, str]]:
    """Each row of one sheet of a workbook after its first, keyed by the first, as text.

    An xlsx file is a zip of XML, which the standard library reads: the workbook names each sheet's
    member, and a text cell holds an index into a table of shared strings. A row leaves an empty cell
    out rather than leaving a gap, so a value is placed by its cell's column letters rather than its
    position. Rows are cleared once read, which reads CALUE's 243 MB sheet in about 6 s and 33 MiB.
    """
    with zipfile.ZipFile(file=path) as archive:
        shared_strings = [
            "".join(item.itertext())
            for item in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        ]
        relationship_id_to_target = {
            relationship.attrib["Id"]: relationship.attrib["Target"]
            for relationship in ElementTree.fromstring(
                archive.read("xl/_rels/workbook.xml.rels")
            )
        }
        (sheet,) = [
            sheet
            for sheet in ElementTree.fromstring(archive.read("xl/workbook.xml")).iter(
                f"{SPREADSHEET_NAMESPACE:s}sheet"
            )
            if sheet.attrib["name"] == sheet_name
        ]
        # A writer gives the target relative to `xl/` or absolute within the archive
        member = "xl/" + relationship_id_to_target[
            sheet.attrib[RELATIONSHIP_ID]
        ].removeprefix("/xl/")
        with archive.open(member) as handle:
            rows = (
                element
                for _, element in ElementTree.iterparse(handle)
                if element.tag == f"{SPREADSHEET_NAMESPACE:s}row"
            )
            header = get_xlsx_cells(row=next(rows), shared_strings=shared_strings)
            for row in rows:
                yield {
                    header[column]: value
                    for column, value in get_xlsx_cells(
                        row=row, shared_strings=shared_strings
                    ).items()
                }
                row.clear()


def read_calue() -> pandas.DataFrame:
    """CALUE's cropland and pasture clearing in CALUE_YEAR, in tonnes of CO2, by country and product
    group, with the comparability it is limited to attached to every row.

    Its land-use change is CO2 alone, so its gases sum to it. A dissolved state carries nothing in
    CALUE_YEAR and is left out; one that carried something would be emissions with no country, so
    that is asserted rather than assumed.
    """
    rows = [
        row
        for row in iter_xlsx_rows(
            path=pull.get_pulled_path(remote=pull.get_calue_remote()),
            sheet_name=CALUE_SHEET_NAME,
        )
        if row["Process"] in CalueProcess
    ]
    frame = pandas.DataFrame(
        {
            "area": [row["Area"] for row in rows],
            "process": [CalueProcess(row["Process"]) for row in rows],
            "product_group": [row["Product Group"] for row in rows],
            "tonnes": [float(row[f"Y{CALUE_YEAR:d}"]) for row in rows],
        }
    )
    dissolved = frame["area"].isin(CALUE_DISSOLVED_AREAS)
    assert not frame[dissolved]["tonnes"].any(), (
        f"a state dissolved before {CALUE_YEAR:d} carries emissions in it: "
        + ", ".join(sorted(set(frame[dissolved & (frame["tonnes"] != 0)]["area"])))
    )
    frame = frame[~dissolved]
    frame["iso_3166"] = [
        CALUE_AREA_TO_ISO_3166[area]
        if area in CALUE_AREA_TO_ISO_3166
        else iso3166.countries_by_name[area.upper()].alpha3
        for area in frame["area"]
    ]
    areas = frame.groupby("iso_3166")["area"].nunique()
    shared = sorted(areas[areas > 1].index)
    assert not shared, f"ISOs claimed by several CALUE areas: {', '.join(shared)}"
    frame = frame.groupby(["iso_3166", "process", "product_group"], as_index=False)[
        ["tonnes"]
    ].sum()
    frame["source"] = schema.Source.CALUE
    frame["comparability"] = schema.Comparability.PATTERN_ONLY
    frame["discount_basis"] = schema.DiscountBasis.LEGACY
    frame["gas_scope"] = schema.GasScope.CO2
    frame["reporting_year"] = CALUE_YEAR
    return frame


def get_calue_comparable(table: pandas.DataFrame) -> pandas.DataFrame:
    """The statistical and proxy legs' national emissions without peatland occupation, one row per
    leg, country and commodity, with the CALUE process each falls in.

    Peatland occupation is left out because CALUE's land-use change has no drainage in it. The direct
    leg is left out because it is US-only, and an ordering of countries needs countries.
    """
    national = table[
        table.index.get_level_values("admin_level") == schema.NATIONAL
    ].reset_index()
    national = national[
        national["methodology"].isin(
            [schema.STATISTICAL, schema.JURISDICTIONAL_DIRECT_PROXY]
        )
        & national["commodity_id"].isin(COMMODITY_ID_TO_CALUE_PROCESS)
    ]
    return pandas.DataFrame(
        {
            "methodology": national["methodology"],
            "admin_id": national["admin_id"],
            "commodity_id": national["commodity_id"],
            "process": [
                COMMODITY_ID_TO_CALUE_PROCESS[commodity_id]
                for commodity_id in national["commodity_id"]
            ],
            "luc_only_tonnes": national["emissions_mt"]
            - national["peatland_occupation_emissions_mt"],
        }
    )


def get_calue_agreement(
    calue: pandas.DataFrame, comparable: pandas.DataFrame
) -> pandas.DataFrame:
    """Per leg and process, whether the leg and CALUE agree on which countries emit the most, and the
    two totals over the countries ranked.

    Over the countries both hold where CALUE's flux is not zero: a country CALUE gives nothing, as it
    gives Taiwan, is a gap in CALUE rather than a disagreement. A flux below zero stays, and ranks
    last: CALUE's pasture flux is below zero for 80 countries in 2017, so dropping them would rank
    only the countries where the two already agree that pasture clearing emits. The totals carry the
    level that no rank does.
    """
    theirs = calue.groupby(["iso_3166", "process"], as_index=False)[["tonnes"]].sum()
    merged = (
        comparable.groupby(["methodology", "admin_id", "process"], as_index=False)[
            ["luc_only_tonnes"]
        ]
        .sum()
        .merge(
            theirs[theirs["tonnes"] != 0],
            left_on=["admin_id", "process"],
            right_on=["iso_3166", "process"],
        )
    )
    return pandas.DataFrame.from_records(
        [
            {
                "methodology": methodology,
                "process": process,
                "countries": len(group),
                "rank_correlation": float(
                    group["luc_only_tonnes"].rank().corr(group["tonnes"].rank())
                ),
                "ours_tonnes": float(group["luc_only_tonnes"].sum()),
                "calue_tonnes": float(group["tonnes"].sum()),
            }
            for (methodology, process), group in merged.groupby(
                ["methodology", "process"]
            )
        ]
    )


def get_calue_findings(agreement: pandas.DataFrame) -> list[schema.Finding]:
    """A leg and process where our ordering of countries and CALUE's do not describe the same one."""
    return [
        schema.Finding(
            affected_rows=int(row["countries"]),
            confidence=schema.Confidence.MEDIUM,
            message=(
                f"The {str(row['methodology']).lower().replace('_', ' '):s} leg and CALUE barely "
                "agree on which countries emit the most "
                f"from {row['process']!s}: a rank correlation of "
                f"{float(row['rank_correlation']):+.2f} over {int(row['countries']):d} countries, "
                f"under {MINIMUM_CROSS_COUNTRY_RANK_AGREEMENT:+.2f}. CALUE is {CALUE_YEAR:d}'s "
                "flux from every past conversion, so its level does not compare with ours and its "
                "ordering of countries is what this measures"
            ),
            severity=schema.Severity.ADVISORY,
            slug="calue-ranks-countries-differently",
        )
        for row in agreement[
            agreement["rank_correlation"] < MINIMUM_CROSS_COUNTRY_RANK_AGREEMENT
        ].to_dict("records")
    ]


def get_calue_shares(
    calue: pandas.DataFrame, comparable: pandas.DataFrame
) -> pandas.DataFrame:
    """Each product group's share of a country's crop emissions, per leg beside CALUE's, for the
    CALUE_SHARE_COUNTRIES largest by CALUE's cropland clearing.

    Report-only. CALUE's split is each country's harvested area, so a leg departing from it places
    clearing where an area share cannot, rather than disagreeing with a measurement. Indexed by
    (iso_3166, product_group), one column per leg and one for CALUE.
    """
    crops = calue[calue["process"] == CalueProcess.LUC_CROPS]
    countries = (
        crops.groupby("iso_3166")["tonnes"].sum().nlargest(CALUE_SHARE_COUNTRIES)
    )
    ours = comparable[
        (comparable["process"] == CalueProcess.LUC_CROPS)
        & comparable["admin_id"].isin(countries.index)
    ]
    tonnes = (
        pandas.concat(
            [
                ours.assign(
                    product_group=[
                        COMMODITY_ID_TO_CALUE_PRODUCT_GROUP[commodity_id]
                        for commodity_id in ours["commodity_id"]
                    ]
                )
                .groupby(["admin_id", "product_group", "methodology"])[
                    "luc_only_tonnes"
                ]
                .sum()
                .unstack("methodology")
                .rename_axis(index=["iso_3166", "product_group"]),
                crops[crops["iso_3166"].isin(countries.index)]
                .groupby(["iso_3166", "product_group"])["tonnes"]
                .sum()
                .rename(schema.Source.CALUE),
            ],
            axis=1,
        )
        .reindex(
            columns=[
                schema.STATISTICAL,
                schema.JURISDICTIONAL_DIRECT_PROXY,
                schema.Source.CALUE,
            ]
        )
        .fillna(0.0)
    )
    shares = tonnes / tonnes.groupby(level="iso_3166").transform("sum")
    # Largest country first, as `countries` is ordered
    order = {iso_3166: position for position, iso_3166 in enumerate(countries.index)}
    return shares[(shares >= MINIMUM_TABULATED_SHARE).any(axis=1)].sort_index(
        key=lambda index: index.map(order), level="iso_3166", sort_remaining=False
    )
