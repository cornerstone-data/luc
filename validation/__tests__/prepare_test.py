"""Checks on `prepare` that a real run cannot make for us.

A target standing on an anchor row that contradicts itself is the one outcome these exist to find,
so it is asserted against invented shares rather than waiting for a source to regress.
"""

import math
import pathlib
import zipfile

import pandas
import pytest

from validation import prepare, schema

# The names the findings print, for the two crops these use
COMMODITY_ID_TO_NAME = {56: "Maize (corn)", 236: "Soya beans"}


def get_deforestation(shares: dict[tuple[str, int], float]) -> pandas.DataFrame:
    """A deforestation frame carrying only what the target consistency check reads."""
    return pandas.DataFrame.from_records(
        data=[
            {
                "iso_3166": iso_3166,
                "commodity_id": commodity_id,
                "deforestation_share": share,
            }
            for (iso_3166, commodity_id), share in shares.items()
        ]
    )


def test_a_target_on_a_self_contradictory_anchor_row_is_named() -> None:
    """Keyed on the target set, because the pairs this catches are the ones no anchor reaches.

    BOL soybean and IDN maize are both real targets that no Orbae comparison covers, so a check
    hung off the comparison frame would report nothing here and read as agreement.
    """
    findings = prepare.get_target_anchor_consistency_findings(
        commodity_id_to_name=COMMODITY_ID_TO_NAME,
        deforestation=get_deforestation(
            shares={
                ("BOL", 236): 1.123,
                ("IDN", 56): 1.118,
                # Below the bound, and a real target, so it must not be reported.
                ("PRY", 236): 0.669,
                # Over the bound but not in the target set at all.
                ("XAA", 56): 9.999,
            }
        ),
    )
    assert [finding.affected_iso_3166s for finding in findings] == [("IDN",), ("BOL",)]
    assert all(finding.severity == schema.Severity.ADVISORY for finding in findings)


def test_a_target_that_arms_nothing_says_so() -> None:
    """Whether the contradictory row carries a control is the difference between the two cases."""
    (armed,) = prepare.get_target_anchor_consistency_findings(
        commodity_id_to_name=COMMODITY_ID_TO_NAME,
        deforestation=get_deforestation(shares={("PRY", 236): 1.500}),
    )
    (unarmed,) = prepare.get_target_anchor_consistency_findings(
        commodity_id_to_name=COMMODITY_ID_TO_NAME,
        deforestation=get_deforestation(shares={("IDN", 56): 1.500}),
    )
    assert "carries a control" in armed.message
    assert "arms nothing" in unarmed.message


@pytest.mark.parametrize(
    ("year", "years", "expected"),
    [
        pytest.param(2023, {2020, 2022, 2024}, 2024, id="a-tie-goes-to-the-later-year"),
        pytest.param(2024, {2020, 2024}, 2024, id="a-year-we-hold-meets-itself"),
        pytest.param(2020, {2020, 2024}, 2020, id="a-2020-row-stays-on-2020"),
        pytest.param(2023, {2020}, 2020, id="a-2020-only-table-falls-back-to-2020"),
    ],
)
def test_an_orbae_row_meets_the_nearest_of_our_years(
    year: int, years: set[int], expected: int
) -> None:
    assert prepare.get_nearest_year(year=year, years=years) == expected


@pytest.mark.parametrize(
    ("ours", "reference", "expected"),
    [
        pytest.param(
            [1, 2, 4, 3],
            [2, 1, 4, 3],
            0.5,
            id="beating-the-reference-scores-above-zero",
        ),
        pytest.param([1, 2, 4, 3], [1, 2, 4, 3], 0.0, id="matching-it-scores-zero"),
        # The national yield in every province, differing only by float noise
        pytest.param(
            [1, 2, 3, 4],
            [0.5, 0.5 + 1e-15, 0.5, 0.5 - 1e-15],
            1.0,
            id="a-constant-reference-ranks-nothing",
        ),
    ],
)
def test_a_skill_score_is_what_the_ranking_adds_to_its_reference(
    ours: list[float], reference: list[float], expected: float
) -> None:
    theirs = pandas.Series([1.0, 2.0, 3.0, 4.0])
    skill = prepare.get_skill_score(
        rank_correlation=prepare.get_rank_correlation(
            left=pandas.Series(ours), right=theirs
        ),
        reference_rank_correlation=prepare.get_rank_correlation(
            left=pandas.Series(reference), right=theirs
        ),
    )
    assert skill == pytest.approx(expected)


def test_a_reference_that_ranks_perfectly_leaves_no_score() -> None:
    assert math.isnan(
        prepare.get_skill_score(rank_correlation=1.0, reference_rank_correlation=1.0)
    )


def test_leg_totals_keep_dropped_out_of_the_total_and_the_direct_leg_out_of_the_world() -> (
    None
):
    """DROPPED carries a total and no pools, so summing it into TOTAL would count conversions no
    commodity is charged with; and the direct leg is US-only, so a world total for it would be the
    USA's."""
    pools = dict.fromkeys(prepare.POOL_TO_COLUMN.values(), 1.0)
    rows = [
        (iso_3166, methodology, commodity_id, emissions_mt, row_pools)
        for iso_3166, methodology in (
            ("USA", schema.STATISTICAL),
            ("XAA", schema.STATISTICAL),
            ("USA", schema.JURISDICTIONAL_DIRECT),
        )
        for commodity_id, emissions_mt, row_pools in (
            (56, 4.0, pools),
            (-1, 10.0, dict.fromkeys(pools, 0.0)),
        )
    ]
    table = pandas.DataFrame.from_records(
        [
            {
                "admin_id": iso_3166,
                "admin_level": schema.NATIONAL,
                "assessment_year": schema.ASSESSMENT_YEAR,
                "commodity_id": commodity_id,
                "methodology": methodology,
                "emissions_mt": emissions_mt,
            }
            | row_pools
            for iso_3166, methodology, commodity_id, emissions_mt, row_pools in rows
        ]
    ).set_index(list(schema.CANONICAL_KEY))
    totals = prepare.get_leg_totals(table=table)
    assert totals.loc[("USA", schema.EmissionPool.TOTAL), schema.STATISTICAL] == 4.0
    assert totals.loc[("USA", schema.EmissionPool.DROPPED), schema.STATISTICAL] == 10.0
    assert (
        totals.loc[(schema.WORLD, schema.EmissionPool.TOTAL), schema.STATISTICAL] == 8.0
    )
    assert pandas.isna(
        totals.loc[
            (schema.WORLD, schema.EmissionPool.TOTAL), schema.JURISDICTIONAL_DIRECT
        ]
    )


def test_an_xlsx_value_lands_in_its_column_when_a_cell_before_it_is_empty(
    tmp_path: pathlib.Path,
) -> None:
    """A row leaves an empty cell out rather than leaving a gap, so reading values by position would
    shift every one after it into the wrong column. The sheet is found by name, through a target
    given relative to `xl/`, past a sheet whose target is absolute."""
    namespace = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    relationships = (
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    )
    path = tmp_path / "workbook.xlsx"
    with zipfile.ZipFile(file=path, mode="w") as archive:
        archive.writestr(
            "xl/sharedStrings.xml",
            f"<sst {namespace:s}><si><t>Area</t></si><si><t>Y2017</t></si>"
            "<si><t>Note</t></si><si><r><t>Pa</t></r><r><t>raguay</t></r></si></sst>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            "<Relationships><Relationship Id='rId1' Target='/xl/worksheets/sheet1.xml'/>"
            "<Relationship Id='rId2' Target='worksheets/sheet2.xml'/></Relationships>",
        )
        archive.writestr(
            "xl/workbook.xml",
            f"<workbook {namespace:s} {relationships:s}><sheets>"
            "<sheet name='Other' sheetId='1' r:id='rId1'/>"
            "<sheet name='Wanted' sheetId='2' r:id='rId2'/></sheets></workbook>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f"<worksheet {namespace:s}><sheetData><row r='1'><c r='A1' t='s'><v>2</v></c></row>"
            "</sheetData></worksheet>",
        )
        archive.writestr(
            "xl/worksheets/sheet2.xml",
            f"<worksheet {namespace:s}><sheetData>"
            "<row r='1'><c r='A1' t='s'><v>0</v></c><c r='B1' t='s'><v>1</v></c>"
            "<c r='C1' t='s'><v>2</v></c></row>"
            "<row r='2'><c r='A2' t='s'><v>3</v></c><c r='C2'><v>4.5</v></c></row>"
            "</sheetData></worksheet>",
        )
    assert list(prepare.iter_xlsx_rows(path=path, sheet_name="Wanted")) == [
        {"Area": "Paraguay", "Note": "4.5"}
    ]


def test_calue_ranks_its_negative_countries_and_leaves_out_its_empty_ones() -> None:
    """A flux below zero is a statement CALUE makes and ranks last; a zero is a country it says
    nothing about, as it says nothing about Taiwan. Here the zero country would reverse the ordering
    if it were ranked, and the negative one is what puts the agreement under the floor. Every country
    has the same hectares, so the reference ranks nothing and the skill score is the rank itself."""
    calue = pandas.DataFrame.from_records(
        [
            {
                "iso_3166": iso_3166,
                "process": prepare.CalueProcess.LUC_PASTURE,
                "tonnes": tonnes,
            }
            for iso_3166, tonnes in (
                ("XAA", 3.0),
                ("XAB", 2.0),
                ("XAC", -1.0),
                ("XAD", 0.0),
            )
        ]
    )
    comparable = pandas.DataFrame.from_records(
        [
            {
                "methodology": schema.STATISTICAL,
                "admin_id": admin_id,
                "commodity_id": 867,
                "process": prepare.CalueProcess.LUC_PASTURE,
                "luc_only_tonnes": tonnes,
                "commodity_hectares": 1.0,
            }
            for admin_id, tonnes in (
                ("XAA", 1.0),
                ("XAB", 2.0),
                ("XAC", 3.0),
                ("XAD", 9.0),
            )
        ]
    )
    agreement = prepare.get_calue_agreement(
        calue=calue,
        comparable=comparable,
        harvested=pandas.DataFrame(columns=["iso_3166", "harvested_hectares"]),
    )
    (row,) = agreement.to_dict("records")
    assert row["countries"] == 3
    assert row["rank_correlation"] == -1.0
    assert row["skill_score"] == -1.0
    (finding,) = prepare.get_calue_findings(agreement=agreement)
    assert finding.affected_rows == 3


def test_wri_crop_treatment_groups_every_crop_by_its_map() -> None:
    emissions = pandas.DataFrame(
        {
            "crop_name": ["MAIZ", "OILP", "CNUT", "REST", "MAIZ"],
            "deforestation_tonnes": [1.0, 2.0, 3.0, 4.0, 100.0],
            "year": [prepare.REFERENCE_YEAR] * 4 + [prepare.REFERENCE_YEAR + 1],
        }
    )
    crop_treatment = prepare.get_wri_crop_treatment(emissions=emissions)
    assert crop_treatment["tonnes"].to_dict() == {
        schema.CropTreatment.CROPLAND_MAP: 1.0,
        schema.CropTreatment.OIL_PALM_MAP: 2.0,
        schema.CropTreatment.COCOA_COFFEE_MAPS: 0.0,
        schema.CropTreatment.NO_MAP: 3.0,
        schema.CropTreatment.WRI_CATCH_ALL: 4.0,
    }
    assert crop_treatment["share"].sum() == pytest.approx(1.0)


def test_the_dropped_share_divides_by_charged_plus_dropped() -> None:
    leg_totals = pandas.DataFrame(
        {schema.STATISTICAL: [1.0, 3.0]},
        index=pandas.MultiIndex.from_tuples(
            [
                (schema.WORLD, schema.EmissionPool.TOTAL),
                (schema.WORLD, schema.EmissionPool.DROPPED),
            ],
            names=["scope", "pool"],
        ),
    )
    shares = prepare.get_dropped_shares(leg_totals=leg_totals)
    assert shares.loc[schema.WORLD, schema.STATISTICAL] == 0.75
