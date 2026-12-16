"""Rendering and provenance checks that a real run cannot make for us.

What these have in common is that the failure is invisible in the output. The report is Markdown, so
a malformed cell is not an error -- it renders as a broken table nobody notices -- and a body that
overruns GitHub's limit is not an error either, it is silently truncated. So: a pipe that ends a cell
early, an empty table reading as agreement, a shape-only ratio indistinguishable from a level, and a
control checked with the wrong arithmetic.
"""

import pandas
import pytest

from validation import report, schema, targets
from validation.__tests__ import fixture


def test_a_pipe_in_a_cell_is_escaped() -> None:
    """Every provincial jurisdiction_name looks like "Angola | Bengo", which would end the cell."""
    table = report.format_markdown_table(
        headers=("Jurisdiction", "ratio"), rows=[["Angola | Bengo", "0.400"]]
    )
    row = table.splitlines()[-1]
    assert row == r"| Angola \| Bengo | 0.400 |"
    # Three cells, not four: the escape is what keeps the row the width of its header.
    assert row.count(" | ") == len(("Jurisdiction", "ratio")) - 1


def test_an_empty_table_says_so() -> None:
    """A header with no body reads as "nothing wrong" rather than "nothing measured"."""
    assert report.format_markdown_table(headers=("a", "b"), rows=[]) == "_(no rows)_"


def test_a_missing_value_renders_as_a_dash() -> None:
    assert report.format_number(None) == "—"
    assert report.format_number(float("nan")) == "—"
    assert report.format_number(0.4) == "0.400"


@pytest.mark.parametrize(
    ("slug", "fires"),
    (
        pytest.param(
            "control-xaf-236-sluc_over_orbae",
            False,
            id="0.057-in-skill-units-is-inside-the-0.10-band",
        ),
        pytest.param(
            "control-xag-236-sluc_over_orbae",
            True,
            id="0.243-is-outside-it-under-either-arithmetic",
        ),
        pytest.param(
            "control-xaa-56-sluc_over_wri",
            False,
            id="a-ratio-within-its-relative-band",
        ),
        pytest.param(
            "control-xab-236-sluc_over_wri",
            True,
            id="and-one-well-outside-it",
        ),
    ),
)
def test_a_control_fires_by_the_arithmetic_its_statistic_implies(
    slug: str, fires: bool
) -> None:
    """A relative band makes the weakest-agreeing control the twitchiest, which is backwards.

    XAF is the row where the two arithmetics disagree: +0.443 to +0.500 is 0.057 in skill units,
    inside the 0.10 band, but 12.9% of the baseline, so a relative test fires on it and an absolute
    one must not. `schema.Statistic` promises a skill score is never "tolerance-checked as though it
    were a ratio"; this is the row that holds that promise.
    """
    fired = {
        finding.slug
        for finding in report.get_control_findings(
            comparisons=fixture.get_comparisons()
        )
    }
    assert (slug in fired) is fires


def test_a_control_whose_anchors_moved_is_advisory_not_a_defect() -> None:
    """A moved yardstick is not a moved pipeline, and calling it a DEFECT books one as the other.

    XAH is 0.900 against a baseline of 0.443 -- far outside any tolerance -- so if the anchor
    version were ignored it would be the loudest DEFECT in the fixture.
    """
    findings = {
        finding.slug: finding
        for finding in report.get_control_findings(
            comparisons=fixture.get_comparisons()
        )
    }
    assert "control-xah-236-sluc_over_orbae" not in findings
    stale = findings["stale-baseline-xah-236-sluc_over_orbae"]
    assert stale.severity == schema.Severity.ADVISORY
    assert fixture.SUPERSEDED_SOURCE_VERSION in stale.message


def test_every_pattern_only_row_is_labelled_as_shape_and_not_level() -> None:
    """A shape-only ratio and a level one are the same number; only the column separates them.

    Asserted over the whole table rather than one row, because labelling most of them is the same
    failure as labelling none: a reader who finds the column trustworthy reads every unlabelled row
    as a level.
    """
    comparisons = fixture.get_comparisons()
    # Every invented country is XA-something, which is what distinguishes a body row from the
    # header and the alignment row without parsing the table.
    rows = [
        line
        for line in report.render_comparisons(comparisons=comparisons).splitlines()
        if line.startswith("| XA")
    ]
    assert len(rows) == len(comparisons)
    assert len([line for line in rows if "| pattern_only |" in line]) == int(
        (comparisons["comparability"] == schema.Comparability.PATTERN_ONLY).sum()
    )
    # One pair, two pools: WRI publishes no production at the provincial grain, so the per-kg
    # factor carries shape while the rollup carries level. The label is the only difference.
    (shape,) = [
        line for line in rows if line.startswith("| XAC Oil palm fruit | forest |")
    ]
    (level,) = [
        line for line in rows if line.startswith("| XAC Oil palm fruit | total |")
    ]
    assert "| pattern_only |" in shape
    assert "| level |" in level
    # And the rollup carries its coverage, because 62% of a country on our own provincial weights
    # is not the anchor's published national figure.
    assert "| rolled_up (62%) |" in level


def test_the_document_leads_with_findings_before_tables() -> None:
    """A table invites a conclusion the findings may already have disqualified, so order matters."""
    document = report.render(
        comparisons=fixture.get_comparisons(),
        uncompared=fixture.get_uncompared_targets(),
    )
    for earlier, later in (
        ("### Findings", "### Comparisons"),
        ("### Comparisons", "### Coverage"),
    ):
        assert document.index(earlier) < document.index(later), (
            f"{earlier} after {later}"
        )


def test_coverage_names_the_targets_no_anchor_covered() -> None:
    """Silence is not agreement; an omitted target reads as a checked one."""
    document = report.render(
        comparisons=fixture.get_comparisons(),
        uncompared=fixture.get_uncompared_targets(),
    )
    assert "XAE-15" in document


def test_the_size_note_appears_only_past_the_limit() -> None:
    """GitHub truncates an over-long body silently, so the boundary is the whole behaviour."""
    assert report.get_size_note(document="x" * report.PULL_REQUEST_BODY_LIMIT) == ""
    over = "x" * (report.PULL_REQUEST_BODY_LIMIT + 1)
    note = report.get_size_note(document=over)
    # Both numbers: the note is only actionable if it says how far over the document is.
    assert f"{len(over):,d}" in note
    assert f"{report.PULL_REQUEST_BODY_LIMIT:,d}" in note


def test_a_blocking_finding_cannot_be_buried_under_a_larger_advisory() -> None:
    """Severity first, then magnitude: an advisory worth 90 Mt still sorts below a blocking one."""

    def get_finding(
        slug: str, severity: schema.Severity, magnitude: float | None
    ) -> schema.Finding:
        return schema.Finding(
            confidence=schema.Confidence.HIGH,
            magnitude_tonnes=magnitude,
            message="Invented",
            severity=severity,
            slug=slug,
        )

    rendered = report.render_findings(
        findings=[
            get_finding("big-advisory", schema.Severity.ADVISORY, 9.0e7),
            get_finding("small-blocking", schema.Severity.BLOCKING, 1.0e6),
            get_finding("big-blocking", schema.Severity.BLOCKING, 5.0e7),
            get_finding("unsized-defect", schema.Severity.DEFECT, None),
        ]
    )
    assert [
        line.split("**")[1] for line in rendered.splitlines() if line.startswith("- `")
    ] == ["big-blocking", "small-blocking", "unsized-defect", "big-advisory"]


def test_an_armed_control_that_reached_no_row_is_not_silent() -> None:
    """A guard that did not fire and one that held are the same absence in the document.

    Every armed control but one is given a row here, so the finding has to name that one and stay
    quiet about the rest -- both halves of the check, since reporting all of them always would be
    as uninformative as reporting none.
    """
    armed = [control for control in targets.iter_controls() if control.is_frozen]
    missing, *rest = armed
    (finding,) = report.get_unevaluated_control_findings(
        comparisons=pandas.DataFrame.from_records(
            data=[
                {
                    "iso_3166": control.target.iso_3166,
                    "commodity_id": control.target.commodity_id,
                    "measure": control.measure,
                    "statistic": control.statistic,
                    "ratio": 1.0,
                }
                for control in rest
            ]
        )
    )
    assert finding.severity == schema.Severity.ADVISORY
    assert finding.affected_rows == 1
    assert finding.affected_iso_3166s == (missing.target.iso_3166,)
    assert missing.target.slug in finding.message


def test_the_summary_counts_a_stale_control_as_neither_holding_nor_moved() -> None:
    """Of the fixture's five controls two moved and one was frozen against superseded anchors."""
    crop_treatment = pandas.DataFrame(
        {"share": 0.2, "tonnes": 1e6}, index=list(schema.CropTreatment)
    )
    summary = report.render_summary(
        agreement=pandas.DataFrame(
            {
                "methodology": [schema.STATISTICAL, schema.JURISDICTIONAL_DIRECT_PROXY],
                "per_harvested_hectare": [True, True],
                "skill_score": [0.25, 0.4],
            }
        ),
        comparisons=fixture.get_comparisons(),
        crop_treatment=crop_treatment,
        dropped_shares=pandas.DataFrame(
            {schema.STATISTICAL: [0.5], schema.JURISDICTIONAL_DIRECT_PROXY: [0.5]},
            index=[schema.WORLD],
        ),
    )
    assert (
        "Of 5 controls, 2 hold their frozen values, 2 moved, and 1 could not" in summary
    )
