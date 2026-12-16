"""Render the comparisons into Markdown: what broke, what disagrees, and what went unchecked.

Every filter, rescale, factorization and rollup has already happened in `prepare`, so a section here
is a pivot plus a caption. Nothing in this module reads a file or computes a quantity; if a renderer
needs a number that is not in its arguments, the number belongs in `prepare`.

Two ordering choices matter more than they look.

Findings come before tables, sorted by severity then magnitude, because a table invites the reader
to draw a conclusion the findings may have already disqualified.

Coverage comes last but is not optional. A report that silently omits the targets no anchor covered
reads as though it checked them, and an empty cell is indistinguishable from agreement unless
something says otherwise.

Sections are individually renderable so a slice can be pasted into a PR description: GitHub caps a
body at 65,536 characters, and the full set over provincial rows will exceed it. No HTML and no
footnote syntax, both unreliable there.
"""

import typing

import pandas

from validation import schema, targets

# GitHub's pull-request body limit. Exceeding it truncates silently, which is worse than refusing.
PULL_REQUEST_BODY_LIMIT = 65_536


def format_number(value: float | None, precision: int = 3) -> str:
    if value is None or pandas.isna(value):
        return "—"
    return f"{value:.{precision}f}"


def escape_cell(value: str) -> str:
    """Escape a pipe, which would otherwise end the cell and break the row.

    Not hypothetical: every provincial `jurisdiction_name` is of the form "Angola | Bengo", so any
    table naming a province emits broken markdown without this. `tabulate` does not escape them
    either, so reaching for a library would not have covered it.
    """
    return value.replace("|", "\\|")


def format_markdown_table(headers: tuple[str, ...], rows: list[list[str]]) -> str:
    """A table, or an honest note that there was nothing to put in one.

    An empty table renders as a header with no body, which reads as "nothing wrong" rather than
    "nothing measured", so the two are distinguished here.
    """
    if not rows:
        return "_(no rows)_"
    alignments = ["---" if index == 0 else "--:" for index in range(len(headers))]
    return "\n".join(
        [
            "| " + " | ".join(escape_cell(value=header) for header in headers) + " |",
            "| " + " | ".join(alignments) + " |",
            *[
                "| " + " | ".join(escape_cell(value=value) for value in row) + " |"
                for row in rows
            ],
        ]
    )


def get_control_findings(comparisons: pandas.DataFrame) -> list[schema.Finding]:
    """A finding per control that has moved beyond tolerance from its frozen baseline.

    Controls fire against `baseline` only. An inherited figure is a sanity check applied when the
    baseline is set, not a threshold; see `targets.Control`.

    Three outcomes, not two. A control with no baseline is carried rather than armed and is filtered
    out here. One whose anchors have moved since it was frozen is ADVISORY: its baseline describes a
    different yardstick, so the movement cannot be attributed, and calling that a DEFECT would book
    an anchor revision as a change in our own pipeline. Only a control measured against the anchors
    it was frozen against can produce a DEFECT -- and a measure with no external term skips that
    check entirely, having no yardstick that could have moved.

    How far a control has moved depends on what its baseline is. A RATIO is compared relatively,
    having no natural scale. A SKILL_SCORE is compared absolutely, being on a scale of its own where 1
    is a perfect ranking: dividing by the baseline would make the weakest-scoring control the
    twitchiest -- at +0.443 a relative 10% fires on a move of 0.044 where +0.886 tolerates 0.089 --
    and a baseline near zero would fire on noise. A control with no skill score this run, its
    reference already ranking perfectly, is left to `get_unevaluated_control_findings`. `schema.Statistic` exists to keep the two apart, and it is read
    strictly so that a row which cannot say which it is fails rather than defaulting to the ratio
    arithmetic.
    """
    controls = comparisons[
        comparisons["is_control"]
        & comparisons["baseline"].notna()
        & comparisons["ratio"].notna()
    ]
    findings = []
    for row in controls.to_dict("records"):
        value, baseline = float(row["ratio"]), float(row["baseline"])
        tolerance = float(row["tolerance"])
        frozen_against, ran_against = (
            str(row["baseline_source_version"]),
            str(row["source_version"]),
        )
        if row["measure"].is_anchored and frozen_against != ran_against:
            # Not a DEFECT: nothing is wrong, the yardstick is simply a different one, and reading
            # the movement would book an anchor revision as a change in our pipeline.
            findings.append(
                schema.Finding(
                    affected_iso_3166s=(str(row["iso_3166"]),),
                    affected_rows=1,
                    confidence=schema.Confidence(row["confidence"]),
                    message=(
                        f"{row['iso_3166']!s} {row['commodity_name']!s} {row['measure'].name:s} "
                        f"is frozen against {frozen_against:s} but this run read {ran_against:s}, so "
                        f"its baseline of {baseline:.3f} describes a different yardstick and the "
                        f"movement to {value:.3f} cannot be attributed. Re-freeze it against the "
                        "current anchors rather than reading it"
                    ),
                    severity=schema.Severity.ADVISORY,
                    slug=(
                        f"stale-baseline-{str(row['iso_3166']).lower():s}"
                        f"-{int(row['commodity_id']):d}"
                        f"-{row['measure'].name.lower():s}"
                    ),
                )
            )
            continue
        # pandas does not preserve enum identity through a frame, so restore it from the value.
        statistic = schema.Statistic(row["statistic"])
        match statistic:
            case schema.Statistic.RATIO:
                movement = abs(value - baseline) / abs(baseline)
                moved = f"{movement:.1%} away with a tolerance of {tolerance:.0%}"
                addendum = ""
            case schema.Statistic.SKILL_SCORE:
                movement = abs(value - baseline)
                moved = (
                    f"{movement:.3f} away in skill units with a tolerance of "
                    f"{tolerance:.3f}"
                )
                addendum = (
                    ". This one holds a skill score rather than a ratio, so the movement is in "
                    "how far the ordering across jurisdictions beats our hectares alone, not in a "
                    "magnitude"
                )
            case _:
                typing.assert_never(statistic)
        if movement <= tolerance:
            continue
        findings.append(
            schema.Finding(
                affected_iso_3166s=(str(row["iso_3166"]),),
                affected_rows=1,
                confidence=schema.Confidence(row["confidence"]),
                message=(
                    f"{row['iso_3166']!s} {row['commodity_name']!s} {row['measure'].name:s} "
                    f"is {value:.3f} against a baseline of {baseline:.3f}, {moved:s}. A control "
                    "moved, so something changed that was not supposed to" + addendum
                ),
                severity=schema.Severity.DEFECT,
                slug=(
                    f"control-{str(row['iso_3166']).lower():s}-{int(row['commodity_id']):d}"
                    f"-{row['measure'].name.lower():s}"
                ),
            )
        )
    return findings


def get_unevaluated_control_findings(
    comparisons: pandas.DataFrame,
) -> list[schema.Finding]:
    """Armed controls no comparison reached or scored, so an unfired guard is not read as one that
    held. A skill score is missing where its reference already ranks perfectly.

    `get_control_findings` reads the expectation attached to a row, so a control whose row was never
    built is not read at all. `prepare.get_uncompared_targets` does not cover it either: that is
    keyed on the target, and a target keeps its place in the tables on whichever of its measures
    was compared, while the controls on its others say nothing at all.

    ADVISORY, and one finding for all of them. Why a control did not fire is a question the coverage
    section already answers -- its country was not in the table, or no anchor reached the pair --
    and neither is evidence that anything is wrong. That is the same reason a control whose anchors
    moved is ADVISORY rather than a DEFECT.
    """
    evaluated = {
        (row["iso_3166"], row["commodity_id"], row["measure"], row["statistic"])
        for row in comparisons[comparisons["ratio"].notna()].to_dict("records")
    }
    unevaluated = [
        control
        for control in targets.iter_controls()
        if control.is_frozen
        and (
            control.target.iso_3166,
            control.target.commodity_id,
            control.measure,
            control.statistic,
        )
        not in evaluated
    ]
    if not unevaluated:
        return []
    return [
        schema.Finding(
            affected_iso_3166s=tuple(
                sorted({control.target.iso_3166 for control in unevaluated})
            ),
            affected_rows=len(unevaluated),
            confidence=schema.Confidence.HIGH,
            message=(
                f"{len(unevaluated):d} armed control(s) guarded nothing this run, no comparison "
                "having reached them: "
                + ", ".join(
                    f"{control.target.slug:s} {control.measure.name:s}"
                    for control in unevaluated
                )
                + ". Their silence is not agreement"
            ),
            severity=schema.Severity.ADVISORY,
            slug="unexercised-controls",
        )
    ]


def render_findings(findings: list[schema.Finding]) -> str:
    """Severity first, then magnitude, so a blocking result cannot be buried under advisories."""
    if not findings:
        return "### Findings\n\n_None._"
    ordered = sorted(
        findings,
        key=lambda finding: (
            list(schema.Severity).index(finding.severity),
            -(finding.magnitude_tonnes or 0.0),
        ),
    )
    lines = []
    for finding in ordered:
        magnitude = (
            f" [{finding.magnitude_tonnes / schema.TONNES_PER_MEGATONNE:,.1f} Mt]"
            if finding.magnitude_tonnes
            else ""
        )
        lines.append(
            f"- `{finding.severity.marker:s}` **{finding.slug:s}**{magnitude:s} "
            f"(confidence {finding.confidence.name.lower():s}) — {finding.message:s}"
        )
    return "### Findings\n\n" + "\n".join(lines)


def render_comparisons(comparisons: pandas.DataFrame) -> str:
    """The target rows in full, and everything else summarised by measure.

    `comparisons` reaches well beyond the chosen set -- every country where an anchor and our `trace`
    table happen to overlap -- and tabulating all of it costs more characters than a pull-request body
    holds. The chosen pairs are what the report is about, so those are listed; the rest is a
    distribution per measure rather than nothing, because a row that is silently dropped reads as a
    row that was never computed.

    `comparability` and `aggregation` are columns rather than footnotes because a `PATTERN_ONLY`
    ratio and a `LEVEL` one look identical otherwise, and a rollup on our own weights is not the
    anchor's published figure.
    """
    on_target = comparisons[comparisons["is_target"]]
    rows = [
        [
            f"{row['iso_3166']!s} {row['commodity_name']!s}",
            str(row["emission_pool"]),
            str(row["measure"].name),
            str(row["statistic"]),
            format_number(float(row["ratio"]), 3),
            format_number(
                None if pandas.isna(row["baseline"]) else float(row["baseline"]), 3
            ),
            format_number(precision=3, value=float(row["rank_correlation"])),
            format_number(precision=3, value=float(row["reference_rank_correlation"])),
            str(row["comparability"]),
            str(row["aggregation"])
            + (
                f" ({float(row['coverage_fraction']):.0%})"
                if row["aggregation"] == schema.Aggregation.ROLLED_UP
                else ""
            ),
            format_number(row["anchor_deforestation_share"], 3),
            schema.Confidence(row["confidence"]).name.lower(),
        ]
        for row in on_target.sort_values(
            ["iso_3166", "commodity_name", "emission_pool"]
        ).to_dict("records")
    ]
    rest = comparisons[~comparisons["is_target"]]
    # Iterated over the distinct (measure, statistic) pairs rather than grouped, because a groupby
    # key types as Hashable and a measure carries the name this table is sorted and labeled by. The
    # statistic is part of the key because one measure can carry a ratio and a rank.
    summary = []
    for measure, statistic in sorted(
        set(zip(rest["measure"], rest["statistic"], strict=True)),
        key=lambda pair: (pair[0].name, pair[1]),
    ):
        group = rest[(rest["measure"] == measure) & (rest["statistic"] == statistic)]
        summary.append(
            [
                f"{measure.name:s} ({statistic!s})",
                f"{len(group):d}",
                format_number(float(group["ratio"].median()), 3),
                format_number(float(group["ratio"].quantile(0.1)), 3),
                format_number(float(group["ratio"].quantile(0.9)), 3),
            ]
        )
    return "\n\n".join(
        [
            f"### Comparisons — {len(on_target):d} rows over "
            f"{len(set(zip(on_target['iso_3166'], on_target['commodity_id'], strict=True))):d} "
            "chosen pairs",
            format_markdown_table(
                headers=(
                    "Target",
                    "Pool",
                    "Measure",
                    "statistic",
                    "value",
                    "baseline",
                    "rank",
                    "hectares alone",
                    "comparability",
                    "aggregation",
                    "deforestation share",
                    "confidence",
                ),
                rows=rows,
            ),
            "_`pattern_only` rows have no production at the provincial grain, so they carry shape "
            "and not level. A `skill_score` row's value is how far our rank correlation beats "
            "the same ranking with our hectares in place of our emissions: 1 is a perfect "
            "ranking, 0 no better than area alone, and its baseline moves in skill units. "
            "`rank` and `hectares alone` are the two rank correlations it is made from. "
            "`rolled_up` rows use our provincial "
            "weights over the coverage shown, so they are not the anchor's own national figure — "
            "the difference between the two is itself a measurement. `deforestation share` is how much of "
            "the crop's harvested area WRI treats as deforestation-linked; above 1.0 the anchor "
            "contradicts itself, since a crop cannot be grown on more land than it is harvested "
            "from._",
            f"#### The other {len(rest):d} comparisons, which reach beyond the chosen set",
            format_markdown_table(
                headers=("Measure", "rows", "median", "p10", "p90"), rows=summary
            ),
            "_These are every pair where an anchor and the `trace` table happen to overlap. They are not "
            "targets and carry no expectation, but they are what a chosen pair's figure should be "
            "read against — a control at the median of its own measure is a different claim from "
            "one in the tail._",
        ]
    )


def render_coverage(
    comparisons: pandas.DataFrame, uncompared: targets.UncomparedTargets
) -> str:
    """What was not checked, which an empty cell cannot say for itself."""
    lines = [
        f"- {len(comparisons):d} comparison(s) over "
        f"{comparisons['iso_3166'].nunique():d} countries.",
        f"- {int(comparisons['is_target'].sum()):d} of them are targets.",
    ]
    if uncompared.unanchored:
        lines.append(
            f"- **{len(uncompared.unanchored):d} target(s) had no anchor at all**: "
            + ", ".join(target.slug for target in uncompared.unanchored)
            + ". Their country is in the `trace` table, so the silence is the anchors' and not "
            "ours, and it is not agreement."
        )
    if uncompared.not_in_table:
        lines.append(
            f"- **{len(uncompared.not_in_table):d} target(s) are not in the `trace` table**: "
            + ", ".join(target.slug for target in uncompared.not_in_table)
            + ". Whether an anchor covers them is unknown until a `trace` run includes their "
            "country."
        )
    pattern_only = int(
        (comparisons["comparability"] == schema.Comparability.PATTERN_ONLY).sum()
    )
    if pattern_only:
        lines.append(
            f"- {pattern_only:d} comparison(s) are shape-only and must not be read as levels."
        )
    lines.append(
        "- Grassland and peat have no external anchor in any run: WRI is forest-only, Orbae "
        "is defective on both, and our carbon densities are the datasets we would check "
        "against. Those pools can be sized, never confirmed."
    )
    return "### Coverage\n\n" + "\n".join(lines)


def render_anchor_emissions(
    deforestation: pandas.DataFrame,
    findings: list[schema.Finding],
    scope_ratios: pandas.Series,
    stability: pandas.DataFrame,
) -> str:
    """WRI measured against itself, which is all an emissions section can do without our figures.

    Three facts, none needing a number of ours. The reporting-year spread bounds what a comparison
    against WRI can resolve while the year is unpinned; the scope ratio removes any guessing about
    which gas basis an outside figure used; and the deforestation share is a share against a share,
    which is what our expansion share should be compared against once it exists.
    """
    quantiles = [0.5, 0.9, 0.99]
    rows = [
        [
            "WRI reporting-year spread, max/min over 2020-2024",
            *[
                format_number(float(stability["spread"].quantile(q)), 2)
                for q in quantiles
            ],
        ],
        [
            "CO2e / CO2, same country, crop and year",
            *[format_number(float(scope_ratios.quantile(q)), 4) for q in quantiles],
        ],
        [
            "deforestation-linked share of harvested area",
            *[
                format_number(
                    float(deforestation["deforestation_share"].quantile(q)), 3
                )
                for q in quantiles
            ],
        ],
    ]
    return "\n\n".join(
        [
            "### WRI against itself",
            format_markdown_table(headers=("Measure", "p50", "p90", "p99"), rows=rows),
            render_findings(findings=findings),
            "_The spread is WRI's own five reporting years for one country and crop. Those are a "
            "series rather than five estimates of one quantity -- each column slides the LSRS "
            "20-year window forward over both the loss series and the production denominator -- so "
            "the spread is the price of leaving the reporting year unpinned, and the ceiling on "
            "what any sLUC/WRI comparison can resolve without pinning it._",
        ]
    )


def render_eligible(
    eligible: pandas.DataFrame, findings: list[schema.Finding], show: int
) -> str:
    """The eligible shortlist and the figures to choose from -- not a chosen set.

    Ordered by the anchor's own deforestation figure, so the table reads top-down. The choosing
    happens in `data/targets.json`, where each pair carries a written reason.
    """
    rows = [
        [
            f"{row['iso_3166']!s} {row['commodity_name']!s}",
            f"{float(row['deforestation_tonnes']) / schema.TONNES_PER_MEGATONNE:,.2f}",
            f"{float(row['production_kg']) / schema.KG_PER_TONNE / 1e6:,.2f}",
            "".join(
                marker
                for marker, present in (
                    ("P", row["is_perennial"]),
                    ("D", row["is_decomposed_group_crop"]),
                )
                if present
            )
            or "\u2014",
            f"{int(row['provincial_units']):d} / {float(row['area_coverage']):.0%}",
        ]
        for row in eligible.head(show).to_dict("records")
    ]
    return "\n\n".join(
        [
            f"### Eligible pairs \u2014 {len(eligible):d} passed E1\u2013E4, "
            f"largest {min(show, len(eligible)):d} by WRI deforestation",
            format_markdown_table(
                headers=(
                    "Pair",
                    "WRI deforestation (Mt)",
                    "production (Mt)",
                    "flags",
                    "provinces / area",
                ),
                rows=rows,
            ),
            render_findings(findings=findings),
            "_`P` a woody perennial with no destination layer of its own; "
            "`D` a crop "
            "MapSPAM decomposes rather than observes. This is a shortlist to choose from, not a "
            "selected set \u2014 see `data/targets.json` for what was chosen and why._",
        ]
    )


def format_megatonnes(tonnes: float) -> str:
    if pandas.isna(tonnes):
        return "—"
    return f"{tonnes / schema.TONNES_PER_MEGATONNE:,.1f}"


def format_share(share: float) -> str:
    if pandas.isna(share):
        return "—"
    return f"{share:.0%}"


def render_totals(
    dropped_shares: pandas.DataFrame,
    iso_3166s: tuple[str, ...],
    leg_totals: pandas.DataFrame,
    outside: pandas.DataFrame,
) -> str:
    """Each leg's totals by pool beside published totals: the world and the USA in full, and every
    target country against FAOSTAT.

    Scope beside every figure rather than a ratio, and no findings: no ratio here is expected to hold
    still, so none is a control.
    """
    legs = (
        schema.STATISTICAL,
        schema.JURISDICTIONAL_DIRECT_PROXY,
        schema.JURISDICTIONAL_DIRECT,
    )
    pools = (
        schema.EmissionPool.FOREST,
        schema.EmissionPool.GRASSLAND,
        schema.EmissionPool.PEATLAND_CONVERSION,
        schema.EmissionPool.PEATLAND_OCCUPATION,
        schema.EmissionPool.TOTAL,
        schema.EmissionPool.DROPPED,
    )
    ours = leg_totals.reindex(
        columns=list(legs),
        index=pandas.MultiIndex.from_product(
            # The USA is in the first table whether or not a target names it
            [list(dict.fromkeys([schema.WORLD, "USA", *iso_3166s])), list(pools)]
        ),
    )
    whole = [
        [
            str(scope),
            str(pool),
            *[format_megatonnes(tonnes=ours[leg][(scope, pool)]) for leg in legs],
            "; ".join(
                f"{format_megatonnes(tonnes=float(row['tonnes']))} {row['source']!s}, "
                f"{row['label']!s}"
                for row in outside[
                    (outside["scope"] == scope) & (outside["pool"] == pool)
                ].to_dict("records")
            )
            or "—",
        ]
        for scope in (schema.WORLD, "USA")
        for pool in pools
    ]
    faostat = (
        outside[outside["source"] == schema.Source.FAOSTAT]
        .set_index(["scope", "pool"])["tonnes"]
        .reindex(ours.index)
    )
    countries = [
        [
            iso_3166,
            *[
                format_megatonnes(tonnes=ours[leg][(iso_3166, pool)])
                for pool in (
                    schema.EmissionPool.FOREST,
                    schema.EmissionPool.DROPPED,
                    schema.EmissionPool.PEATLAND_OCCUPATION,
                )
                for leg in legs[:2]
            ],
            *[
                format_share(share=float(dropped_shares[leg][iso_3166]))
                for leg in legs[:2]
            ],
            format_megatonnes(
                tonnes=float(faostat[(iso_3166, schema.EmissionPool.FOREST)])
            ),
            format_megatonnes(
                tonnes=float(
                    faostat[(iso_3166, schema.EmissionPool.PEATLAND_OCCUPATION)]
                )
            ),
        ]
        for iso_3166 in (schema.WORLD, *iso_3166s)
    ]
    return "\n\n".join(
        [
            "### Totals against outside figures (Mt CO2e)",
            format_markdown_table(
                headers=("Scope", "Pool", "statistical", "proxy", "direct", "outside"),
                rows=whole,
            ),
            format_markdown_table(
                headers=(
                    "Country",
                    "forest, statistical",
                    "forest, proxy",
                    "dropped, statistical",
                    "dropped, proxy",
                    "occupation, statistical",
                    "occupation, proxy",
                    "dropped share, statistical",
                    "dropped share, proxy",
                    "FAOSTAT net forest conversion",
                    "FAOSTAT drained organic soils",
                ),
                rows=countries,
            ),
            "_Ours are 20 years of conversions linearly discounted, with weights summing to one, so at "
            "a steady clearing rate they compare to an annual flux weighted toward recent years; every "
            "outside figure is annual. FAOSTAT's net forest conversion and the Global Carbon Budget "
            "cover every cause of forest loss, so they sit beside our forest pool and what we drop "
            "together, not our forest pool alone. FAOSTAT's drained organic soils use IPCC defaults by "
            "climate zone, where our peatland occupation is one flat rate per hectare. Grassland has "
            "no outside figure but EPA's US one, and peatland conversion has none. The dropped share is "
            "what is dropped over what is charged plus what is dropped._",
        ]
    )


def render_calue(
    agreement: pandas.DataFrame,
    findings: list[schema.Finding],
    shares: pandas.DataFrame,
) -> str:
    """Each leg against CALUE: how each orders countries, then how each splits a country's crop
    emissions among CALUE's product groups.

    No controls: the ordering is guarded by its findings, and the split is a national harvested-area
    share, which a leg placing clearing within a country is expected to depart from.
    """
    leg_names = {
        schema.STATISTICAL: "statistical",
        schema.JURISDICTIONAL_DIRECT_PROXY: "proxy",
    }
    # Per harvested hectare first: there the ordering is not mostly size
    ranks = [
        [
            leg_names[row["methodology"]],
            str(row["process"])
            + (" per harvested hectare" if row["per_harvested_hectare"] else ""),
            f"{int(row['countries']):d}",
            format_number(precision=2, value=float(row["skill_score"])),
            format_number(precision=2, value=float(row["rank_correlation"])),
            format_number(precision=2, value=float(row["reference_rank_correlation"])),
            format_megatonnes(tonnes=float(row["ours_tonnes"])),
            format_megatonnes(tonnes=float(row["calue_tonnes"])),
        ]
        for row in agreement.sort_values(
            ["per_harvested_hectare", "process", "methodology"],
            ascending=[False, True, True],
        ).to_dict("records")
    ]
    split = [
        [
            f"{row['iso_3166']!s} {row['product_group']!s}",
            *[
                format_number(precision=2, value=float(row[column]))
                for column in (
                    schema.STATISTICAL,
                    schema.JURISDICTIONAL_DIRECT_PROXY,
                    schema.Source.CALUE,
                )
            ],
        ]
        for row in shares.reset_index().to_dict("records")
    ]
    return "\n\n".join(
        [
            "### Each leg against CALUE",
            render_findings(findings=findings),
            format_markdown_table(
                headers=(
                    "Leg",
                    "CALUE process",
                    "countries",
                    "skill",
                    "rank",
                    "hectares alone",
                    "ours (Mt)",
                    "CALUE (Mt)",
                ),
                rows=ranks,
            ),
            format_markdown_table(
                headers=("Country and product group", "statistical", "proxy", "CALUE"),
                rows=split,
            ),
            "_CALUE (Hong et al. 2021) is the BLUE bookkeeping model's 2017 flux from every past "
            "conversion, with regrowth on abandoned land kept apart and allocated to no product "
            '(Methods, "Distribution of land-use change emissions to products"), where ours are 20 '
            "years of conversions linearly discounted to 2020, so its cropland tonnes run several "
            "times ours and only the ordering of countries compares. Its US cropland level is mostly "
            "gross clearing in a land-use history that churns: US harvested crop area stays between "
            "96 and 105 Mha from 1990 to 2017, while CALUE's US cropland flux runs from 90 to 527 Mt, "
            "jumping from year to year after 2005, and its regrowth on abandoned US land grows to "
            "-541 Mt in 2017. With no net cropland expansion, the churn still charges crops for "
            "every hectare cleared, while the regrowth on the hectares abandoned is counted apart "
            "and charged to no crop. Its pasture flux is below zero in many "
            "countries, which rank last. Ours leave out peatland occupation, the proxy leg's fodder crops "
            "and what no commodity is charged with. The second table is each product group's share "
            "of a country's crop emissions, for the largest countries by CALUE's cropland clearing. "
            "CALUE splits that clearing by each country's harvested area and its pasture clearing "
            "by livestock head counts over density, pigs and chickens included. Its groups put seed "
            "cotton among oil crops; coffee, cocoa, tea and tobacco among spices; natural rubber "
            "among fibers; and nuts among pulses._",
        ]
    )


def render_summary(
    agreement: pandas.DataFrame,
    comparisons: pandas.DataFrame,
    crop_treatment: pandas.DataFrame,
    dropped_shares: pandas.DataFrame,
) -> str:
    """The report in four paragraphs that read whole without the rest of it."""
    share = {
        group: format_share(share=float(value))
        for group, value in crop_treatment["share"].items()
    }
    per_hectare = agreement[agreement["per_harvested_hectare"]].set_index(
        "methodology"
    )["skill_score"]
    skill = comparisons["statistic"] == schema.Statistic.SKILL_SCORE
    orbae = {
        measure: comparisons.loc[
            skill & (comparisons["measure"] == measure), "ratio"
        ].median()
        for measure in (
            targets.Measure.SLUC_OVER_ORBAE,
            targets.Measure.JDLUC_PROXY_OVER_ORBAE,
        )
    }
    controls = comparisons[
        comparisons["is_control"]
        & comparisons["baseline"].notna()
        & comparisons["ratio"].notna()
    ]
    severities = [
        finding.severity for finding in get_control_findings(comparisons=comparisons)
    ]
    moved = severities.count(schema.Severity.DEFECT)
    stale = severities.count(schema.Severity.ADVISORY)
    return "\n\n".join(
        [
            "### Summary",
            "**Comprehensiveness.** WRI puts the emissions of forest cleared for crops at "
            f"{format_megatonnes(tonnes=float(crop_treatment['tonnes'].sum()))} Mt CO2e in "
            f"{schema.ASSESSMENT_YEAR:d}. Of that, {share[schema.CropTreatment.CROPLAND_MAP]:s} is on annual "
            "and herbaceous crops, which the general cropland map finds, "
            f"{share[schema.CropTreatment.OIL_PALM_MAP]:s} on oil palm and "
            f"{share[schema.CropTreatment.COCOA_COFFEE_MAPS]:s} on cocoa and coffee, which have maps of "
            f"their own. {share[schema.CropTreatment.NO_MAP]:s} is on coconut, fruit and tea, which have "
            f"none, and {share[schema.CropTreatment.WRI_CATCH_ALL]:s} on WRI's catch-all of other crops, rubber "
            "among them, which compares with no single commodity of ours. Worldwide, "
            f"{format_share(share=float(dropped_shares[schema.STATISTICAL][schema.WORLD]))} of "
            "the emissions the statistical leg traces and "
            f"{format_share(share=float(dropped_shares[schema.JURISDICTIONAL_DIRECT_PROXY][schema.WORLD]))} "
            "of the proxy leg's are dropped: land cleared and then shown by no map as cropland or "
            "pasture, reported but charged to no commodity.",
            "**LSRS.** Each factor counts conversions out of forest, rangeland and pasture over the "
            "20 years to the assessment year, linearly discounted, with the carbon in vegetation, "
            "soil and drained peat. Forest cleared for coconut, fruit or tea is reported as dropped "
            "rather than charged to the crop, unless the general cropland map finds the crop there.",
            "**Accuracy.** Our levels differ from other estimates by method, so accuracy is read "
            "from orderings, each scored by how far it beats ordering the same places by our crop "
            "hectares alone: 1 is perfect, 0 no better. Ordering countries by crop emissions per "
            "harvested hectare against CALUE, the statistical leg scores "
            f"{format_number(precision=2, value=float(per_hectare[schema.STATISTICAL]))} and the "
            "proxy leg "
            f"{format_number(precision=2, value=float(per_hectare[schema.JURISDICTIONAL_DIRECT_PROXY]))}. "
            "Ordering provinces by factor against Orbae, the median score is "
            f"{format_number(precision=2, value=float(orbae[targets.Measure.SLUC_OVER_ORBAE]))} "
            "for the statistical leg and "
            f"{format_number(precision=2, value=float(orbae[targets.Measure.JDLUC_PROXY_OVER_ORBAE]))} "
            f"for the proxy leg. Of {len(controls):d} controls, {len(controls) - moved - stale:d} "
            f"hold their frozen values, {moved:d} moved, and {stale:d} could not be judged because "
            "the outside data they were frozen against has changed.",
            "**Plan.** In 2027, maps of single crops where the general cropland map misses them, "
            "starting with the tree crops above, so that their clearing is charged rather than "
            "dropped.",
        ]
    )


def render_crop_treatment(crop_treatment: pandas.DataFrame) -> str:
    """WRI's crop deforestation emissions, grouped by how the pipeline treats each crop."""
    rows = [
        [
            str(group),
            format_megatonnes(tonnes=float(row["tonnes"])),
            format_share(share=float(row["share"])),
        ]
        for group, row in crop_treatment.to_dict("index").items()
    ]
    return "\n\n".join(
        [
            "### WRI's crop deforestation, by whether a map lets us charge the clearing to the crop",
            format_markdown_table(
                headers=("Crops", "WRI (Mt CO2e)", "share"), rows=rows
            ),
            f"_WRI's {schema.ASSESSMENT_YEAR:d} deforestation emissions, linearly discounted, "
            "summed over every crop and country it publishes. Forest cleared for a crop with no "
            "map of its own is dropped unless the general cropland map finds the crop._",
        ]
    )


def render(
    comparisons: pandas.DataFrame,
    uncompared: targets.UncomparedTargets,
    extra_findings: list[schema.Finding] | None = None,
) -> str:
    """The whole document, or as much of it as the available data supports."""
    findings = (
        get_control_findings(comparisons=comparisons)
        + get_unevaluated_control_findings(comparisons=comparisons)
        + (extra_findings or [])
    )
    document = "\n\n".join(
        [
            "## LUC validation",
            render_findings(findings=findings),
            render_comparisons(comparisons=comparisons),
            render_coverage(comparisons=comparisons, uncompared=uncompared),
        ]
    )
    return document


def get_size_note(document: str) -> str:
    """A note appended where the *whole* document will not fit a pull-request body.

    It belongs to whatever assembles the sections, not to one of them: a section that measured only
    itself and then described "this document" would stay silent exactly when the assembled set went
    over, which is the case that matters.
    """
    if len(document) <= PULL_REQUEST_BODY_LIMIT:
        return ""
    return (
        f"\n\n_This document is {len(document):,d} characters and will not fit in a GitHub "
        f"pull-request body ({PULL_REQUEST_BODY_LIMIT:,d}). Render a subset of sections._"
    )
