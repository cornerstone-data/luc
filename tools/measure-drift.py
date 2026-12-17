"""Measure the change in emissions-factor results caused by a code change.

Traces the working tree over the targets below, in 2020 and in this process, and compares the table
against a baseline table, such as a published release's, target by target. `--head-table` gives a
second table in place of the working tree, so two releases can be compared. It prints and exits 0,
or fails on an assertion when it cannot compare at all; stdout is free of log noise, so two runs
can be diffed.

**A clean result can be stale.** Cache keys never include the code, so the working tree reads any
cached answer whose key its change left alone and reports that nothing moved. Wipe those caches
first, or point SCRATCH_ROOT in .env somewhere fresh.

Every commodity `trace.py` runs is checked, so each sum drift is an all-crop total. A commodity only
one table holds (`BEEF_CATTLE` against a table from before it existed) is reported as a taxonomy
change, and the rest is compared. The 13 crops in ifpri_mapspam.SHARED_CROP_NAMES never reach the
2000 decomposition, so a change confined to it must leave them at exactly zero.

Tracing must start from the repo root, where the cache resolves module paths and Config finds .env.

  uv run python tools/measure-drift.py --baseline-table v202612.parquet --iso HND
  uv run python tools/measure-drift.py --baseline-table v202611.parquet --head-table v202612.parquet
"""

import argparse
import collections.abc
import dataclasses
import enum
import itertools
import logging
import math
import pathlib
import subprocess
import textwrap
import typing

import pandas

from jdluc import attribute, config, taxonomy, trace

logger = logging.getLogger(__name__)


# Countries chosen for distinct emissions regimes rather than coverage: temperate row crops,
# a tropical forest frontier, and tropical peat. Every added country multiplies the cost of a run, so
# widen this deliberately -- and use --iso to work on a subset meanwhile. HND and NIC are the
# cheap exception: both fall entirely inside the one ten-degree tile 20N_090W, and the expensive
# layer -- statistical.get_downscaled_luc_emissions -- is keyed on the tile and the assessment year
# alone, so whichever of the two runs second pays for little beyond its province clips.
#
# Central America earns five slots because it carries every 2000 crop group ifpri_mapspam still
# decomposes, and the weight sits in different groups either side of a border: 44% of Honduran
# OOIL production takes the fallback path against 17% of Nicaraguan, and 77% of Nicaraguan BANP
# against 1% of Honduran. All five also run forest conversion, peatland conversion and peatland
# occupation together over the same hectares. The proxy leg runs on the statistical leg's countries,
# so both global legs are measured over the same regimes.
GLOBAL_LEG_ISO_3166S = ("BLZ", "BRA", "GTM", "HND", "IDN", "MEX", "NIC", "SLV", "USA")
METHODOLOGY_TO_ISO_3166S: dict[attribute.Methodology, tuple[str, ...]] = {
    attribute.Methodology.JURISDICTIONAL_DIRECT: ("USA",),
    attribute.Methodology.JURISDICTIONAL_DIRECT_PROXY: GLOBAL_LEG_ISO_3166S,
    attribute.Methodology.STATISTICAL: GLOBAL_LEG_ISO_3166S,
}
# Drift is measured in 2020, which every table before the assessment year became a parameter holds
ASSESSMENT_YEAR = 2020
# Only uncommitted changes under these paths can move the numbers
RESULT_BEARING_PATHS = ("jdluc", "pyproject.toml", "uv.lock")
NATIONAL = "NATIONAL"
PROVINCIAL = "PROVINCIAL"
# The emissions columns are megatonnes while an emissions factor is kg CO2e per kg
KG_PER_TONNE = 1000
# Columns this repo has renamed, old name to current. A baseline older than a rename writes the
# old name, and this tool grades both sides with one vocabulary -- without which the two columns
# would fail the "in both frames" guard and drop out of every check below unremarked.
RENAMED_COLUMNS = {
    "crop_hectares": "commodity_hectares",
    "crop_name": "commodity_name",
    "peatland_crop_hectares": "peatland_commodity_hectares",
}
# float32 eps is 1.19e-07, so movement at that scale is summation order rather than a real change.
DEFAULT_RTOL = 1.19e-07
# Reported as counts, because one max|rel| cannot distinguish 3 rows moving 50% from 128 of them.
DRIFT_THRESHOLDS = (1e-07, 1e-03, 1e-01)
# The components emissions_mt is the checksum on, which is every additive emissions column but
# emissions_mt itself
COMPONENT_COLUMNS = tuple(
    column
    for column in trace.ADDITIVE_COLUMNS
    if column.endswith("_emissions_mt") and column != "emissions_mt"
)
# Invariants are re-derivations within one side, so they hold to float64 epsilon. Anything above
# this is a wiring break rather than arithmetic noise.
INVARIANT_RTOL = 1e-12
# Except the components check: the emissions-type columns are sums of float32 bands, while
# emissions_mt comes from the span totals, so the two agree only to float32 precision
COMPONENTS_RTOL = 1e-6
# Summation-order noise is symmetric, so a lopsided up/down split is a systematic shift even where
# every individual magnitude is negligible.
SIGN_ALPHA = 0.05


class Side(enum.StrEnum):
    BASELINE = enum.auto()
    HEAD = enum.auto()


class Severity(enum.StrEnum):
    BLOCKING = enum.auto()
    DEFECT = enum.auto()
    ADVISORY = enum.auto()

    @property
    def marker(self) -> str:
        match self:
            case Severity.BLOCKING:
                return "!!"
            case Severity.DEFECT:
                return "XX"
            case _:
                return "--"


class Invariant(enum.Enum):
    """Relationships that must hold inside a single side, whatever the other side says."""

    ROLLUP = "national totals equal the sum of their provincials"
    EMISSIONS_FACTOR = "emissions factor equals emissions x 1000 / production"
    YIELD = "yield equals production / hectares"
    COMPONENTS = "emissions equal the sum of their component columns"
    NON_NEGATIVE = "additive columns are non-negative"


@dataclasses.dataclass(frozen=True)
class Finding:
    severity: Severity
    message: str


@dataclasses.dataclass(frozen=True)
class Drift:
    """How far one column moved between the two sides, over shared rows.

    Not a Finding: drift is the measurement, a Finding means it is not to be trusted.
    """

    slug: str
    column: str
    rows: int
    max_absolute: float
    max_relative: float
    # Row counts over each of DRIFT_THRESHOLDS, in order
    counts_over: tuple[int, ...]
    # A value going NaN <-> finite is a categorically different event from one that moved
    nan_flips: int
    # Direction, which magnitude cannot show: noise splits evenly, a systematic shift does not
    moved_down: int
    moved_up: int
    sign_p_value: float

    def exceeds(self, rtol: float) -> bool:
        return (
            self.max_relative > rtol
            or bool(self.nan_flips)
            or self.sign_p_value < SIGN_ALPHA
        )


@dataclasses.dataclass(frozen=True)
class SumDrift:
    """A whole-target total, where per-row movement can cancel out or compound."""

    slug: str
    column: str
    before: float
    after: float

    @property
    def relative(self) -> float:
        return (
            (self.after - self.before) / abs(self.before)
            if self.before
            else float("nan")
        )

    def exceeds(self, rtol: float) -> bool:
        return abs(self.relative) > rtol if self.before else self.after != 0


@dataclasses.dataclass(frozen=True)
class Target:
    methodology: attribute.Methodology
    iso_3166: str

    @property
    def commodity_ids(self) -> tuple[int, ...]:
        # The same list `trace.py` hands the pipeline, so what gets checked can never be less
        # than what ran.  A curated subset scores a partial sum, which moves whenever a crop
        # trades with a sibling outside it -- indistinguishable from mass being created.
        commodity_name_to_commodity_id = (
            taxonomy.METHODOLOGY_TO_COMMODITY_NAME_TO_COMMODITY_ID[self.methodology]
        )
        return tuple(
            sorted(
                {
                    int(commodity_name_to_commodity_id[commodity_name])
                    for commodity_name in attribute.get_commodity_names(
                        methodology=self.methodology
                    )
                }
            )
        )

    @property
    def slug(self) -> str:
        return f"{self.methodology.name:s}-{self.iso_3166:s}"


def iter_targets(
    iso_3166s: tuple[str, ...] | None,
) -> collections.abc.Iterator[Target]:
    for methodology, methodology_iso_3166s in sorted(METHODOLOGY_TO_ISO_3166S.items()):
        for iso_3166 in sorted(methodology_iso_3166s):
            if iso_3166s is None or iso_3166 in iso_3166s:
                yield Target(iso_3166=iso_3166, methodology=methodology)


def git(*arguments: str, cwd: pathlib.Path) -> str:
    result = subprocess.run(
        ["git", *arguments],
        check=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def get_repo_root() -> pathlib.Path:
    cwd = pathlib.Path.cwd()
    root = pathlib.Path(git("rev-parse", "--show-toplevel", cwd=cwd))
    assert root == cwd, (
        f"Run from the repo root ({root}), not {cwd}: the cache keys module paths relative to "
        "the repo root and Config finds .env by walking up from the working directory"
    )
    return root


def resolve_commit(sha: str, cwd: pathlib.Path) -> str:
    return git("rev-parse", f"{sha:s}^{{commit}}", cwd=cwd)


def get_dirty_paths(cwd: pathlib.Path) -> list[str]:
    porcelain = git("status", "--porcelain", "--", *RESULT_BEARING_PATHS, cwd=cwd)
    return porcelain.splitlines() if porcelain else []


def load_side(
    iso_3166s: collections.abc.Set[str], raw: pandas.DataFrame, source: str
) -> tuple[pandas.DataFrame, tuple[str, ...]]:
    """One side's `ASSESSMENT_YEAR` rows for `iso_3166s`, on `trace.CANONICAL_KEY`.

    Whichever of admin_id and jurisdiction_name is not in the index is a column, so resetting and
    re-keying realigns two sides written differently. A table keyed by each leg's own commodity
    names, from before `trace` keyed on `commodity_id`, is re-keyed the way `trace` does it, leg by
    leg, with its ratios derived again over the rows that were added together. Also returns the
    index the table was *written* with, since a schema difference and a value disagreement look
    identical once rows fail to line up.
    """
    written = tuple(str(name) for name in raw.index.names if name is not None)
    df = raw.reset_index().rename(columns=RENAMED_COLUMNS)
    df = df[df["admin_id"].str[:3].isin(iso_3166s)]
    if "assessment_year" not in df.columns:
        # NB: written before `trace` keyed on the assessment year, when every table was 2020's
        df["assessment_year"] = 2020
    df = df[df["assessment_year"] == ASSESSMENT_YEAR]
    if "commodity_id" not in df.columns:
        df = pandas.concat(
            [
                trace.attach_ratios(
                    df=trace.with_commodity_ids(
                        df=group.set_index(list(attribute.INDEX_NAMES)),
                        methodology=attribute.Methodology[str(methodology)],
                    )
                ).reset_index()
                for methodology, group in df.groupby("methodology")
            ]
        )
    missing = [name for name in trace.CANONICAL_KEY if name not in df.columns]
    assert not missing, f"{source:s} lacks {missing}; is it the schema you think it is?"
    return df.set_index(list(trace.CANONICAL_KEY)).sort_index(), written


def get_target_rows(df: pandas.DataFrame, target: Target) -> pandas.DataFrame:
    """One (methodology, country)'s rows: its national row and its provinces'."""
    return df[
        (df.index.get_level_values("methodology") == target.methodology.name)
        & (df.index.get_level_values("admin_id").str[:3] == target.iso_3166)
    ]


def check_alignment(
    baseline: pandas.DataFrame,
    commodity_ids: tuple[int, ...],
    head: pandas.DataFrame,
    slug: str,
    written: tuple[tuple[str, ...], tuple[str, ...]],
) -> list[Finding]:
    """Do the two sides describe the same rows? Everything downstream assumes they do."""
    findings: list[Finding] = []
    shared = baseline.index.intersection(head.index)
    print(
        f"\n  {slug:s}: {len(baseline):d} baseline row(s), {len(head):d} head row(s), "
        f"{len(shared):d} shared"
    )
    empty = [
        label for label, df in (("baseline", baseline), ("head", head)) if not len(df)
    ]
    if empty:
        # A leg one table does not carry at all, such as the proxy leg before it existed
        findings.append(
            Finding(
                message=(
                    f"{slug:s} has no rows on the {' or '.join(empty):s} side, so NOTHING was "
                    "compared"
                ),
                severity=Severity.BLOCKING,
            )
        )
    elif not len(shared):
        # A column table of zeros would read as agreement when not one value was compared. The
        # written index levels are the diagnostic here and nowhere else: a mismatch confined to one
        # level is a schema difference that load_side failed to reconcile, not a numeric one.
        findings.append(
            Finding(
                message=(
                    f"{slug:s} has no shared rows, so NOTHING was compared -- the keys do not "
                    f"line up. Written as {' + '.join(written[0])} against "
                    f"{' + '.join(written[1])}, re-keyed onto {' + '.join(trace.CANONICAL_KEY)}"
                ),
                severity=Severity.BLOCKING,
            )
        )
    for label, df in (("baseline", baseline), ("head", head)):
        # Duplicates would make .loc[shared] return more rows than shared, misaligning everything
        # downstream rather than failing
        if duplicated := int(df.index.duplicated().sum()):
            findings.append(
                Finding(
                    message=(
                        f"{slug:s} has {duplicated:d} duplicate key(s) on the {label:s} side, so "
                        "no row-to-row comparison is well defined"
                    ),
                    severity=Severity.BLOCKING,
                )
            )
        if len(only := df.index.difference(shared)):
            findings.append(
                Finding(
                    message=(
                        f"{slug:s} has {len(only):d} row(s) only on the {label:s} side, "
                        f"e.g. {list(only)[:3]}"
                    ),
                    severity=Severity.ADVISORY,
                )
            )
    # A commodity one side holds and the other lacks is a taxonomy change -- BEEF_CATTLE against a
    # table from before it existed -- rather than a broken comparison, so the rest is still compared.
    # An empty side was reported above, and listing its every commodity here would bury that.
    label_to_commodity_ids = {
        label: set(df.index.get_level_values("commodity_id"))
        for label, df in (("baseline", baseline), ("head", head))
    }
    for label, other in (("baseline", "head"), ("head", "baseline")):
        if not empty and (
            only_here := sorted(
                label_to_commodity_ids[label] - label_to_commodity_ids[other]
            )
        ):
            findings.append(
                Finding(
                    message=(
                        f"{slug:s} taxonomy change: {only_here} only on the {label:s} side, "
                        "so compared on neither"
                    ),
                    severity=Severity.ADVISORY,
                )
            )
    # A target neither side holds would otherwise be reported as nothing at all
    if absent := sorted(
        set(commodity_ids)
        - label_to_commodity_ids["baseline"]
        - label_to_commodity_ids["head"]
    ):
        findings.append(
            Finding(
                message=f"{slug:s} has no rows for {absent} on either side, so they go unmeasured",
                severity=Severity.ADVISORY,
            )
        )
    return findings


def print_worst_rows(
    baseline: pandas.DataFrame, columns: list[str], head: pandas.DataFrame, limit: int
) -> None:
    """Name the rows that moved most, so a large max|rel| points somewhere specific."""
    records: list[tuple[float, str, tuple[str, ...], float, float]] = []
    for column in columns:
        before, after = baseline[column], head[column]
        relative = (after - before).abs().div(before.abs().where(before.abs() > 0))
        for key, value in relative.nlargest(limit).items():
            row = typing.cast(tuple[str, ...], key)
            records.append(
                (
                    float(value),
                    column,
                    row,
                    float(before.loc[row]),
                    float(after.loc[row]),
                )
            )
    if not records:
        return
    print(f"\n    worst {limit:d} row(s) by relative movement")
    print(
        f"      {'crop':<16}{'admin':<9}{'column':<34}{'before':>13}{'after':>13}{'rel':>11}"
    )
    for value, column, row, before_value, after_value in sorted(records, reverse=True)[
        :limit
    ]:
        level_to_value = dict(zip(baseline.index.names, row, strict=True))
        admin_id = level_to_value["admin_id"]
        commodity_id = level_to_value["commodity_id"]
        print(
            f"      {commodity_id!s:<16}{admin_id!s:<9}{column:<34}"
            f"{before_value:>13.5g}{after_value:>13.5g}{value:>11.3e}"
        )


def check_excluded_crops(
    baseline: pandas.DataFrame, crops: list[int], head: pandas.DataFrame, rtol: float
) -> list[Finding]:
    """Say what the hardcoded crop filter left unchecked, and whether it moved.

    The filter is deliberate, but a tool that checks a tenth of the rows reads as though it checked
    the artifact. Across every numeric column rather than the emissions factor alone, because a
    factor is a ratio: it sits still whenever its numerator and denominator move together, so a
    column that has not moved says nothing about the emissions and hectares underneath it.
    """

    def get_outside(df: pandas.DataFrame) -> pandas.DataFrame:
        # Per frame, because the two sides need not hold the same rows: a change that adds a row
        # -- pastureland becoming a commodity of its own -- makes one side longer than the other,
        # and a mask built on the baseline cannot index the head
        return df[~df.index.get_level_values("commodity_id").isin(crops)]

    left, right = get_outside(baseline), get_outside(head)
    shared = left.index.intersection(right.index)
    excluded = sorted(set(left.index.get_level_values("commodity_id")))
    if not len(shared) or not excluded:
        return []
    worst, where, flips, blind = 0.0, "", 0, 0
    for column in sorted(
        set(left.select_dtypes("number").columns)
        & set(right.select_dtypes("number").columns)
    ):
        before, after = left.loc[shared, column], right.loc[shared, column]
        relative = (after - before).abs().div(before.abs().where(before.abs() > 0))
        flips += int((before.isna() != after.isna()).sum())
        # NaN on both sides everywhere: unmeasurable, which is not the same as unmoved
        if not relative.notna().any():
            blind += 1
        elif float(relative.max()) > worst:
            level_to_value = dict(
                zip(
                    left.index.names,
                    typing.cast(tuple[str, ...], relative.idxmax()),
                    strict=True,
                )
            )
            worst = float(relative.max())
            where = (
                f"{column:s} {level_to_value['commodity_id']!s}/"
                f"{level_to_value['admin_id']:s}"
            )
    # Three distinct outcomes, and the first two used to print alike: something moved, nothing was
    # comparable, and everything was comparable and sat exactly still
    measured = (
        f"worst {worst:.3e} ({where:s})"
        if where
        else "nothing measurable"
        if blind
        else "no movement at all"
    )
    print(
        f"    not checked: {len(shared):d} row(s) over {len(excluded):d} crop(s) outside the "
        f"hardcoded subset; {measured:s}, {flips:d} NaN flip(s), "
        f"{blind:d} column(s) NaN throughout"
    )
    if worst <= rtol and not flips:
        return []
    return [
        Finding(
            message=(
                f"{len(excluded):d} crop(s) outside the checked set moved where nothing "
                f"checked them: {measured:s}, plus {flips:d} NaN flip(s). Target.commodity_ids "
                "should cover every crop the table holds, so this means they diverged"
            ),
            severity=Severity.ADVISORY,
        )
    ]


def check_schema(baseline: pandas.DataFrame, head: pandas.DataFrame, slug: str) -> None:
    """Say which columns only one side carries.

    Every comparison below intersects the two column sets, so a column the sides disagree about is
    dropped from all of them -- silently, which reads as "nothing moved" rather than "nothing was
    looked at". A rename is the usual cause and `RENAMED_COLUMNS` is where to fix it; a genuinely
    new column is worth seeing in its own right.
    """
    only_baseline = sorted(set(baseline.columns) - set(head.columns))
    only_head = sorted(set(head.columns) - set(baseline.columns))
    if not only_baseline and not only_head:
        return
    print(f"\n=== {slug:s}: schema ===\n")
    for label, columns in (("baseline only", only_baseline), ("head only", only_head)):
        if columns:
            print(f"  {label:<16}{', '.join(columns):s}")
    print("  absent from every check below; add to RENAMED_COLUMNS if this is a rename")


def check_value_drift(
    baseline: pandas.DataFrame, head: pandas.DataFrame, rtol: float, target: Target
) -> tuple[list[Drift], list[Finding]]:
    """Per column, how far did the values move on rows both sides have?

    Filtered to the hardcoded crops, which is what that subset is for; alignment ran over the
    whole table.
    """
    crops = list(target.commodity_ids)
    left_all = baseline[baseline.index.get_level_values("commodity_id").isin(crops)]
    right_all = head[head.index.get_level_values("commodity_id").isin(crops)]
    shared = left_all.index.intersection(right_all.index)
    columns = sorted(
        set(left_all.select_dtypes("number").columns)
        & set(right_all.select_dtypes("number").columns)
    )
    print(
        f"\n  {target.slug:s}: {len(shared):d} shared row(s) over "
        f"{len(crops):d} hardcoded crop(s)"
    )
    if not len(shared) or not columns:
        return [], []

    left, right = left_all.loc[shared], right_all.loc[shared]
    thresholds = "".join(f"{f'>{threshold:g}':>9s}" for threshold in DRIFT_THRESHOLDS)
    print(
        f"    {'column':<34}{'max|abs|':>13}{'max|rel|':>12}{thresholds:s}{'nan':>5}"
        f"{'up/dn':>10}{'sign p':>8}"
    )
    drifts: list[Drift] = []
    findings: list[Finding] = []
    for column in columns:
        before, after = left[column], right[column]
        # NaN in the same place on both sides is agreement, not a difference
        both_nan = before.isna() & after.isna()
        absolute = (after - before).abs().where(~both_nan)
        relative = absolute.div(before.abs().where(before.abs() > 0))
        down, up = int((after < before).sum()), int((after > before).sum())
        drift = Drift(
            column=column,
            counts_over=tuple(
                int((relative > threshold).sum()) for threshold in DRIFT_THRESHOLDS
            ),
            max_absolute=float(absolute.max()) if absolute.notna().any() else 0.0,
            max_relative=float(relative.max()) if relative.notna().any() else 0.0,
            moved_down=down,
            moved_up=up,
            nan_flips=int((before.isna() != after.isna()).sum()),
            rows=len(shared),
            sign_p_value=two_sided_sign_p_value(down=down, up=up),
            slug=target.slug,
        )
        drifts.append(drift)
        counts = "".join(f"{count:>9d}" for count in drift.counts_over)
        print(
            f"    {column:<34}{drift.max_absolute:>13.5g}{drift.max_relative:>12.3e}"
            f"{counts:s}{drift.nan_flips:>5d}{f'{up:d}/{down:d}':>10}"
            f"{drift.sign_p_value:>8.3f}"
        )
        if drift.nan_flips:
            findings.append(
                Finding(
                    message=(
                        f"{target.slug:s} {column:s} changed NaN-ness on {drift.nan_flips:d} "
                        "row(s) -- a value appearing or disappearing, not merely moving; usually "
                        "rows gaining or losing production entirely"
                    ),
                    severity=Severity.ADVISORY,
                )
            )
        if drift.sign_p_value < SIGN_ALPHA:
            findings.append(
                Finding(
                    message=(
                        f"{target.slug:s} {column:s} moved in one direction more than chance "
                        f"allows: {up:d} up against {down:d} down (p={drift.sign_p_value:.3f}). "
                        "Summation noise is symmetric, so this is a systematic shift even where "
                        "the magnitudes are small"
                    ),
                    severity=Severity.ADVISORY,
                )
            )
    print_worst_rows(baseline=left, columns=columns, head=right, limit=5)
    findings += check_excluded_crops(
        baseline=baseline, crops=crops, head=head, rtol=rtol
    )
    return drifts, findings


def check_sum_drift(
    baseline: pandas.DataFrame, head: pandas.DataFrame, target: Target
) -> list[SumDrift]:
    """Totals for the whole target, which answer a different question from per-row drift.

    Signed, so opposing movements show as cancellation rather than as calm. Summed over NATIONAL
    rows only: each national row is already the sum of its provincials, so both levels would double
    count.
    """

    def nationals(df: pandas.DataFrame) -> pandas.DataFrame:
        return df[
            (df.index.get_level_values("admin_level") == NATIONAL)
            & df.index.get_level_values("commodity_id").isin(list(target.commodity_ids))
        ]

    left, right = nationals(baseline), nationals(head)
    print(
        f"\n  {target.slug:s}: {len(left):d} vs {len(right):d} national row(s) over "
        f"{len(target.commodity_ids):d} hardcoded crop(s)"
    )
    print(f"    {'column':<34}{'baseline':>15}{'head':>15}{'delta':>14}{'rel':>11}")
    totals = [
        SumDrift(
            after=float(right[column].sum()),
            before=float(left[column].sum()),
            column=column,
            slug=target.slug,
        )
        for column in trace.ADDITIVE_COLUMNS
        if column in left.columns and column in right.columns
    ]
    # The aggregate factor these crops carry, which no single row's factor gives
    by_column = {total.column: total for total in totals}
    if {"emissions_mt", "production_kg"} <= set(by_column):
        emissions, production = by_column["emissions_mt"], by_column["production_kg"]
        totals.append(
            SumDrift(
                after=(
                    emissions.after * KG_PER_TONNE / production.after
                    if production.after
                    else float("nan")
                ),
                before=(
                    emissions.before * KG_PER_TONNE / production.before
                    if production.before
                    else float("nan")
                ),
                column="implied_emissions_factor",
                slug=target.slug,
            )
        )
    for total in totals:
        # Scientific, not percent: a percentage rounded for readability prints +0.00% for a 1e-06
        # move, which reads as agreement while the verdict counts it as drift
        print(
            f"    {total.column:<34}{total.before:>15.6g}{total.after:>15.6g}"
            f"{total.after - total.before:>+14.4g}{total.relative:>+11.2e}"
        )
    return totals


def two_sided_sign_p_value(down: int, up: int) -> float:
    """Exact two-sided binomial p-value for an up/down split, no scipy and no approximation.

    n is at most the provinces in a country, so the exact sum is cheap. Ties are excluded rather
    than split.
    """
    total = up + down
    if not total:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(max(up, down), total + 1))
    return min(1.0, 2 * tail / 2**total)


def check_invariants(df: pandas.DataFrame) -> dict[Invariant, str]:
    """Relationships that must hold within one side, whatever the other side says.

    Returns what broke rather than findings, because severity depends on the other side: see
    compare_invariants.
    """

    def worst_relative(left: pandas.Series, right: pandas.Series) -> float:
        relative = (left - right).abs().div(left.abs().where(left.abs() > 0)).dropna()
        return float(relative.max()) if len(relative) else 0.0

    broken: dict[Invariant, str] = {}
    levels = df.index.get_level_values("admin_level")
    national = df[levels == NATIONAL].reset_index().set_index("commodity_id")
    provincial = df[levels == PROVINCIAL].reset_index().groupby("commodity_id")
    columns = [column for column in trace.ADDITIVE_COLUMNS if column in df.columns]

    rollup = {
        column: worst_relative(national[column], provincial[column].sum())
        for column in columns
    }
    if rollup and max(rollup.values()) > INVARIANT_RTOL:
        column = max(rollup, key=lambda name: rollup[name])
        broken[Invariant.ROLLUP] = (
            f"worst {rollup[column]:.3e} on {column:s}, over {len(national):d} national row(s)"
        )

    # Both admin levels, because attach_ratios derives these for provincials while
    # iter_national_from_provincials derives them again for nationals -- two separate code paths
    factor = worst_relative(
        df["emissions_factor_kgco2e_per_kg"],
        (df["emissions_mt"] * KG_PER_TONNE)
        .div(df["production_kg"])
        .where(df["production_kg"] > 0),
    )
    if factor > INVARIANT_RTOL:
        broken[Invariant.EMISSIONS_FACTOR] = f"worst {factor:.3e}"

    per_hectare = worst_relative(
        df["yield_kg_per_ha"],
        df["production_kg"]
        .div(df["commodity_hectares"])
        .where(df["commodity_hectares"] > 0),
    )
    if per_hectare > INVARIANT_RTOL:
        broken[Invariant.YIELD] = f"worst {per_hectare:.3e}"

    # emissions_mt is computed from the span totals rather than by summing these, so it checks
    # them: a pool dropped, double-counted, or gated on the wrong class shows up here. DROPPED
    # rows carry a total and no pools, so they are left out
    pooled = df[
        df.index.get_level_values("commodity_id")
        != taxonomy.InventedCommodityId.DROPPED
    ]
    components = worst_relative(
        left=pooled["emissions_mt"],
        right=pooled[
            [column for column in COMPONENT_COLUMNS if column in df.columns]
        ].sum(axis=1, skipna=False),
    )
    if components > COMPONENTS_RTOL:
        broken[Invariant.COMPONENTS] = f"worst {components:.3e}"

    negative = {column: int((df[column] < 0).sum()) for column in columns}
    if any(negative.values()):
        broken[Invariant.NON_NEGATIVE] = ", ".join(
            f"{column:s}={count:d}" for column, count in negative.items() if count
        )
    return broken


def compare_invariants(
    baseline: dict[Invariant, str], head: dict[Invariant, str], slug: str
) -> list[Finding]:
    """Report per-side breaks, as a defect only where the head broke what the baseline did not.

    A break the baseline shares predates this change: worth knowing, but not this change's doing.
    """
    findings: list[Finding] = []
    for invariant in Invariant:
        if invariant not in baseline and invariant not in head:
            continue
        broke_here = invariant in head and invariant not in baseline
        findings.append(
            Finding(
                message=(
                    f"{slug:s} breaks '{invariant.value:s}' -- baseline "
                    f"{baseline.get(invariant, 'holds'):s}, head "
                    f"{head.get(invariant, 'holds'):s}."
                    + (
                        " The change broke it, and drift columns can look fine while a table is "
                        "self-inconsistent"
                        if broke_here
                        else " Not introduced by this change"
                    )
                ),
                severity=Severity.DEFECT if broke_here else Severity.ADVISORY,
            )
        )
    return findings


@dataclasses.dataclass(frozen=True)
class LegAgreement:
    """How far apart the two attribution legs price one crop, in one table."""

    commodity_id: int
    statistical: float
    jurisdictional_direct: float

    @property
    def ratio(self) -> float:
        return self.statistical / self.jurisdictional_direct


def check_leg_agreement(
    statistical: pandas.DataFrame, jurisdictional_direct: pandas.DataFrame
) -> list[LegAgreement]:
    """Implied national emission factor per crop on each leg, for the crops both legs price.

    The legs divide the SAME per-pixel emissions layer and differ only in how, so a ratio far from
    one is a methodological disagreement rather than noise. The jurisdictional-direct leg has no
    yield for most crops, leaving their production at zero and their factor undefined -- not zero
    -- so those are dropped rather than counted as perfect agreement.
    """

    def factors(df: pandas.DataFrame) -> pandas.Series:
        national = df[df.index.get_level_values("admin_level") == NATIONAL]
        priced = national[national["production_kg"] > 0]
        factor = priced["emissions_mt"] * KG_PER_TONNE / priced["production_kg"]
        return factor.groupby(level="commodity_id").first()

    left, right = factors(statistical), factors(jurisdictional_direct)
    return [
        LegAgreement(
            commodity_id=int(commodity_id),
            jurisdictional_direct=float(right[commodity_id]),
            statistical=float(left[commodity_id]),
        )
        for commodity_id in sorted(set(left.index) & set(right.index))
        if right[commodity_id]
    ]


def compare_leg_agreement(
    baseline: list[LegAgreement], head: list[LegAgreement], iso_3166: str
) -> list[Finding]:
    """Print both sides' leg ratios, and report a change that widens the disagreement.

    Only the statistical leg can move: the jurisdictional-direct one reads CDL per pixel and never
    touches MapSPAM. So a ratio walking away from parity is the statistical leg drifting from the
    one that corroborates it -- which per-column drift cannot show, because every column can move a
    defensible amount while the two methods agree less than they did.
    """
    print(f"\n=== {iso_3166:s}: agreement between the legs ===")
    if not head:
        print("  no crop is priced by both legs, so there is nothing to compare")
        return []
    before = {agreement.commodity_id: agreement for agreement in baseline}
    print(
        f"  {'crop':<16}{'jurisdictional':>16}{'statistical':>14}{'ratio':>8}"
        f"{'was':>14}{'ratio':>8}"
    )
    for agreement in head:
        was = before.get(agreement.commodity_id)
        print(
            f"  {agreement.commodity_id:<16}{agreement.jurisdictional_direct:>16.4f}"
            f"{agreement.statistical:>14.4f}{agreement.ratio:>8.2f}"
            + (
                f"{was.statistical:>14.4f}{was.ratio:>8.2f}"
                if was is not None
                else f"{'--':>14}{'--':>8}"
            )
        )
    # Distance from parity in log space, so 0.5x and 2.0x read as equally far apart
    distance = lambda agreements: max(
        (abs(math.log(one.ratio)) for one in agreements if one.ratio > 0), default=0.0
    )
    worst_before, worst_after = distance(baseline), distance(head)
    print(
        f"  worst disagreement {math.exp(worst_before):.2f}x -> "
        f"{math.exp(worst_after):.2f}x (parity is 1.00)"
    )
    if worst_after <= worst_before:
        return []
    return [
        Finding(
            message=(
                f"{iso_3166:s} the legs agree less than they did: worst ratio "
                f"{math.exp(worst_before):.2f}x to {math.exp(worst_after):.2f}x. Only the "
                "statistical leg can move here, so this is that leg drifting from the one that "
                "corroborates it. Per-column drift cannot show this: every column can move a "
                "defensible amount while the two methods diverge"
            ),
            severity=Severity.ADVISORY,
        )
    ]


def print_findings(findings: list[Finding]) -> None:
    if not findings:
        print("\n  no findings")
        return
    print()
    # Severity order, so advisories cannot bury a defect or a blocked comparison
    for finding in sorted(findings, key=lambda f: list(Severity).index(f.severity)):
        print(
            textwrap.fill(
                finding.message,
                initial_indent=f"  {finding.severity.marker:s} ",
                subsequent_indent="     ",
                width=96,
            )
        )


def compare_target(
    baseline: pandas.DataFrame,
    head: pandas.DataFrame,
    rtol: float,
    target: Target,
    written: tuple[tuple[str, ...], tuple[str, ...]],
) -> tuple[list[Finding], list[Drift], list[SumDrift]]:
    """Every check for one (methodology, country), in the order the report prints them.

    Alignment first, because everything after it assumes the rows line up.
    """
    left = get_target_rows(df=baseline, target=target)
    right = get_target_rows(df=head, target=target)

    print(f"\n=== {target.slug:s}: alignment ===")
    findings = check_alignment(
        baseline=left,
        commodity_ids=target.commodity_ids,
        head=right,
        slug=target.slug,
        written=written,
    )

    check_schema(baseline=left, head=right, slug=target.slug)

    print(f"\n=== {target.slug:s}: per-value drift ===")
    drifts, drift_findings = check_value_drift(
        baseline=left, head=right, rtol=rtol, target=target
    )
    findings += drift_findings

    print(f"\n=== {target.slug:s}: sum drift ===")
    totals = check_sum_drift(baseline=left, head=right, target=target)

    print(f"\n=== {target.slug:s}: within-side invariants ===")
    broken = {
        side: check_invariants(df=df)
        for side, df in ((Side.BASELINE, left), (Side.HEAD, right))
    }
    for side in (Side.BASELINE, Side.HEAD):
        state = f"{len(broken[side]):d} broken" if broken[side] else "all five hold"
        print(f"  {side!s:<10}{state:s}")
    findings += compare_invariants(
        baseline=broken[Side.BASELINE], head=broken[Side.HEAD], slug=target.slug
    )

    moved = sum(drift.exceeds(rtol=rtol) for drift in drifts) + sum(
        total.exceeds(rtol=rtol) for total in totals
    )
    print(f"\n  {target.slug:s}: {moved:d} measure(s) moved beyond {rtol:g}")
    return findings, drifts, totals


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--baseline-table",
        help="the trace table to compare against, such as a release's; a path or URI",
        required=True,
    )
    parser.add_argument(
        "--head-table",
        help="a trace table to compare in place of tracing the working tree; a path or URI",
    )
    parser.add_argument(
        "--iso",
        action="append",
        dest="iso_3166s",
        help="restrict the hardcoded targets to these countries; repeatable",
    )
    parser.add_argument("--rtol", default=DEFAULT_RTOL, type=float)
    return parser


def main() -> int:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    args = get_parser().parse_args()

    iso_3166s = tuple(args.iso_3166s) if args.iso_3166s else None
    targets = tuple(iter_targets(iso_3166s=iso_3166s))
    assert targets, f"No hardcoded targets match {iso_3166s=}"

    target_iso_3166s = {target.iso_3166 for target in targets}
    # NB: the baseline first, so only one whole table is in memory at a time
    baseline, baseline_written = load_side(
        iso_3166s=target_iso_3166s,
        raw=pandas.read_parquet(args.baseline_table),
        source=str(args.baseline_table),
    )
    if args.head_table is None:
        repo_root = get_repo_root()
        dirty = " with uncommitted changes" if get_dirty_paths(cwd=repo_root) else ""
        head_source = (
            f"the working tree at {resolve_commit(cwd=repo_root, sha='HEAD')[:12]:s}{dirty:s}, "
            f"SCRATCH_ROOT {config.Config.from_dot_env().scratch_root:s}"
        )
        frames: list[pandas.DataFrame] = []
        for methodology in sorted({target.methodology for target in targets}):
            commodity_names = attribute.get_commodity_names(methodology=methodology)
            methodology_iso_3166s = tuple(
                sorted(
                    target.iso_3166
                    for target in targets
                    if target.methodology == methodology
                )
            )
            # NB: every country at once, so tiles from all of them run in parallel
            attribute.workflow(
                assessment_year=ASSESSMENT_YEAR,
                commodity_names=commodity_names,
                concurrency=attribute.DEFAULT_CONCURRENCY,
                iso_3166s=methodology_iso_3166s,
                methodology=methodology,
            )
            frames.extend(
                trace.workflow(
                    assessment_year=ASSESSMENT_YEAR,
                    commodity_names=commodity_names,
                    concurrency=attribute.DEFAULT_CONCURRENCY,
                    iso_3166=iso_3166,
                    methodology=methodology,
                )
                for iso_3166 in methodology_iso_3166s
            )
        head_raw = pandas.concat(frames)
    else:
        head_source = str(args.head_table)
        head_raw = pandas.read_parquet(args.head_table)

    head, head_written = load_side(
        iso_3166s=target_iso_3166s, raw=head_raw, source=head_source
    )

    print(f"\n=== {args.baseline_table!s} against {head_source:s} ===")
    print(f"  {'target':<34}{'baseline rows':>14}{'head rows':>11}")
    for target in targets:
        print(
            f"  {target.slug:<34}{len(get_target_rows(df=baseline, target=target)):>14d}"
            f"{len(get_target_rows(df=head, target=target)):>11d}"
        )

    findings, drifts, totals = (
        list(itertools.chain.from_iterable(kind))
        for kind in zip(
            *(
                compare_target(
                    baseline=baseline,
                    head=head,
                    rtol=args.rtol,
                    target=target,
                    written=(baseline_written, head_written),
                )
                for target in targets
            ),
            strict=True,
        )
    )

    # Cross-target, so it cannot live in compare_target: agreement is a property of a pair of
    # legs, and only shows where one country is covered by both the direct and statistical legs.
    for iso_3166 in sorted(
        {
            target.iso_3166
            for target in targets
            if target.methodology == attribute.Methodology.JURISDICTIONAL_DIRECT
        }
        & {
            target.iso_3166
            for target in targets
            if target.methodology == attribute.Methodology.STATISTICAL
        }
    ):
        side_to_methodology_to_rows = {
            side: {
                methodology: get_target_rows(
                    df=df, target=Target(iso_3166=iso_3166, methodology=methodology)
                )
                for methodology in (
                    attribute.Methodology.JURISDICTIONAL_DIRECT,
                    attribute.Methodology.STATISTICAL,
                )
            }
            for side, df in ((Side.BASELINE, baseline), (Side.HEAD, head))
        }
        findings += compare_leg_agreement(
            baseline=check_leg_agreement(
                jurisdictional_direct=side_to_methodology_to_rows[Side.BASELINE][
                    attribute.Methodology.JURISDICTIONAL_DIRECT
                ],
                statistical=side_to_methodology_to_rows[Side.BASELINE][
                    attribute.Methodology.STATISTICAL
                ],
            ),
            head=check_leg_agreement(
                jurisdictional_direct=side_to_methodology_to_rows[Side.HEAD][
                    attribute.Methodology.JURISDICTIONAL_DIRECT
                ],
                statistical=side_to_methodology_to_rows[Side.HEAD][
                    attribute.Methodology.STATISTICAL
                ],
            ),
            iso_3166=iso_3166,
        )

    print_findings(findings=findings)
    print(
        f"\n{sum(drift.exceeds(rtol=args.rtol) for drift in drifts):d} of {len(drifts):d} "
        f"column(s) and {sum(total.exceeds(rtol=args.rtol) for total in totals):d} of "
        f"{len(totals):d} total(s) moved by more than {args.rtol:g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
