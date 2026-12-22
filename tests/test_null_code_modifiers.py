"""Null code-modifier values must match their metadata rows in every metadata join.

`aggregate_code_metadata` groups a null code modifier (e.g., a lab with no `unit`) into its own metadata row,
and `normalization` joins it back with `nulls_equal=True`. These tests check that the other stages that join
data or metadata on `["code", *code_modifiers]` treat that row the same way, rather than as unmatched.
"""

import polars as pl
from omegaconf import DictConfig

from MEDS_transforms.mapreduce.stage import join_and_replace
from MEDS_transforms.stages.bin_numeric_values.bin_numeric_values import bin_numeric_values_fntr
from MEDS_transforms.stages.filter_measurements.filter_measurements import filter_measurements
from MEDS_transforms.stages.occlude_outliers.occlude_outliers import occlude_outliers
from MEDS_transforms.stages.reorder_measurements.reorder_measurements import reorder_measurements

MODIFIERS = ["unit"]

DATA = pl.DataFrame(
    {
        "subject_id": [1, 1, 1, 2, 2, 2],
        "time": [1, 1, 2, 1, 1, 2],
        "code": ["dx//B", "lab//A", "lab//A", "dx//B", "lab//A", "lab//A"],
        "unit": [None, "mg/dL", None, None, "mg/dL", None],
        "numeric_value": [None, 1.0, 10.0, None, 3.0, 20.0],
    },
    schema_overrides={"numeric_value": pl.Float32},
)

# What `aggregate_code_metadata` produces for DATA, grouped by code and unit.
CODE_METADATA = pl.DataFrame(
    {
        "code": ["dx//B", "lab//A", "lab//A"],
        "unit": [None, None, "mg/dL"],
        "code/n_subjects": [2, 2, 2],
        "code/n_occurrences": [2, 2, 2],
        "values/n_occurrences": [0, 2, 2],
        "values/sum": [0.0, 30.0, 4.0],
        "values/sum_sqd": [0.0, 500.0, 10.0],
    }
)


def test_filter_measurements_keeps_null_modifier_rows():
    cfg = DictConfig({"min_subjects_per_code": 2})
    out = filter_measurements(cfg, CODE_METADATA, MODIFIERS)(DATA.lazy()).collect()
    # Every (code, unit) group has 2 subjects, so nothing should be dropped.
    assert out.equals(DATA)


def test_occlude_outliers_uses_null_modifier_stats():
    # lab//A with a null unit has mean 15 and std 5, so 10 and 20 are well within 3 std.
    cfg = DictConfig({"stddev_cutoff": 3})
    out = occlude_outliers(cfg, CODE_METADATA, MODIFIERS)(DATA.lazy()).collect()
    assert out["numeric_value"].to_list() == [None, 1.0, 10.0, None, 3.0, 20.0]
    assert out["numeric_value/is_inlier"].to_list() == [None, True, True, None, True, True]


def test_bin_numeric_values_bins_null_modifier_rows():
    quantiles = {"values/quantile/0.5": 5.0}
    metadata = CODE_METADATA.select("code", "unit").with_columns(
        pl.Series("values/quantiles", [None, quantiles, quantiles])
    )
    out = bin_numeric_values_fntr(DictConfig({}), metadata, MODIFIERS)(DATA)
    assert out["code"].to_list() == [
        "dx//B",
        "lab//A//value_[-inf,5.0)",
        "lab//A//value_[5.0,inf)",
        "dx//B",
        "lab//A//value_[-inf,5.0)",
        "lab//A//value_[5.0,inf)",
    ]


def test_reorder_measurements_orders_null_modifier_rows():
    df = pl.DataFrame(
        {
            "subject_id": [1, 1, 1],
            "time": [1, 1, 1],
            "code": ["dx//B", "lab//A", "lab//A"],
            "unit": [None, None, "mg/dL"],
        }
    )
    cfg = DictConfig({"ordered_code_patterns": ["lab//.*", "dx//.*"]})
    out = reorder_measurements(cfg, CODE_METADATA, MODIFIERS)(df.lazy()).collect()
    assert out["code"].to_list() == ["lab//A", "lab//A", "dx//B"]
    assert out["unit"].to_list() == [None, "mg/dL", None]


def test_join_and_replace_keeps_old_columns_for_null_modifier_rows():
    new = pl.DataFrame({"code": ["A", "A"], "unit": [None, "mg"], "code/n_occurrences": [3, 4]})
    old = pl.DataFrame({"code": ["A", "A"], "unit": [None, "mg"], "description": ["A, no unit", "A in mg"]})
    out = join_and_replace(new, old, ["code", "unit"])
    assert out["description"].to_list() == ["A, no unit", "A in mg"]
