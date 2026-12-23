# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
"""Probe, not for review: a merge condition against the same predicate as a filter."""

import datetime as dt
import re

import lance
import pyarrow as pa
import pytest

N = None
BASE = pa.table(
    {
        "id": pa.array(range(8), pa.int64()),
        "i": pa.array([1, 3, 5, N, 300, -1, 0, 2], pa.int64()),
        "j": pa.array([1, 1, 2, 3, N, -1, 7, 2], pa.int64()),
        "k": pa.array([1, 2, 2, 3, 4, -1, 7, N], pa.int64()),
        "h": pa.array([1, 3, 5, N, 3, -1, 0, 2], pa.int32()),
        "f": pa.array([0.0, -0.0, 1.5, N, float("nan"), -1.5, 2.0, 0.1], pa.float64()),
        "g": pa.array([0.0, -0.0, 1.5, N, float("nan"), -1.5, 2.0, 0.1], pa.float32()),
        "s": pa.array(["a", "b", N, "d", "", "a", "7", "x"]),
        "t": pa.array(
            [dt.datetime(2026, 1, 1, 0, 0, n) if n != 3 else N for n in range(8)],
            pa.timestamp("s"),
        ),
        "b": pa.array([True, False, N, True, False, N, True, False]),
        "v": ["old"] * 8,
    }
)
NEW = BASE.set_column(BASE.schema.get_field_index("v"), "v", pa.array(["new"] * 8))
ALL = [0, 1, 2, 4, 5, 6, 7]
# Expected rows worked out by hand for the IN list cases.
LISTS = {
    "i NOT IN (1, 2) OR i NOT IN (3, 4)": ALL,
    "NOT (i IN (1, 2) AND i IN (3, 4))": ALL,
    "(i NOT IN (1, 2) OR i NOT IN (3, 4)) = TRUE": ALL,
    "(i IN (1, 2) AND i IN (3, 4)) = FALSE": ALL,
    "(i IN (1, 2) AND i IN (3, 4)) IS NULL": [3],
    "i NOT IN (1, 2) OR b IS NULL OR i NOT IN (3, 4)": [0, 1, 2, 4, 5, 6, 7],
    "((i = 1 OR i = 2) AND (i = 3 OR i = 4)) IS NULL": [3],
    "i IN (j, 100) AND i IN (k, 200)": [0, 5],
    "i IN (1, 2, NULL) AND i IN (2, 3)": [7],
    "h NOT IN (1, 2) OR h NOT IN (3, 4)": ALL,
    "h IN (1, 3.0) AND h IN (1.0, 5)": [0],
    "s NOT IN ('a', 'b') OR s NOT IN ('c', 'd')": [0, 1, 3, 4, 5, 6, 7],
    "f NOT IN (1.5, 2.0) OR f NOT IN (0.1, 3.0)": ALL,
    "i NOT IN (1, 2)": [1, 2, 4, 5, 6],
    "i IN (1, 2) OR i IN (3, 4)": [0, 1, 7],
    "i NOT IN (1, 2) AND i NOT IN (3, 4)": [2, 4, 5, 6],
    "i IN (1, 2, 3) AND i IN (2, 3, 4)": [1, 7],
}
OTHERS = """
CAST(i AS TINYINT) = 44
TRY_CAST(i AS TINYINT) IS NULL
TRY_CAST(i AS TINYINT) != 5
CAST(i AS SMALLINT) = 300
CAST(f AS BIGINT) = 1
CAST(f AS BIGINT) IN (1, 2)
CAST(f AS FLOAT) = CAST(0.1 AS FLOAT)
f = 0.0
f < 0.0
f >= -0.0
f IN (-0.0)
f NOT IN (0.0)
f BETWEEN -0.0 AND 1.5
g = 0.1
g < 0.0
t = TIMESTAMP '2026-01-01 00:00:02.5'
t > TIMESTAMP '2026-01-01 00:00:02.5'
t < TIMESTAMP '2026-01-01 00:00:02.5'
t <= TIMESTAMP '2026-01-01 00:00:02'
TRY_CAST(s AS BIGINT) = 7
b
NOT b
b = TRUE OR i = 3
b IS NOT TRUE
i = i
i / 2 = 1
coalesce(i, 7) = 7
nvl(i, 7) = 7
CASE WHEN b THEN i ELSE j END = 1
s LIKE 'a%'
i NOT BETWEEN 1 AND 3
""".strip().splitlines()
COLUMN = re.compile(r"(?<!['\w.])(i|j|k|h|f|g|s|t|b)(?!['\w(])")


def outcome(fn):
    try:
        return sorted(fn())
    except Exception as e:
        return "ERR " + str(e).split("\n")[0][:120]


def merged(uri, condition, index):
    ds = lance.write_dataset(BASE, uri)
    if index:
        ds.create_scalar_index("id", "BTREE")
    ds.merge_insert("id").when_matched_update_all(condition).execute(NEW)
    rows = ds.to_table(["id", "v"]).to_pylist()
    return [row["id"] for row in rows if row["v"] == "new"]


@pytest.mark.parametrize("index", [False, True], ids=["join", "index"])
@pytest.mark.parametrize("side", ["target", "source"])
@pytest.mark.parametrize("predicate", [*LISTS, *OTHERS])
def test_probe_merge_condition(tmp_path, predicate, side, index):
    ds = lance.write_dataset(BASE, tmp_path / "base")
    want = outcome(lambda: ds.to_table(["id"], filter=predicate)["id"].to_pylist())
    if predicate in LISTS:
        assert want == LISTS[predicate], "the filter is not what I worked out"
    condition = COLUMN.sub(lambda m: f"{side}.{m.group(1)}", predicate)
    got = outcome(lambda: merged(tmp_path / "merge", condition, index))
    if str(want).startswith("ERR") and str(got).startswith("ERR"):
        return
    assert got == want, f"PROBE {side} index={index} {predicate!r}: {got} filter {want}"
