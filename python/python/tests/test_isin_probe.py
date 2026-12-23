# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Fork probe for isin23. Not part of the pull request.

Runs `isin` on eleven numeric columns with 33 value sets, plain and negated,
with and without a BTREE index, and compares the Lance expression filter with
PyArrow's own table filter. The cases where both return rows and the rows
differ must be exactly the ones the pull request body lists as not covered.
"""

import decimal

import lance
import pyarrow as pa
import pyarrow.compute as pc

D = decimal.Decimal
NAN, INF = float("nan"), float("inf")
B53 = 1 << 53
FLOATS = [0.1, 0.5, 0.7, -0.0, 0.0, 1.0, 2.0, INF, -INF, NAN, None]


def ints(lo, hi, extra=()):
    return [0, 1, 2, 5, lo, hi, *extra, None]


COLUMNS = {
    "float32": (pa.float32(), FLOATS),
    "float64": (pa.float64(), FLOATS),
    "int8": (pa.int8(), ints(-128, 127)),
    "int16": (pa.int16(), ints(-(1 << 15), (1 << 15) - 1)),
    "int32": (pa.int32(), ints(-(1 << 31), (1 << 31) - 1)),
    "int64": (pa.int64(), ints(-(1 << 63), (1 << 63) - 1, (B53, B53 + 1))),
    "uint8": (pa.uint8(), ints(0, 255)),
    "uint16": (pa.uint16(), ints(0, (1 << 16) - 1)),
    "uint32": (pa.uint32(), ints(0, (1 << 32) - 1)),
    "uint64": (pa.uint64(), ints(0, (1 << 64) - 1, (B53, B53 + 1))),
    "decimal(10,2)": (
        pa.decimal128(10, 2),
        [D("0.10"), D("0.50"), D("1.00"), D("1.50"), D("2.00"), None],
    ),
}

VALUE_SETS = {
    "[0.1]": [0.1],
    "[0.5]": [0.5],
    "[0.1, 0.7]": [0.1, 0.7],
    "[1.0]": [1.0],
    "[1.5]": [1.5],
    "[1.0, 1.5]": [1.0, 1.5],
    "[0.0]": [0.0],
    "[-0.0]": [-0.0],
    "[inf]": [INF],
    "[nan]": [NAN],
    "[1e300]": [1e300],
    "[3.5e38]": [3.5e38],
    "[float(2^53)]": [float(B53)],
    "[float(2^63)]": [float(1 << 63)],
    "[-1.0]": [-1.0],
    "[127.0]": [127.0],
    "[255.5]": [255.5],
    "[1]": [1],
    "[1, 2]": [1, 2],
    "[0]": [0],
    "[300]": [300],
    "[-1]": [-1],
    "[2^53]": [B53],
    "[2^53+1]": [B53 + 1],
    "[2^40]": [1 << 40],
    "f32[0.1]": pa.array([0.1], pa.float32()),
    "f32[0.5, 1.0]": pa.array([0.5, 1.0], pa.float32()),
    "f64[0.1]": pa.array([0.1], pa.float64()),
    "i8[1, 2]": pa.array([1, 2], pa.int8()),
    "i64[1, 2]": pa.array([1, 2], pa.int64()),
    "u64[1, 2^63]": pa.array([1, 1 << 63], pa.uint64()),
    "dec[0.10]": pa.array([D("0.10")], pa.decimal128(10, 2)),
    "dec3[0.105]": pa.array([D("0.105")], pa.decimal128(10, 3)),
}

# (column, value set) pairs whose rows differ from PyArrow once the fix is in:
# the two zeros, which Lance does not tell apart, and finite values that
# float32 cannot hold. Each stands for four cases: plain and negated, with and
# without an index.
NOT_COVERED = {
    ("float32", "[0.0]"),
    ("float32", "[-0.0]"),
    ("float32", "[0]"),
    ("float32", "[1e300]"),
    ("float32", "[3.5e38]"),
    ("float64", "[0.0]"),
    ("float64", "[-0.0]"),
    ("float64", "[0]"),
}


def rows(fn):
    try:
        return sorted(fn())
    except Exception:  # noqa: BLE001
        return None


def test_isin_differs_from_pyarrow_only_where_expected(tmp_path):
    cols = {"id": pa.array(range(11))}
    for name, (data_type, values) in COLUMNS.items():
        cols[name] = pa.array((values + [None] * 11)[:11], data_type)
    table = pa.table(cols)

    cases = 0
    compared = 0
    differs = set()
    for index in (None, "BTREE"):
        ds = lance.write_dataset(table, tmp_path / str(index))
        if index:
            for name in COLUMNS:
                try:
                    ds.create_scalar_index(name, index)
                except Exception:  # noqa: BLE001
                    pass
        for name in COLUMNS:
            for label, value_set in VALUE_SETS.items():
                for negated in (False, True):
                    try:
                        expr = pc.field(name).isin(value_set)
                    except Exception:  # noqa: BLE001
                        continue
                    if negated:
                        # ~isin differs on null rows for another reason, so
                        # compare the rows that hold a value.
                        expr = ~expr & pc.field(name).is_valid()
                    cases += 1
                    expected = rows(lambda: table.filter(expr)["id"].to_pylist())
                    actual = rows(
                        lambda: ds.to_table(columns=["id"], filter=expr)[
                            "id"
                        ].to_pylist()
                    )
                    if expected is None or actual is None:
                        continue
                    compared += 1
                    if expected != actual:
                        differs.add((name, label, negated, index))

    assert cases == 1452
    assert compared >= 1100
    want = {
        (name, label, negated, index)
        for name, label in NOT_COVERED
        for negated in (False, True)
        for index in (None, "BTREE")
    }
    extra = sorted(differs - want, key=str)
    missing = sorted(want - differs, key=str)
    assert not extra and not missing, f"extra {extra} missing {missing}"
