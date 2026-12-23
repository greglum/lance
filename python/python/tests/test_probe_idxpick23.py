# Probe for the draft "prefer an exact scalar index over an earlier inexact one".
# Not part of the PR. A zone map created before a BTREE on a nullable column:
# with the change, one filter can send `x = 7` to the BTREE and keep `x IS NULL`
# on the zone map. Rows must equal the unindexed read for every filter, and at
# least one filter must really take the two-index plan, or the probe proves nothing.
import lance
import pyarrow as pa
import pytest

FILTERS = [
    "x = 7",
    "x IS NULL",
    "(x = 7) IS TRUE",
    "(x = 7) IS NOT TRUE",
    "(x = 7) IS NULL",
    "(x = 7) IS NOT NULL",
    "x = 7 OR x IS NULL",
    "x != 7 OR x IS NULL",
    "NOT (x = 7)",
    "x IN (7, 9) OR x IS NULL",
    "(x = 7 OR x IS NULL) AND id < 3000",
    "(x > 5 AND x < 9) IS TRUE",
    "(x = 7) IS TRUE OR (x = 9) IS TRUE",
]


def _dataset(tmp_path, layout):
    rows = 4000
    x = [None if i % 11 == 0 else i % 23 for i in range(rows)]
    table = pa.table(
        {"id": pa.array(range(rows), pa.int64()), "x": pa.array(x, pa.int64())}
    )
    ds = lance.write_dataset(table, tmp_path / layout, max_rows_per_file=1000)
    ds.create_scalar_index("x", "ZONEMAP", name="x_zonemap")
    ds.create_scalar_index("x", "BTREE", name="x_btree")
    if layout == "unindexed_tail":
        more = pa.table(
            {
                "id": pa.array(range(rows, rows + 500), pa.int64()),
                "x": pa.array(
                    [None if i % 5 == 0 else i % 23 for i in range(500)], pa.int64()
                ),
            }
        )
        ds = lance.write_dataset(more, tmp_path / layout, mode="append")
    elif layout == "deleted_rows":
        ds.delete("id % 7 = 3")
    return lance.dataset(tmp_path / layout)


def _ids(ds, flt, **kwargs):
    return sorted(ds.to_table(filter=flt, columns=["id"], **kwargs)["id"].to_pylist())


@pytest.mark.parametrize("layout", ["all_indexed", "unindexed_tail", "deleted_rows"])
@pytest.mark.parametrize("flt", FILTERS)
def test_probe_rows_equal_the_unindexed_read(tmp_path, layout, flt):
    ds = _dataset(tmp_path, layout)
    want = _ids(ds, flt, use_scalar_index=False)
    assert want, "the filter must select rows, or the comparison is empty"
    assert _ids(ds, flt) == want
    assert ds.count_rows(flt) == len(want)
    limited = ds.to_table(filter=flt, columns=["id"], limit=17)["id"].to_pylist()
    assert limited == want[:17]


def test_probe_some_filter_uses_both_indices(tmp_path):
    ds = _dataset(tmp_path, "all_indexed")
    plans = {
        flt: ds.scanner(filter=flt, columns=["id"]).explain_plan() for flt in FILTERS
    }
    both = [
        flt for flt, plan in plans.items() if "x_zonemap" in plan and "x_btree" in plan
    ]
    btree = [flt for flt, plan in plans.items() if "x_btree" in plan]
    print("PROBE plans naming both indices:", both)
    print("PROBE plans naming the BTREE:", btree)
    for flt, plan in plans.items():
        print(
            "PROBE",
            flt,
            "=>",
            [line.strip() for line in plan.splitlines() if "Index" in line],
        )
    assert btree, "no filter reached the BTREE: the change is not active"
    assert both, (
        "no filter used the zone map and the BTREE together: the mixed plan was not taken"
    )
