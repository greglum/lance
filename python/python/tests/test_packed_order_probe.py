# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Fork probe for packedorder23. Not part of a pull request.

A source may list the fields of a struct in another order than the table. The
values must stay with their field names, for a packed struct as for a plain one.
"""

import lance
import pyarrow as pa
import pytest

PACKED = {"lance-encoding:packed": "true"}
XY = pa.struct([("x", pa.int64()), ("y", pa.int64())])
YX = pa.struct([("y", pa.int64()), ("x", pa.int64())])
XS = pa.struct([("x", pa.int64()), ("s", pa.int32())])
SX = pa.struct([("s", pa.int32()), ("x", pa.int64())])

CASES = {
    "plain": (pa.field("w", XY), YX, {"x": 2, "y": 20}),
    "packed": (pa.field("w", XY, metadata=PACKED), YX, {"x": 2, "y": 20}),
    "packed_two_types": (pa.field("w", XS, metadata=PACKED), SX, {"x": 2, "s": 20}),
    "packed_in_plain": (
        pa.field("w", pa.struct([pa.field("p", XY, metadata=PACKED)])),
        pa.struct([("p", YX)]),
        {"p": {"x": 2, "y": 20}},
    ),
}


@pytest.mark.parametrize("version", ["2.0", "2.2"])
@pytest.mark.parametrize("write", ["append", "insert", "merge_insert"])
@pytest.mark.parametrize("kind", list(CASES))
def test_reordered_struct_keeps_its_values(tmp_path, kind, write, version):
    field, source_type, value = CASES[kind]
    schema = pa.schema([pa.field("id", pa.int64()), field])
    first = pa.table(
        {"id": pa.array([1], pa.int64()), "w": pa.array([value], field.type)},
        schema=schema,
    )
    ds = lance.write_dataset(first, tmp_path, data_storage_version=version)
    source = pa.table(
        {"id": pa.array([2], pa.int64()), "w": pa.array([value], source_type)}
    )
    if write == "append":
        lance.write_dataset(source, tmp_path, mode="append")
    elif write == "insert":
        ds.insert(source)
    else:
        ds.merge_insert("id").when_not_matched_insert_all().execute(source)
    rows = lance.dataset(tmp_path).to_table().sort_by("id")["w"].to_pylist()
    assert rows == [value, value]


@pytest.mark.parametrize("version", ["legacy", "2.0", "2.2"])
@pytest.mark.parametrize("order", ["same", "reordered"])
@pytest.mark.parametrize("columns", ["all", "one_left_out"])
@pytest.mark.parametrize("packed", [True, False])
def test_merge_with_reordered_struct_keeps_other_rows(
    tmp_path, packed, columns, order, version
):
    """A merge must not change rows that the source does not name.

    A refused merge also passes, as long as the table is unchanged.
    """
    if version == "legacy" and not packed:
        pytest.skip("the plain control needs only the 2.x files")
    field = pa.field("w", XY, metadata=PACKED if packed else None)
    rows = [{"x": 1, "y": 10}, {"x": 3, "y": 30}]
    table = pa.table(
        {
            "id": pa.array([1, 3], pa.int64()),
            "w": pa.array(rows, XY),
            "extra": pa.array([7, 9], pa.int64()),
        },
        schema=pa.schema([("id", pa.int64()), field, ("extra", pa.int64())]),
    )
    ds = lance.write_dataset(table, tmp_path, data_storage_version=version)
    new = {"x": 100, "y": 200}
    source = {
        "id": pa.array([1], pa.int64()),
        "w": pa.array([new], XY if order == "same" else YX),
    }
    if columns == "all":
        source["extra"] = pa.array([7], pa.int64())
    expected = [new, rows[1]]
    try:
        ds.merge_insert("id").when_matched_update_all().execute(pa.table(source))
    except Exception:
        # Only the shape that corrupts rows today may be refused.
        assert packed and order == "reordered" and columns == "one_left_out"
        assert version != "legacy"
        expected = rows
    stored = lance.dataset(tmp_path).to_table().sort_by("id")["w"].to_pylist()
    assert stored == expected


@pytest.mark.parametrize("write", ["append", "merge_one_left_out"])
@pytest.mark.parametrize("rest", [("b", pa.int64(), 5), ("s", pa.string(), "one")])
def test_reordered_struct_inside_a_packed_struct(tmp_path, rest, write):
    """2.3 files can hold a plain struct inside a packed one."""
    name, type_, other = rest
    field = pa.field("w", pa.struct([("a", XY), (name, type_)]), metadata=PACKED)
    rows = [{"a": {"x": n, "y": 10 * n}, name: other} for n in (1, 3)]
    table = pa.table(
        {
            "id": pa.array([1, 3], pa.int64()),
            "w": pa.array(rows, field.type),
            "extra": pa.array([7, 9], pa.int64()),
        },
        schema=pa.schema([("id", pa.int64()), field, ("extra", pa.int64())]),
    )
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.3")
    new = {"a": {"x": 2, "y": 20}, name: other}
    source = {
        "id": pa.array([5 if write == "append" else 1], pa.int64()),
        "w": pa.array([new], pa.struct([("a", YX), (name, type_)])),
    }
    if write == "append":
        source["extra"] = pa.array([11], pa.int64())
        lance.write_dataset(pa.table(source), tmp_path, mode="append")
        expected = [*rows, new]
    else:
        ds.merge_insert("id").when_matched_update_all().execute(pa.table(source))
        expected = [new, rows[1]]
    stored = lance.dataset(tmp_path).to_table().sort_by("id")["w"].to_pylist()
    assert stored == expected
