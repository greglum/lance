# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Fork probe, not part of a pull request: dropping one child of a packed struct
must either be refused or leave the other child readable."""

import lance
import pyarrow as pa
import pytest


@pytest.mark.parametrize("child", ["x", "y", "z"])
@pytest.mark.parametrize("version", ["2.0", "2.1", "2.2", "2.3"])
def test_drop_child_of_packed_struct(tmp_path, version, child):
    names = ["x", "y", "z"]
    packed = pa.field(
        "w",
        pa.struct([(n, pa.int64()) for n in names]),
        metadata={"lance-encoding:packed": "true"},
    )
    rows = [{"id": i, "w": {"x": i, "y": i * 10, "z": i * 100}} for i in range(1, 7)]
    table = pa.Table.from_pylist(rows, schema=pa.schema([("id", pa.int64()), packed]))
    ds = lance.write_dataset(
        table, tmp_path, data_storage_version=version, max_rows_per_file=3
    )
    try:
        ds.drop_columns([f"w.{child}"])
    except (OSError, ValueError) as err:
        assert "packed struct" in str(err)
        assert lance.dataset(tmp_path).to_table() == table
        return
    want = [{n: v for n, v in row["w"].items() if n != child} for row in rows]
    ds = lance.dataset(tmp_path)
    assert ds.to_table()["w"].to_pylist() == want
    assert ds.take([4], columns=["w"])["w"].to_pylist() == [want[4]]
    kept = "x" if child != "x" else "y"
    found = ds.to_table(filter=f"w.{kept} = {want[1][kept]}")
    assert found["id"].to_pylist() == [2]
    ds.optimize.compact_files(target_rows_per_fragment=100)
    assert lance.dataset(tmp_path).to_table()["w"].to_pylist() == want
