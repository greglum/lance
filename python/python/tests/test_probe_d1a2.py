# Probe for two fork drafts, never part of a pull request.
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest

OLD_READ = "Merge transaction was preempted by concurrent transaction CreateIndex"


@pytest.mark.parametrize("column,conflict", [("value", True), ("other", False)])
@pytest.mark.parametrize("rename", [False, True])
def test_cast_after_concurrent_index(tmp_path: Path, column, conflict, rename):
    data = pa.table(
        {
            "id": pa.array([1, 2, 3], pa.int32()),
            "value": pa.array([10, None, 20], pa.int32()),
            "other": pa.array([100, None, 200], pa.int32()),
        }
    )
    lance.write_dataset(data, tmp_path / "t")
    latest = lance.write_dataset(data, tmp_path / "t", mode="append")
    stale = lance.dataset(tmp_path / "t")
    latest.create_scalar_index("value", "BTREE", name="value_idx")
    version = latest.version
    change = {"path": column, "data_type": pa.int64()}
    if rename:
        change["name"] = column + "2"
    if conflict:
        with pytest.raises(Exception, match=OLD_READ):
            stale.alter_columns(change)
    else:
        stale.alter_columns(change)
    now = lance.dataset(tmp_path / "t")
    assert now.version == version + (0 if conflict else 1)
    assert [i.name for i in now.describe_indices()] == ["value_idx"]
    name = column if conflict or not rename else column + "2"
    assert now.schema.field(name).type == (pa.int32() if conflict else pa.int64())
    plan = now.scanner(filter="value = 10").explain_plan()
    assert "ScalarIndexQuery" in plan
    assert now.count_rows("value = 10") == 2


@pytest.mark.parametrize("op", ["add", "drop_other", "rename_value"])
def test_other_schema_changes_keep_a_concurrent_index(tmp_path: Path, op):
    data = pa.table({"value": pa.array([10, None, 20], pa.int32()), "other": [1, 2, 3]})
    latest = lance.write_dataset(data, tmp_path / "t")
    stale = lance.dataset(tmp_path / "t")
    latest.create_scalar_index("value", "BTREE", name="value_idx")
    if op == "add":
        stale.add_columns({"extra": "other + 1"})
    elif op == "drop_other":
        stale.drop_columns(["other"])
    else:
        stale.alter_columns({"path": "value", "name": "value2"})
    now = lance.dataset(tmp_path / "t")
    assert [i.name for i in now.describe_indices()] == ["value_idx"]
    column = "value2" if op == "rename_value" else "value"
    assert now.count_rows(f"{column} = 10") == 1


def test_cast_over_a_cleaned_index_version_of_an_empty_table(tmp_path: Path):
    schema = pa.schema([pa.field("vector", pa.list_(pa.float32(), 16))])
    latest = lance.write_dataset(schema.empty_table(), tmp_path / "t", schema=schema)
    assert latest.get_fragments() == []
    stale = lance.dataset(tmp_path / "t")
    latest = latest.create_index(
        "vector", "IVF_FLAT", num_partitions=1, metric="l2", name="vector_idx"
    )
    index_version = latest.version
    latest.update_config({"probe": "1"})
    latest = lance.dataset(tmp_path / "t")
    assert latest.version > index_version
    manifests = tmp_path / "t" / "_versions"
    kept = lance.dataset(tmp_path / "t", version=index_version)
    assert kept.version == index_version
    names = sorted(p.name for p in manifests.iterdir())
    target = [
        n
        for n in names
        if n.split(".")[0] in (str(index_version), str(2**64 - 1 - index_version))
    ]
    assert len(target) == 1, names
    (manifests / target[0]).unlink()
    with pytest.raises(Exception, match=rf"versions \[{index_version}\]"):
        stale.alter_columns({"path": "vector", "data_type": pa.list_(pa.float16(), 16)})
    now = lance.dataset(tmp_path / "t")
    assert now.version == latest.version
    assert [i.name for i in now.describe_indices()] == ["vector_idx"]


def points(name="geoarrow.point"):
    xy = pa.StructArray.from_arrays(
        [pa.array([1.0, 0.0, 50.0]), pa.array([1.0, 0.0, 50.0])],
        fields=[
            pa.field("x", pa.float64(), nullable=False),
            pa.field("y", pa.float64(), nullable=False),
        ],
        mask=pa.array([False, True, False]),
    )
    meta = {"ARROW:extension:name": name, "ARROW:extension:metadata": "{}"}
    schema = pa.schema(
        [pa.field("id", pa.int32()), pa.field("point", xy.type, metadata=meta)]
    )
    return pa.table([pa.array([0, 1, 2], pa.int32()), xy], schema=schema)


BOX = "ST_GeomFromText('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))')"


def test_drop_and_rename_a_child_of_a_geo_column(tmp_path: Path):
    ds = lance.write_dataset(points(), tmp_path / "t")
    ds = lance.write_dataset(points(), tmp_path / "t", mode="append")
    ds.create_scalar_index("point", "RTREE", name="point_idx")
    ds = lance.dataset(tmp_path / "t")
    version, schema = ds.version, ds.schema
    with pytest.raises(Exception, match='Cannot drop column "point.x"'):
        ds.drop_columns(["point.x"])
    with pytest.raises(Exception, match='Cannot rename column "point.x"'):
        ds.alter_columns({"path": "point.x", "name": "lon"})
    ds = lance.dataset(tmp_path / "t")
    assert ds.version == version and ds.schema == schema
    assert [i.name for i in ds.describe_indices()] == ["point_idx"]
    ids = ds.to_table(filter=f"ST_Intersects(point, {BOX})")["id"].to_pylist()
    assert ids == [0, 0]
    ds.alter_columns({"path": "point", "name": "loc"})
    ds = lance.dataset(tmp_path / "t")
    ids = ds.to_table(filter=f"ST_Intersects(loc, {BOX})")["id"].to_pylist()
    assert ids == [0, 0]
    ds.drop_columns(["loc.x", "loc.y"])
    ds = lance.dataset(tmp_path / "t")
    assert ds.schema.names == ["id"]
    assert ds.describe_indices() == []


def test_children_of_a_plain_struct_can_still_be_dropped_and_renamed(tmp_path: Path):
    table = points()
    plain = table.replace_schema_metadata(None).cast(
        pa.schema([table.schema.field(0), table.schema.field(1).remove_metadata()])
    )
    ds = lance.write_dataset(plain, tmp_path / "t")
    ds.alter_columns({"path": "point.y", "name": "lat"})
    ds.drop_columns(["point.x"])
    ds = lance.dataset(tmp_path / "t")
    assert [f.name for f in ds.schema.field("point").type] == ["lat"]
    assert np.isclose(ds.to_table()["point"].to_pylist()[2]["lat"], 50.0)
