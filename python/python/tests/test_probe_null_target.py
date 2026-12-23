# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
"""Probe only, not for review: partial struct updates of null target structs on current main."""

import lance
import pyarrow as pa
import pytest

META = pa.struct([pa.field("a", pa.int64()), pa.field("b", pa.int64(), nullable=False)])
ROWS = [{"a": 10, "b": 100}, None, {"a": 30, "b": 300}, {"a": 40, "b": 50}]
PARTIAL = pa.struct([pa.field("a", pa.int64())])
MESSAGE = "Cannot update a matched row where 'meta' is null with a partial struct"


@pytest.fixture(params=[(v, i) for v in ("2.1", "2.2") for i in ("scan", "index", "stale")])
def ds(request, tmp_path):
    version, path = request.param
    table = pa.table(
        {"id": pa.array([0, 1, 2, 3], pa.int64()), "meta": pa.array(ROWS, META)},
        schema=pa.schema([pa.field("id", pa.int64()), pa.field("meta", META)]),
    )
    first = table.slice(0, 2) if path == "stale" else table
    ds = lance.write_dataset(first, tmp_path, max_rows_per_file=2, data_storage_version=version)
    if path != "scan":
        ds.create_scalar_index("id", "BTREE")
    if path == "stale":
        ds = lance.write_dataset(table.slice(2), tmp_path, mode="append")
    return ds


def source(ids):
    metas = pa.array([{"a": 1000 + i} for i in ids], PARTIAL)
    return pa.table({"id": pa.array(ids, pa.int64()), "meta": metas})


def rows(ds):
    table = lance.dataset(ds.uri).to_table().sort_by("id")
    return dict(zip(table["id"].to_pylist(), table["meta"].to_pylist()))


@pytest.mark.parametrize("ids", [[1], [0, 1], [0, 1, 2, 3], [3, 2, 1]])
def test_null_target_is_rejected(ds, ids):
    version = lance.dataset(ds.uri).version
    with pytest.raises(OSError, match=MESSAGE):
        ds.merge_insert("id").when_matched_update_all().execute(source(ids))
    assert lance.dataset(ds.uri).version == version
    assert rows(ds) == dict(enumerate(ROWS))


@pytest.mark.parametrize("ids", [[0], [0, 2, 3], [2, 3]])
def test_valid_target_keeps_omitted_field(ds, ids):
    stats = ds.merge_insert("id").when_matched_update_all().execute(source(ids))
    assert stats["num_updated_rows"] == len(ids)
    want = {i: {"a": 1000 + i, "b": ROWS[i]["b"]} if i in ids else ROWS[i] for i in range(4)}
    assert rows(ds) == want


def test_condition_on_omitted_field_filters_null_target(ds):
    """The condition reads `b`, which the source omits, so the join carries it too (#13554)."""
    merge = ds.merge_insert("id").when_matched_update_all(condition="target.meta.b > 100")
    assert merge.execute(source([0, 1, 2, 3]))["num_updated_rows"] == 1
    assert rows(ds) == {0: ROWS[0], 1: None, 2: {"a": 1002, "b": 300}, 3: ROWS[3]}


@pytest.mark.parametrize("condition", ["target.meta.b IS NULL", "target.id >= 0"])
def test_condition_that_keeps_null_target_is_rejected(ds, condition):
    with pytest.raises(OSError, match=MESSAGE):
        ds.merge_insert("id").when_matched_update_all(condition=condition).execute(
            source([0, 1, 2, 3])
        )
    assert rows(ds) == dict(enumerate(ROWS))


def test_insert_beside_valid_updates(ds):
    full = pa.table(
        {"id": pa.array([1, 9], pa.int64()), "meta": pa.array([{"a": 7, "b": 8}] * 2, META)},
        schema=pa.schema([pa.field("id", pa.int64()), pa.field("meta", META)]),
    )
    ds.merge_insert("id").when_matched_update_all().when_not_matched_insert_all().execute(full)
    assert rows(ds) == {**dict(enumerate(ROWS)), 1: {"a": 7, "b": 8}, 9: {"a": 7, "b": 8}}
