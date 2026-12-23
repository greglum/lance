# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Fork probe for packed23. Not part of a pull request.

A write whose source leaves out part of a packed struct or of a map value must
either be refused, leaving the table as it was, or leave a table that reads
back. Each case fails if the write commits a version that cannot be read.
"""

import lance
import pyarrow as pa
import pytest

PAIR = pa.struct([pa.field("x", pa.int64()), pa.field("y", pa.int64())])
HALF = pa.struct([pa.field("x", pa.int64())])

STORED = {
    "packed_struct": (
        pa.field("w", PAIR, metadata={"lance-encoding:packed": "true"}),
        {"x": 1, "y": 10},
        ({"x": 100}, HALF),
    ),
    "map_value": (
        pa.field("w", pa.map_(pa.string(), PAIR)),
        [("k", {"x": 1, "y": 10})],
        ([("k", {"x": 100})], pa.map_(pa.string(), HALF)),
    ),
}


def append(ds, source):
    lance.write_dataset(source, ds.uri, mode="append")


def insert(ds, source):
    ds.insert(source)


def merge_update(ds, source):
    ds.merge_insert("id").when_matched_update_all().execute(source)


def merge_upsert(ds, source):
    (
        ds.merge_insert("id")
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(source)
    )


WRITES = {
    "append": (append, 2),
    "insert": (insert, 2),
    "merge_update": (merge_update, 1),
    "merge_upsert": (merge_upsert, 1),
}


@pytest.mark.parametrize("write", list(WRITES))
@pytest.mark.parametrize("kind", list(STORED))
def test_partial_whole_field_write_leaves_a_readable_table(tmp_path, kind, write):
    field, value, (patch_value, patch_type) = STORED[kind]
    schema = pa.schema([pa.field("id", pa.int64()), field])
    table = pa.table(
        {"id": pa.array([1], pa.int64()), "w": pa.array([value], field.type)},
        schema=schema,
    )
    ds = lance.write_dataset(table, tmp_path, data_storage_version="2.2")
    do_write, source_id = WRITES[write]
    source = pa.table(
        {
            "id": pa.array([source_id], pa.int64()),
            "w": pa.array([patch_value], patch_type),
        }
    )
    try:
        do_write(ds, source)
    except Exception:
        refused = True
    else:
        refused = False
    latest = lance.dataset(tmp_path)
    rows = latest.to_table().sort_by("id").to_pylist()
    if refused:
        assert latest.version == 1
        assert rows == table.to_pylist()
    else:
        assert rows[0]["id"] == 1
