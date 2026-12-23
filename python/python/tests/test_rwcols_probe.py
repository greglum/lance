# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Fork probe for rwcols23. Not part of the pull request.

Every write mode against every source shape, with and without an index on the
join key. Each cell records what main does today, so the only cell that may
change is `rewrite_columns` with a partial struct that names every column. The
second test checks that a matched row whose struct is null is still refused in
every mode (#13560).
"""

import lance
import pyarrow as pa
import pytest

FULL = pa.struct([pa.field("a", pa.int64()), pa.field("b", pa.int64(), nullable=False)])
PARTIAL = pa.struct([pa.field("a", pa.int64())])

ROWS, COLS = "rewrite_rows", "rewrite_columns"
NOTHING_TO_SKIP = "covers every dataset column"

SOURCES = {
    "full": {"meta": ({"a": 200, "b": 20}, FULL), "extra": 999},
    "omit_column": {"meta": ({"a": 200, "b": 20}, FULL)},
    "partial_struct": {"meta": ({"a": 200}, PARTIAL), "extra": 999},
    "partial_struct_omit_column": {"meta": ({"a": 200}, PARTIAL)},
}

# shape -> (auto, rewrite_rows, rewrite_columns)
EXPECTED = {
    "full": (ROWS, ROWS, NOTHING_TO_SKIP),
    "omit_column": (ROWS, ROWS, COLS),
    "partial_struct": (COLS, COLS, COLS),
    "partial_struct_omit_column": (COLS, COLS, COLS),
}
MODES = ("auto", "rewrite_rows", "rewrite_columns")


def make_dataset(uri, indexed, null_meta=False):
    meta = [
        {"a": 1, "b": 10},
        None if null_meta else {"a": 2, "b": 20},
        {"a": 3, "b": 30},
    ]
    table = pa.table(
        {
            "id": pa.array([0, 1, 2], pa.int64()),
            "meta": pa.array(meta, FULL),
            "extra": pa.array([100, 200, 300], pa.int64()),
        }
    )
    ds = lance.write_dataset(table, uri)
    if indexed:
        ds.create_scalar_index("id", "BTREE")
    return ds


def make_source(shape):
    spec = SOURCES[shape]
    value, data_type = spec["meta"]
    columns = {"id": pa.array([1], pa.int64()), "meta": pa.array([value], data_type)}
    if "extra" in spec:
        columns["extra"] = pa.array([spec["extra"]], pa.int64())
    return pa.table(columns)


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "index"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", list(SOURCES))
def test_write_mode_matrix(tmp_path, shape, mode, indexed):
    ds = make_dataset(tmp_path, indexed)
    expected = EXPECTED[shape][MODES.index(mode)]
    builder = ds.merge_insert("id").when_matched_update_all().write_mode(mode)
    if expected == NOTHING_TO_SKIP:
        with pytest.raises(OSError, match=NOTHING_TO_SKIP):
            builder.execute(make_source(shape))
        return
    builder.execute(make_source(shape))
    ds = lance.dataset(tmp_path)
    fragments = ds.get_fragments()
    if len(fragments) > 1:
        observed = ROWS
    elif any(len(fragment.data_files()) > 1 for fragment in fragments):
        observed = COLS
    else:
        observed = "unchanged layout"
    assert observed == expected
    row = ds.to_table(filter="id = 1").to_pylist()[0]
    assert row["meta"] == {"a": 200, "b": 20}
    assert row["extra"] == SOURCES[shape].get("extra", 200)
    assert ds.count_rows() == 3


@pytest.mark.parametrize("indexed", [False, True], ids=["scan", "index"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", ["partial_struct", "partial_struct_omit_column"])
def test_null_struct_row_is_refused(tmp_path, shape, mode, indexed):
    ds = make_dataset(tmp_path, indexed, null_meta=True)
    before = ds.version
    builder = ds.merge_insert("id").when_matched_update_all().write_mode(mode)
    with pytest.raises(OSError, match="'meta' is null with a partial struct"):
        builder.execute(make_source(shape))
    assert lance.dataset(tmp_path).version == before
