# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Fork probe for isin23 on top of #13548. Not part of a pull request.

`isin` with a float list must agree with PyArrow on a column that holds nulls,
also below a negation.
"""

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pytest

VALUES = {
    "f32": (pa.float32(), [0.1, 0.5, None, 0.7], [0.1, 0.7]),
    "i64": (pa.int64(), [2**53, 2**53 + 1, None, 5], [float(2**53), 5.0]),
    "u64": (pa.uint64(), [2**53, 2**53 + 1, None, 5], [float(2**53), 5.0]),
}
FORMS = {
    "plain": lambda e: e,
    "not": lambda e: ~e,
    "equals_false": lambda e: e == pc.scalar(False),
    "not_or": lambda e: ~(e | (pc.field("id") == 1)),
    "not_and": lambda e: ~(e & (pc.field("id") < 3)),
    "is_null": lambda e: e.is_null(),
}


@pytest.mark.parametrize("index", [None, "BTREE", "BITMAP"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("column", list(VALUES))
def test_isin_float_list_with_nulls(tmp_path, column, form, nested, index):
    if nested and index:
        pytest.skip("the index is on the top-level column")
    type_, values, wanted = VALUES[column]
    column_values = pa.array(values, type_)
    table = pa.table(
        {
            "id": pa.array(range(4), pa.int64()),
            "x": column_values,
            "s": pa.StructArray.from_arrays([column_values], ["x"]),
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    if index:
        ds.create_scalar_index("x", index)
    field = pc.field("s", "x") if nested else pc.field("x")
    expr = FORMS[form](field.isin(wanted))
    expected = table.filter(expr)["id"].to_pylist()
    assert ds.to_table(filter=expr)["id"].to_pylist() == expected
    assert ds.count_rows(filter=expr) == len(expected)
    ds.delete(expr)
    left = ds.to_table()["id"].to_pylist()
    assert left == [n for n in range(4) if n not in expected]
