# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
"""Random filters over IN lists and equalities against SQL three-valued logic.
Not for the pull request."""

import random
from collections import Counter

import lance
import pyarrow as pa
import pytest

ROWS = [
    {
        "id": i,
        "x": x,
        "y": y,
        "s": None if x is None else "abcdefgh"[x],
        "f": None if x is None else x + 0.5,
    }
    for i, (x, y) in enumerate(
        [(x, y) for x in [1, 2, 3, 4, 5, 6, None] for y in [1, 2, None]]
    )
]
FIXED = {
    "NOT ((x = 1 OR x = 2) AND (x = 3 OR x = 4))": "or_chains",
    "((x = 1 OR x = 2) AND (x = 3 OR x = 4)) IS NULL": "or_chains",
    "((x = 1 OR x = 2) AND (x = 3 OR x = 4)) = FALSE": "or_chains",
    "NOT ((x = 1 OR x = 2) AND x IN (3, 4))": "or_chain_and_list",
    "NOT ((x IN (1, 2) OR x IN (5, 6)) AND x IN (3, 4))": "joined_in",
    "NOT (x NOT IN (1, 2) AND x NOT IN (3, 4) AND x IN (1, 3))": "joined_not_in",
    "(x NOT IN (1, 2) AND x NOT IN (3, 5)) OR x NOT IN (4, 6)": "joined_not_in",
    "NOT ((s = 'b' OR s = 'c') AND (s = 'd' OR s = 'e'))": "or_chains_string",
    "NOT ((NOT (x != 1) OR x = 2) AND (x = 3 OR x = 4))": "or_chains_not",
    "NOT ((1 = x OR x = 1 + 1) AND (x = 3 OR x = 4))": "or_chains_constants",
    "NOT ((f = 1.5 OR f = 2.5) AND (f = 3.5 OR f = 4.5))": "or_chains_float",
    "NOT ((f IN (1.5, 2.5) OR f IN (5.5, 6.5)) AND f IN (3.5, 4.5))": "joined_in_f",
    "NOT (f NOT IN (1.5, 2.5) AND f NOT IN (3.5, 4.5) AND f IN (1.5, 3.5))": "nots_f",
    "(f NOT IN (1.5, 2.5) AND f NOT IN (3.5, 5.5)) OR f NOT IN (4.5, 6.5)": "nots_or_f",
    "NOT ((x IN (1, 2, 3) OR x NOT IN (2, 3)) = FALSE)": "equal_false",
    "NOT ((f IN (1.5, 2.5) OR f NOT IN (2.5)) = FALSE)": "equal_false_f",
    "((x NOT IN (1, 2)) = FALSE AND x IN (3, 4)) IS NULL": "equal_false_list",
    "(x IN (1, 2)) = FALSE OR x NOT IN (3, 4)": "equal_false_or",
    "NOT ((CAST(x AS BIGINT) = 1 OR CAST(x AS BIGINT) = 2) AND x IN (3, 4))": "cast",
}



def three_and(a, b):
    if a is False or b is False:
        return False
    return None if a is None or b is None else True


def three_or(a, b):
    if a is True or b is True:
        return True
    return None if a is None or b is None else False


def three_not(a):
    return None if a is None else not a


TESTS = {
    "IS NULL": lambda a: a is None,
    "IS TRUE": lambda a: a is True,
    "IS NOT TRUE": lambda a: a is not True,
    "IS FALSE": lambda a: a is False,
    "= FALSE": three_not,
    "!= FALSE": lambda a: a,
    "!= TRUE": three_not,
}


def literal(column, value):
    if column == "f":
        return f"{value}.5"
    return f"'{'abcdefgh'[value]}'" if column == "s" else str(value)


def leaf(rng, main):
    column = rng.choice([main] * 9 + ["y"])
    name = "y" if column == "y" else "x"
    kinds = ["="] * 6 + ["in"] * 4 + ["not in"] * 3 + ["!=", "<", "is null"]
    kind = rng.choice(kinds)
    if kind in ("in", "not in"):
        values = rng.sample(range(1, 7), rng.choice([1, 2, 3, 4]))
        text = ", ".join(literal(column, value) for value in values)
        sql = f"{column} {kind.upper()} ({text})"
        found = kind == "in"
        return sql, lambda r: None if r[name] is None else (r[name] in values) == found
    if kind == "is null":
        return f"{column} IS NULL", lambda r: r[name] is None
    value = rng.randint(1, 6)
    test = {
        "=": lambda v: v == value,
        "!=": lambda v: v != value,
        "<": lambda v: v < value,
    }[kind]
    sql = f"{column} {kind} {literal(column, value)}"
    return sql, lambda r: None if r[name] is None else test(r[name])


def tree(rng, depth, main):
    if depth == 0 or rng.random() < 0.1:
        return leaf(rng, main)
    kind = rng.choice(["and"] * 6 + ["or"] * 6 + ["not", *TESTS])
    left, f = tree(rng, depth - 1, main)
    if kind == "not":
        return f"NOT ({left})", lambda r: three_not(f(r))
    if kind in TESTS:
        return f"({left}) {kind}", lambda r: TESTS[kind](f(r))
    right, g = tree(rng, depth - 1, main)
    join = three_and if kind == "and" else three_or
    return f"({left}) {kind.upper()} ({right})", lambda r: join(f(r), g(r))


@pytest.fixture(scope="module", params=[False, True], ids=["scan", "index"])
def dataset(request, tmp_path_factory):
    schema = pa.schema(
        [
            ("id", pa.int64()),
            ("x", pa.int32()),
            ("y", pa.int32()),
            ("s", pa.string()),
            ("f", pa.float64()),
        ]
    )
    table = pa.Table.from_pylist(ROWS, schema=schema)
    uri = str(tmp_path_factory.mktemp("probe") / "t")
    ds = lance.write_dataset(table, uri, max_rows_per_file=8)
    if request.param:
        ds.create_scalar_index("x", "BTREE")
        ds.create_scalar_index("s", "BITMAP")
        ds.create_scalar_index("f", "BTREE")
    return ds


def ids(ds, sql):
    return sorted(ds.to_table(columns=["id"], filter=sql)["id"].to_pylist())


def expected_fixed(sql):
    # Every other filter here is true for all values and NULL for a NULL.
    from_null = [r["id"] for r in ROWS if r["x"] is None]
    if "IS NULL" in sql:
        return from_null
    return [r["id"] for r in ROWS if r["x"] is not None]


@pytest.mark.parametrize("sql", FIXED)
def test_probe_fixed(dataset, sql):
    assert ids(dataset, sql) == expected_fixed(sql), f"PROBE {FIXED[sql]} {sql}"


@pytest.mark.parametrize("main", ["x", "s", "f"])
@pytest.mark.parametrize("depth, count", [(2, 600), (3, 900), (4, 600)])
def test_probe_random(dataset, depth, count, main):
    rng = random.Random(f"{depth} {main}")
    wrong, errors = [], Counter()
    for _ in range(count):
        inner, f = tree(rng, depth, main)
        kind = rng.choice(["NOT", *TESTS])
        if kind == "NOT":
            sql, evaluate = f"NOT ({inner})", lambda r, f=f: three_not(f(r))
        else:
            sql = f"({inner}) {kind}"
            evaluate = lambda r, f=f, kind=kind: TESTS[kind](f(r))  # noqa: E731
        want = [r["id"] for r in ROWS if evaluate(r) is True]
        try:
            got = ids(dataset, sql)
        except Exception as e:
            errors[str(e)[:120]] += 1
            continue
        if got != want:
            wrong.append((len(sql), sql, got, want))
    wrong.sort()
    print(f"PROBE {main} depth={depth} count={count} wrong={len(wrong)} errors={dict(errors)}")
    for _, sql, got, want in wrong[:12]:
        print(f"PROBE   {sql}\nPROBE     got {got} want {want}")
    assert not wrong and not errors, f"{len(wrong)} wrong, {dict(errors)}"
