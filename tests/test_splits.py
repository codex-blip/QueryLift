import sqlite3

import pytest

from querylift.splits import (
    choose_val_dbs, content_links, group_families, schema_links, share_a_table, table_columns, text_values,
)


def schema(db_id, **tables):
    names = list(tables)
    columns = [[-1, "*"]] + [[i, c] for i, t in enumerate(names) for c in tables[t].split()]
    return {"db_id": db_id, "table_names_original": names, "column_names_original": columns}


def test_databases_linked_through_a_chain_form_one_family():
    schemas = [
        schema("a", Student="id name age sex"),
        schema("b", student="ID Name Age sex", club="cid title place"),
        schema("c", Club="cid title place"),
        schema("d", other="x y z"),
    ]
    links = schema_links(schemas)
    assert set(links) == {("a", "b"), ("b", "c")}
    assert group_families("abcd", links) == [["a", "b", "c"], ["d"]]


def test_names_are_normalised():
    ours = table_columns(schema("x", Artist="ArtistId Name", Invoice_Lines="invoice_line_id Unit_Price"))
    assert ours == table_columns(schema("y", artists="id name", InvoiceLine="InvoiceLineId UnitPrice"))


@pytest.mark.parametrize("a, b, linked", [
    ("t: a b", "t: a b", False),
    ("t: a b c", "t: a b c", True),
    ("t: a b c", "t: a b c d e f", True),
    ("t: a b c", "t: a b c d e f g", False),
    ("t: a b c d", "u: a b c d", False),
    ("t: a b c d e", "u: a b c d e", True),
    ("t: a b c d e", "u: a b c d e f g", False),
], ids=["too few columns", "identical", "exactly half", "below half", "other name, too few",
        "other name, identical", "other name, below 80%"])
def test_share_a_table(a, b, linked):
    a, b = ({name: set(cols.split())} for name, cols in (x.split(":") for x in (a, b)))
    assert share_a_table(a, b) is linked
    assert share_a_table(b, a) is linked


def test_content_links_need_rare_values_in_similar_amounts():
    names = {f"person {i}" for i in range(10)}
    countries = {f"country {i}" for i in range(10)}
    values = {
        "a": {"t.name": names, "t.country": countries},
        "b": {"u.who": names | {"extra"}, "u.land": countries},
        "c": {"v.land": countries},
        "d": {"w.land": countries},
        "e": {"list.all": names | {f"other {i}" for i in range(100)}},
    }
    assert set(content_links(values)) == {("a", "b")}


def test_text_values_reads_every_text_column(tmp_path):
    path = tmp_path / "d.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE "my table"("full name" TEXT, n INT);
        INSERT INTO "my table" VALUES (' Alice B ', 1), ('ALICE B', 2), ('Bob', 3), (NULL, 4);
    """)
    conn.close()
    assert text_values(path, schema("d", **{"my table": ""}) | {
        "column_names_original": [[-1, "*"], [0, "full name"], [0, "n"]]
    }) == {"my table.full name": {"alice b"}}


def make_problem():
    schemas = [schema(f"db{i}", **{f"t{i}": "p q r", f"u{i}": "s"}) for i in range(30)]
    schemas += [schema(f"big{i}", shared="a b c d") for i in range(6)]
    schemas += [schema(f"pair{i}", twin="e f g h") for i in range(2)]
    schemas += [schema("huge", h="h i j")]
    levels = ("easy", "medium", "hard", "extra")
    examples = [
        {"db_id": s["db_id"], "hardness": levels[(i + j) % 4]}
        for i, s in enumerate(schemas) for j in range(40 if s["db_id"] == "huge" else 10)
    ]
    families = group_families([s["db_id"] for s in schemas] + ["unlabelled"], schema_links(schemas))
    return examples, schemas, families


def test_choice_is_deterministic_keeps_families_whole_and_respects_the_cap():
    examples, schemas, families = make_problem()
    args = dict(n_dbs=20, size_range=(200, 230), n_candidates=300)
    first, info = choose_val_dbs(examples, schemas, families, seed=1, **args)
    assert first == choose_val_dbs(list(reversed(examples)), schemas, families, seed=1, **args)[0]
    assert len(first) == 20 and 0 < info["eligible_candidates"] <= 300
    assert not any(db.startswith("big") for db in first)
    assert not first & {"huge", "unlabelled"}
    assert len({db for db in first if db.startswith("pair")}) in (0, 2)


def test_impossible_size_is_an_error():
    examples, schemas, families = make_problem()
    with pytest.raises(ValueError):
        choose_val_dbs(examples, schemas, families, seed=1, n_dbs=8, size_range=(1, 2), n_candidates=10)
