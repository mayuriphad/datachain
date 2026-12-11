"""User-scenario tests for signal names colliding with flat ``__`` or trailing ``_``."""

import json

import pytest

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.dc.utils import Sys
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.utils import DataChainColumnError, DataChainParamsError
from datachain.sql.types import Int64, String


class ValueUnionOuter(DataModel):
    v: int | str | None = None


class Inner(DataModel):
    x: int = 0


class Other(DataModel):
    y: int = 0


class InnerUnionOuter(DataModel):
    v: Inner


class NullableInnerOuter(DataModel):
    inner: Inner | None = None


class RequiredInnerOuter(DataModel):
    inner: Inner


class ScalarInner(DataModel):
    inner: int = 0


class Item(DataModel):
    name: str
    val: int


class JsonSpec(DataModel):
    a: int
    a_: Inner


class AllDefaults(DataModel):
    x: int | None = None


def test_top_level_dunder_alongside_nested_union(test_session):
    """Top-level ``o__v`` remains independent of nested union field ``o.v``.

    Verifies that ``mutate``, ``group_by``, ``distinct``, ``select``,
    ``select_except``, ``diff``, and scalar functions on ``o__v`` do not collide
    with the ``o.v`` union subtree.
    """
    rows = dc.read_values(
        id=[1, 2, 3, 4],
        o=[
            ValueUnionOuter(v=10),
            ValueUnionOuter(v=None),
            ValueUnionOuter(v="hi"),
            ValueUnionOuter(v=None),
        ],
        o__v=[100, 200, None, None],
        output={"id": int, "o": ValueUnionOuter, "o__v": int | None},
        session=test_session,
    )

    assert (
        rows.mutate(
            v_missing=func.isnone("o.v"),
            col_missing=func.isnone("o__v"),
        )
        .order_by("id")
        .to_list("v_missing", "col_missing")
    ) == [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ]

    assert (
        rows.group_by(
            n_v=func.count("o.v"),
            n_col=func.count("o__v"),
            partition_by="o__v",
        )
        .order_by("o__v")
        .to_list("o__v", "n_v", "n_col")
    ) == [
        (100, 1, 1),
        (200, 0, 1),
        (None, 1, 0),
    ]

    assert sorted(v or -1 for v in rows.distinct("o__v").to_values("o__v")) == [
        -1,
        100,
        200,
    ]
    assert sorted(v or -1 for v in rows.distinct(C("o__v")).to_values("o__v")) == [
        -1,
        100,
        200,
    ]

    assert rows.select("o__v").order_by("o__v").to_values("o__v") == [
        100,
        200,
        None,
        None,
    ]
    assert rows.select(C("o__v")).order_by("o__v").to_values("o__v") == [
        100,
        200,
        None,
        None,
    ]
    assert set(rows.select_except("o__v").signals_schema.values) - {"sys"} == {
        "id",
        "o",
    }
    assert set(rows.select_except(C("o__v")).signals_schema.values) - {"sys"} == {
        "id",
        "o",
    }

    other = dc.read_values(
        id=[1, 2],
        o=[ValueUnionOuter(v="diff"), ValueUnionOuter(v=None)],
        o__v=[100, 999],
        output={"id": int, "o": ValueUnionOuter, "o__v": int | None},
        session=test_session,
    )
    assert sorted(
        rows.diff(other, on="o__v", same=True, status_col="diff").to_list(
            "o__v", "diff"
        ),
        key=lambda r: (r[0] is None, r[0], r[1]),
    ) == [
        (100, "M"),
        (200, "A"),
        (999, "D"),
        (None, "A"),
        (None, "A"),
    ]

    with pytest.raises(DataChainColumnError, match=r"no single column|multi-arm"):
        rows.group_by(total=func.sum("o.v")).to_list()
    assert rows.group_by(total=func.sum("o__v")).to_values("total") == [300]

    expr_rows = (
        rows.mutate(
            s=func.cast("o__v", str),
            g=func.greatest("o__v", 150),
            inv=func.not_(C("id") > 2),
            tag=func.ifelse(func.isnone("o__v"), "none", "set"),
        )
        .order_by("id")
        .to_list("s", "g", "inv", "tag")
    )
    assert expr_rows == [
        ("100", 150, True, "set"),
        ("200", 200, True, "set"),
        (None, None, False, "none"),
        (None, None, False, "none"),
    ]


def test_top_level_dunder_union_alongside_model_field(test_session):
    """Top-level ``o__inner`` union stays isolated from ``o.inner`` on a union model.

    Verifies sorting, selection, grouping, and cross-arm conditional expressions
    resolve the top-level dunder signal and nested union field without cross-talk.
    """
    rows = dc.read_values(
        id=[1, 2],
        o=[ScalarInner(inner=20), ScalarInner(inner=10)],
        o__inner=[1, "tag"],
        output={"id": int, "o": ScalarInner | Other, "o__inner": int | str},
        session=test_session,
    )
    assert rows.order_by("o.inner").to_list("id", "o.inner") == [(2, 10), (1, 20)]
    assert rows.order_by("id").select("o__inner").to_values("o__inner") == [1, "tag"]
    assert rows.group_by(cnt=func.count(), partition_by="o__inner").count() == 2

    mixed_union = dc.read_values(
        id=[1, 2],
        o=[ScalarInner(inner=10), Other(y=1)],
        o__inner=["a", "b"],
        output={"id": int, "o": ScalarInner | Other, "o__inner": str},
        session=test_session,
    ).mutate(res=func.ifelse(C("id") == 1, C("o.inner"), C("o.inner")))
    assert mixed_union.schema["res"] == int | None
    assert mixed_union.order_by("id").to_values("res") == [10, None]


def test_top_level_dunder_scalar_alongside_optional_model_subtree(test_session):
    """Scalar ``o__v`` and optional nested model ``o.v`` coexist across round-trips.

    Verifies ``string.length("o__v")`` vs ``"o.v"``, ``read_records``, and dataset
    ``save``/``read_dataset`` preserve distinct types and values for both signals.
    """
    rows = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=7)), None],
        o__v=["alpha", "beta"],
        output={"id": int, "o": InnerUnionOuter | None, "o__v": str},
        session=test_session,
    )

    measured = rows.mutate(n=func.string.length("o__v"))
    assert measured.signals_schema.values["n"] is int
    assert measured.order_by("id").to_list("id", "n") == [(1, 5), (2, 4)]

    with pytest.raises(DataChainParamsError, match=r"o\.v|type|expected"):
        rows.mutate(n=func.string.length("o.v")).to_list()

    round_tripped = dc.read_records(
        rows.to_records(),
        schema={"id": int, "o": InnerUnionOuter | None, "o__v": str},
        session=test_session,
    )
    assert round_tripped.order_by("id").to_list("o", "o__v") == [
        (InnerUnionOuter(v=Inner(x=7)), "alpha"),
        (None, "beta"),
    ]

    rows.save("dunder_roundtrip")
    saved = dc.read_dataset("dunder_roundtrip", session=test_session)
    assert saved.signals_schema.values["o__v"] is str
    assert saved.order_by("id").to_list("o", "o__v") == [
        (InnerUnionOuter(v=Inner(x=7)), "alpha"),
        (None, "beta"),
    ]


def test_read_records_optional_all_defaults_with_colliding_dunder(test_session):
    """Reading back records keeps ``None`` for an all-defaults optional model.

    Ensures a populated ``o__v`` sibling does not falsely hydrate a ``None``
    ``AllDefaults | None`` row into an ``AllDefaults(x=None)`` instance.
    """
    defaults_rows = dc.read_values(
        id=[1, 2],
        o=[AllDefaults(x=1), None],
        o__v=["alpha", "beta"],
        output={"id": int, "o": AllDefaults | None, "o__v": str},
        session=test_session,
    )
    defaults_back = dc.read_records(
        defaults_rows.order_by("id").to_records(),
        schema=defaults_rows.schema,
        session=test_session,
    )
    assert defaults_back.order_by("id").to_list("id", "o", "o__v") == [
        (1, AllDefaults(x=1), "alpha"),
        (2, None, "beta"),
    ]


def test_key_presence_with_colliding_dunder_column(test_session):
    """Keyed ops keep nested key ``k`` distinct from colliding ``k__inner``.

    Ensures a colliding top-level ``k__inner`` column does not interfere with
    presence tracking on nested optional model key ``k`` or merge prefixing.
    """
    left = dc.read_values(
        id=[1, 2],
        k=[NullableInnerOuter(inner=Inner(x=1)), NullableInnerOuter(inner=None)],
        output={"id": int, "k": NullableInnerOuter},
        session=test_session,
    )
    right_req = dc.read_values(
        id=[10],
        k=[RequiredInnerOuter(inner=Inner(x=1))],
        k__inner=[None],
        output={"id": int, "k": RequiredInnerOuter, "k__inner": Other | None},
        session=test_session,
    )
    assert left.subtract(right_req, on="k").to_list("id", "k") == [
        (2, NullableInnerOuter(inner=None))
    ]

    right_opt = dc.read_values(
        id=[1],
        k=[NullableInnerOuter(inner=Inner(x=1))],
        k__inner=["tag_lookalike"],
        output={"id": int, "k": NullableInnerOuter, "k__inner": str | None},
        session=test_session,
    )
    assert (
        left.diff(right_opt, on="k", compare="id", same=True, status_col="diff")
        .order_by("id", "diff")
        .to_list("diff", "id")
    ) == [
        ("S", 1),
        ("A", 2),
    ]

    merged = left.merge(right_opt, on="id")
    assert set(merged.signals_schema.values) == {
        "id",
        "k",
        "right_id",
        "right_k",
        "k__inner",
    }
    assert merged.order_by("id").to_list("id", "k__inner", "right_k") == [
        (1, "tag_lookalike", NullableInnerOuter(inner=Inner(x=1))),
        (2, None, None),
    ]


def test_trailing_underscore_dunder_selection(test_session):
    """Signals ending with ``_`` or containing ``__`` resolve via ``C(...)``.

    Verifies ``select``, ``distinct``, ``select_except``, ``group_by``,
    ``order_by``, and ``mutate`` across sibling signals ``file``, ``file_``, ``my``,
    and ``my__file``.
    """
    chain = dc.read_values(
        id=[1, 2],
        file=[Item(name="a", val=1), Item(name="b", val=2)],
        file_=[Item(name="x", val=10), Item(name="x", val=20)],
        my=[Inner(x=1), Inner(x=2)],
        my__file=[Item(name="f1", val=5), Item(name="f1", val=6)],
        session=test_session,
    )

    assert chain.select(C("file_.name")).to_list("file_.name") == [("x",), ("x",)]
    assert chain.distinct(C("file_.name")).to_values("file_.name") == ["x"]
    assert chain.select_except(C("file_.name")).to_list("file_.val") == [(10,), (20,)]
    assert chain.select(C("my__file")).to_list("my__file") == [
        (Item(name="f1", val=5),),
        (Item(name="f1", val=6),),
    ]
    assert chain.distinct(C("my__file.name")).to_values("my__file.name") == ["f1"]
    assert (
        chain.distinct(C("my__file")).order_by("my__file.val").to_values("my__file")
    ) == [
        Item(name="f1", val=5),
        Item(name="f1", val=6),
    ]

    assert chain.group_by(
        total=func.sum("file_.val"), partition_by="file_.name"
    ).to_list("file_.name", "total") == [("x", 30)]
    assert chain.group_by(
        total=func.sum(C("file_.val")), partition_by=C("file_.name")
    ).to_list("file_.name", "total") == [("x", 30)]
    assert chain.order_by("file_.val", descending=True).to_values("id") == [2, 1]
    assert chain.mutate(name_len=func.string.length("file_.name")).to_values(
        "name_len"
    ) == [1, 1]


def test_trailing_underscore_merge_with_base_root(test_session):
    """Merging datasets with ``file`` and ``file_`` does not collide on DB columns."""
    left_trail = dc.read_values(
        id=[1], file=[Item(name="a", val=1)], session=test_session
    )
    right_trail = dc.read_values(
        id=[1], file_=[Item(name="b", val=2)], session=test_session
    )
    merged_trail = left_trail.merge(right_trail, on="id")
    assert merged_trail.to_list("file.name", "file_.name") == [("a", "b")]


def test_trailing_underscore_json_spec_read(tmp_path, test_session):
    """Reading JSONL with a spec containing ``a`` and ``a_`` keeps both fields."""
    json_path = tmp_path / "data.jsonl"
    json_path.write_text(
        json.dumps({"a": 1, "a_": {"x": 42}})
        + "\n"
        + json.dumps({"a": 2, "a_": {"x": 99}})
        + "\n"
    )
    json_chain = dc.read_json(
        json_path.as_uri(), format="jsonl", spec=JsonSpec, session=test_session
    )
    assert json_chain.select("jsonl.a_.x").order_by("jsonl.a_.x").to_values(
        "jsonl.a_.x"
    ) == [42, 99]


def test_merge_outer_dunder_collision_on_right_root(test_session):
    """Outer merge renames colliding right-hand ``o__v__x`` column under ``right_``."""
    left = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=7)), InnerUnionOuter(v=Inner(x=8))],
        session=test_session,
    )
    right = dc.read_values(
        id=[1],
        o__v__x=["r"],
        session=test_session,
    )
    merged = left.merge(right, on="id", inner=False).order_by("id")
    assert set(merged.signals_schema.values) >= {"o", "right_o__v__x"}
    assert merged.to_list("o.v.x", "right_o__v__x") == [
        (7, "r"),
        (8, None),
    ]


def test_delta_result_on_colliding_dunder_allows_parent_write(test_session):
    """``delta_result_on='a__val'`` protects top-level ``a__val`` rather than ``a.val``.

    Writing an unrelated value to ``a`` succeeds, whereas writing ``a__val`` is
    rejected as a direct delta key modification.
    """
    src = dc.read_values(
        id=[1, 2],
        a=[Item(name="p", val=1), Item(name="q", val=2)],
        session=test_session,
    )
    src.save("delta_absent_result_on")
    dchain = dc.read_dataset(
        "delta_absent_result_on",
        delta=True,
        delta_on="id",
        delta_result_on="a__val",
        session=test_session,
    )
    assert dchain.mutate(a="ok").order_by("id").to_list("id", "a") == [
        (1, "ok"),
        (2, "ok"),
    ]
    with pytest.raises(DataChainParamsError, match="change delta key"):
        dchain.mutate(a__val=99)


def test_file_path_column_attr_without_shadowing(test_session):
    """``C.file.path`` attribute access works in filter, select, and mutate."""
    files = dc.read_values(
        id=[1, 2],
        file=[File(path="a.jpg"), File(path="b.jpg")],
        session=test_session,
    )
    assert files.filter(C.file.path == "b.jpg").select(C.file.path).mutate(
        copied=C.file.path
    ).to_list("file.path", "copied") == [("b.jpg", "b.jpg")]


def test_top_level_signal_rejects_dots_and_reserved_type_tag(test_session):
    """Top-level signals reject dots and reserved ``_type_tag`` suffixes."""
    with pytest.raises(DataChainColumnError, match=r"\.|dot|signal name"):
        dc.read_values(id=[1], session=test_session, **{"a.b": [1]})
    with pytest.raises(DataChainColumnError, match=r"\.|dot|signal name"):
        dc.read_values(id=[1], session=test_session).map(
            lambda id: 1, output={"a.b": int}
        )
    with pytest.raises(DataChainColumnError, match=r"type_tag|reserved"):
        dc.read_values(id=[1], k___type_tag=["x"], session=test_session)

    plain = dc.read_values(id=[1], a=[Inner(x=1)], session=test_session)
    with pytest.raises(DataChainColumnError, match=r"\.|dot|signal name"):
        plain.mutate(**{"a.x": 2})


def test_dunder_column_alongside_nested_model_mutate_keeps_both(test_session):
    """Copying nested ``o.v`` via ``mutate`` preserves an existing ``o__v`` signal."""
    with_flat_col = dc.read_values(
        id=[1, 2],
        o=[InnerUnionOuter(v=Inner(x=5)), InnerUnionOuter(v=Inner(x=6))],
        o__v=[50, 60],
        output={"id": int, "o": InnerUnionOuter, "o__v": int},
        session=test_session,
    )
    assert with_flat_col.mutate(sub=C("o.v")).order_by("id").to_list(
        "sub.x", "o__v"
    ) == [
        (5, 50),
        (6, 60),
    ]


def test_flat_schema_preserves_resolution_across_transforms():
    """Flat ``SignalSchema`` resolves dotted paths across schema transforms."""
    flat = SignalSchema.from_column_types(
        {"id": Int64, "file__path": String, "score": Int64}
    )
    for transformed in [
        flat | SignalSchema({"sys": Sys}),
        flat.to_partial("file.path"),
        flat.mutate({"double": C("score") * 2}),
        flat.group_by(["file.path"], []),
        flat.append(SignalSchema({"extra": int})),
        flat.merge(SignalSchema({"id": Int64}), "r_"),
    ]:
        assert transformed.resolve("file.path").values


def test_merge_outer_nested_optional_with_dunder_sibling(test_session):
    """Outer merge preserves nested optional ``p.q.x`` alongside sibling ``p__q``."""
    base_left = dc.read_values(id=[1, 2], v=[10, 20], session=test_session)

    class _NestedOpt(DataModel):
        q: Inner | None = None

    nested_right = dc.read_values(
        id=[1],
        p=[_NestedOpt(q=Inner(x=3))],
        p__q=[Other(y=4)],
        session=test_session,
    )
    nested_merged = base_left.merge(nested_right, on="id", inner=False).order_by("id")
    assert nested_merged.to_list("id", "p.q.x") == [(1, 3), (2, None)]
