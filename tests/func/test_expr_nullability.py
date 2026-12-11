"""User-scenario tests for expression nullability and optional key comparisons."""

from pydantic import Field

import datachain as dc
from datachain import DataModel


class _Inner(DataModel):
    score: int = 0
    label: str = ""


def test_func_nullability_propagates_scalar_exprs(test_session):
    """Nullability propagates through scalar, arithmetic, conditional, and cast funcs.

    Checks schema types and persisted values across ``split``, ``array.get_element``,
    ``greatest``, ``least``, ``cast``, ``not_``, ``ifelse``, ``case``, and
    ``literal(None)``.
    """
    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        text=["a b", None],
        score=[5, None],
        flt=[1.5, None],
        arr=[[1, None], [2, 3]],
        flag=[True, False],
        output={
            "id": int,
            "g": int,
            "text": str | None,
            "score": int | None,
            "flt": float | None,
            "arr": list[int | None],
            "flag": bool,
        },
        session=test_session,
    )
    out = chain.mutate(
        first_word=dc.func.array.get_element(dc.func.string.split("text", " "), 0),
        big=dc.func.greatest(dc.C("score") + 1, 0),
        small=dc.func.least(dc.C("score") + 1, 10),
        flt_big=dc.func.greatest(dc.C("flt") + 0.5, 0.0),
        second_el=dc.func.array.get_element("arr", 1),
        second_el_plus=dc.func.array.get_element("arr", 1) + 1,
        word_len=dc.func.cast(
            dc.func.string.length(
                dc.func.array.get_element(dc.func.string.split("text", " "), 0)
            ),
            str,
        ),
        present=dc.func.not_(dc.func.isnone("text")),
        flag_out=dc.func.ifelse(dc.func.isnone("text"), 0, 1),
        mixed_gl=dc.func.greatest(dc.C("flt"), dc.C("score")),
        mixed_case=dc.func.case((dc.C("flag"), dc.C("score")), else_=1.0),
        with_null=dc.C("id") + dc.func.literal(None),
    )
    assert out.schema["first_word"] == str | None
    assert out.schema["big"] == int | None
    assert out.schema["small"] == int | None
    assert out.schema["flt_big"] == float | None
    assert out.schema["second_el"] == int | None
    assert out.schema["second_el_plus"] == int | None
    assert out.schema["word_len"] == str | None
    assert out.schema["present"] is bool
    assert out.schema["flag_out"] is int
    assert out.schema["mixed_gl"] == float | None
    assert out.schema["mixed_case"] == float | None
    assert out.schema["with_null"] == int | None

    reloaded = out.save("func_nullable_prop").order_by("id")
    assert reloaded.to_list(
        "first_word",
        "big",
        "small",
        "flt_big",
        "second_el",
        "second_el_plus",
        "word_len",
        "present",
        "flag_out",
        "mixed_gl",
        "mixed_case",
    ) == [
        ("a", 6, 6, 2.0, None, None, "1", True, 1, 5.0, 5.0),
        (None, None, None, None, 3, 4, None, False, 0, None, 1.0),
    ]


def test_func_window_first_over_optional_model_nullability(test_session):
    """Window ``first()`` over an optional model field yields nullable results.

    When the first row in the window is ``NULL``, ``first()`` preserves the
    leading ``None`` on SQLite and ClickHouse.
    """

    class _Doc(DataModel):
        title: str = ""
        tags: list[str] = Field(default_factory=list)

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        doc=[None, _Doc(title="hello", tags=["x", "y"])],
        output={"id": int, "g": int, "doc": _Doc | None},
        session=test_session,
    )
    # Note: aligning ClickHouse first_value with SQLite RESPECT NULLS on leading NULL
    # may require a companion Studio change.
    w = dc.func.window(partition_by="g", order_by="id")
    out = chain.mutate(
        win_len=dc.func.string.length(dc.func.first("doc.title").over(w)),
        tag_win_len=dc.func.array.length(dc.func.first("doc.tags").over(w)),
    )
    assert out.schema["win_len"] == int | None
    assert out.schema["tag_win_len"] == int | None
    assert out.order_by("id").to_values("win_len") == [None, None]


def test_func_collect_preserves_element_nullability(test_session):
    """``func.collect`` preserves element nullability and ``get_element`` unwraps it."""

    class _Doc(DataModel):
        title: str = ""

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        text=["a b", None],
        doc=[None, _Doc(title="hello")],
        output={"id": int, "g": int, "text": str | None, "doc": _Doc | None},
        session=test_session,
    )
    grouped = chain.group_by(
        c_len=dc.func.array.length(dc.func.collect("text")),
        c_first=dc.func.array.get_element(dc.func.collect("text"), 0),
        c_big=dc.func.greatest(dc.func.count("text"), 0),
        titles=dc.func.collect("doc.title"),
        first_title=dc.func.array.get_element(dc.func.collect("doc.title"), 0),
        lengths=dc.func.collect(dc.func.string.length("text")),
        partition_by="g",
    )
    assert grouped.schema["c_len"] is int
    assert grouped.schema["c_first"] == str | None
    assert grouped.schema["c_big"] is int
    assert grouped.schema["titles"] == list[str | None]
    assert grouped.schema["first_title"] == str | None
    assert grouped.schema["lengths"] == list[int | None]
    assert grouped.to_list("c_len", "c_first", "c_big") == [(2, "a b", 1)]


def test_func_boolean_nullability_and_is_none(test_session):
    """``is_(None)`` and ``isnot(None)`` return ``bool``; ``not_`` stays nullable."""
    bool_chain = dc.read_values(
        id=[1, 2, 3],
        flag=[True, False, None],
        output={"id": int, "flag": bool | None},
        session=test_session,
    ).mutate(
        inv=dc.func.not_(dc.C("flag") == True),  # noqa: E712
        is_n=dc.C("flag").is_(None),
        is_not_n=dc.C("flag").isnot(None),
    )
    assert bool_chain.schema["inv"] == bool | None
    assert bool_chain.schema["is_n"] is bool
    assert bool_chain.schema["is_not_n"] is bool
    assert bool_chain.order_by("id").to_list("inv", "is_n", "is_not_n") == [
        (False, False, True),
        (True, False, True),
        (None, True, False),
    ]


def test_group_by_expr_preserves_nullability(test_session):
    """Grouping by a nullable arithmetic expression yields a nullable group key."""
    expr_grouped = (
        dc.read_values(
            id=[1, 2],
            x=[1, None],
            output={"id": int, "x": int | None},
            session=test_session,
        )
        .group_by(n=dc.func.count(), partition_by=1 + dc.C("x"))
        .order_by("gr_0")
    )
    assert expr_grouped.schema["gr_0"] == int | None
    assert sorted(
        expr_grouped.to_list("gr_0", "n"),
        key=lambda r: (r[0] is None, r[0]),
    ) == [(2, 1), (None, 1)]


def test_arithmetic_three_operands_infers_type(test_session):
    """Chained 3-operand ``+`` and ``*`` infer required vs nullable numeric types."""
    chain = dc.read_values(
        id=[1, 2],
        x=[2, 3],
        y=[3, 4],
        z=[4, 5],
        opt=[10, None],
        output={"id": int, "x": int, "y": int, "z": int, "opt": int | None},
        session=test_session,
    ).mutate(
        sum3=dc.C("x") + dc.C("y") + dc.C("z"),
        prod3=dc.C("x") * dc.C("y") * dc.C("z"),
        opt_sum3=dc.C("x") + dc.C("y") + dc.C("opt"),
        opt_prod3=dc.C("x") * dc.C("y") * dc.C("opt"),
    )
    assert chain.schema["sum3"] is int
    assert chain.schema["prod3"] is int
    assert chain.schema["opt_sum3"] == int | None
    assert chain.schema["opt_prod3"] == int | None
    assert chain.order_by("id").to_list("sum3", "prod3", "opt_sum3", "opt_prod3") == [
        (9, 24, 15, 60),
        (12, 60, None, None),
    ]


def test_union_widens_optional_list_elements(test_session):
    """Dataset ``union()`` widens ``list[int]`` and ``list[int | None]`` cleanly."""
    left = dc.read_values(
        id=[1], xs=[[1, 2]], output={"id": int, "xs": list[int]}, session=test_session
    )
    right = dc.read_values(
        id=[2],
        xs=[[1, None]],
        output={"id": int, "xs": list[int | None]},
        session=test_session,
    )
    unioned = left.union(right)
    assert unioned.schema["xs"] == list[int | None]
    assert unioned.order_by("id").to_list("id", "xs") == [(1, [1, 2]), (2, [1, None])]


def test_subtract_optional_required_nested_key(test_session):
    """``subtract`` matches present outer models even when nested ``inner`` is None."""

    class _ReqOuter(DataModel):
        inner: _Inner

    class _OptOuter(DataModel):
        inner: _Inner | None = None

    left = dc.read_values(
        id=[1, 2],
        k=[_ReqOuter(inner=_Inner(score=1, label="a")), None],
        k__inner=[10, 20],
        output={"id": int, "k": _ReqOuter | None, "k__inner": int},
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2],
        k=[_OptOuter(inner=None), None],
        k__inner=[10, 20],
        output={"id": int, "k": _OptOuter | None, "k__inner": int},
        session=test_session,
    )
    assert left.subtract(right, on="k").to_values("id") == [1]


def test_diff_required_nested_key_with_dunder_sibling(test_session):
    """``diff`` matches optional model keys alongside a ``k__inner`` sibling."""

    class _ReqOuter(DataModel):
        inner: _Inner

    left = dc.read_values(
        id=[1, 2],
        k=[_ReqOuter(inner=_Inner(score=1, label="a")), None],
        k__inner=[10, 20],
        output={"id": int, "k": _ReqOuter | None, "k__inner": int},
        session=test_session,
    )
    right = dc.read_values(
        id=[1, 2],
        k=[_ReqOuter(inner=_Inner(score=1, label="a")), None],
        k__inner=[10, 20],
        output={"id": int, "k": _ReqOuter | None, "k__inner": int},
        session=test_session,
    )
    assert left.diff(right, on="k", same=True, status_col="diff").order_by(
        "diff", "id"
    ).to_list("diff", "id") == [
        ("A", 2),
        ("D", None),
        ("S", 1),
    ]
