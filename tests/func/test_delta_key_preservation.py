"""User-scenario tests for delta key preservation, copy order, and taint tracking."""

import pytest

import datachain as dc
from datachain import C, DataModel
from datachain.lib.file import File
from datachain.lib.utils import DataChainParamsError


class DeltaKey(DataModel):
    a: int
    b: str


@pytest.mark.parametrize("key", ["v.DeltaKey.b", "v.b"])
@pytest.mark.parametrize("target", ["v__DeltaKey__b", "v__b"])
def test_delta_rejects_mutate_of_union_key(test_session, key, target):
    """Mutating a delta key inside a union fails for both short and qualified paths."""
    dc.read_values(
        v=[DeltaKey(a=1, b="x"), 2], output={"v": DeltaKey | int}, session=test_session
    ).save("union_key_source")
    chain = dc.read_dataset(
        "union_key_source", delta=True, delta_on=key, session=test_session
    )
    with pytest.raises(DataChainParamsError, match=f"delta key '{target}'"):
        chain.mutate(**{target: "z"}).save("union_key_result")


def test_delta_copies_union_key_via_parent(test_session):
    """Copying a union parent column satisfies ``delta_result_on`` for nested keys."""
    dc.read_values(
        v=[DeltaKey(a=1, b="x"), 2], output={"v": DeltaKey | int}, session=test_session
    ).save("union_key_copy_source")
    copied = dc.read_dataset(
        "union_key_copy_source",
        delta=True,
        delta_on="v.b",
        delta_result_on="res.b",
        session=test_session,
    ).mutate(res=C("v"))
    assert copied.order_by("res.b").to_values("res") == [DeltaKey(a=1, b="x"), 2]


def test_delta_trailing_underscore_key_isolation(test_session):
    """Delta key ``file_.b`` allows overwriting ``file`` while protecting ``file_``."""
    dc.read_values(
        id=[1, 2],
        file=[DeltaKey(a=1, b="f1"), DeltaKey(a=2, b="f2")],
        file_=[DeltaKey(a=10, b="k1"), DeltaKey(a=20, b="k2")],
        session=test_session,
    ).save("trailing_delta_key_src")
    chain = dc.read_dataset(
        "trailing_delta_key_src", delta=True, delta_on="file_.b", session=test_session
    )
    assert chain.mutate(file="ok").order_by("id").to_values("file") == ["ok", "ok"]
    with pytest.raises(DataChainParamsError, match="delta key 'file_'"):
        chain.mutate(file_="bad")
    with pytest.raises(DataChainParamsError, match="delta key 'file___b'"):
        chain.mutate(file___b="bad")


def test_delta_rejects_recopying_after_source_mutated(test_session):
    """Recopying the source delta key after modifying it is rejected."""
    dc.read_values(file=[File(path="a")], session=test_session).save(
        "recopy_after_mutate_source"
    )
    chain = dc.read_dataset(
        "recopy_after_mutate_source",
        delta=True,
        delta_on="file.path",
        delta_result_on="source_path",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        chain.mutate(source_path=C("file.path")).mutate(file__path="out/a").mutate(
            source_path=C("file.path")
        )


def test_delta_rejects_copy_and_source_mutate_in_same_call(test_session):
    """Copying a delta key and mutating the source column in one ``mutate()`` raises."""
    dc.read_values(file=[File(path="a")], session=test_session).save(
        "same_call_copy_mutate_source"
    )
    chain = dc.read_dataset(
        "same_call_copy_mutate_source",
        delta=True,
        delta_on="file.path",
        delta_result_on="source_path",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key 'file__path'"):
        chain.mutate(source_path=C("file.path"), file__path="out/a")


def test_delta_allows_changing_a_model_key_after_copying_it(test_session):
    """Model delta key can be replaced after copying it, but not in the same call."""
    dc.read_values(
        key=[DeltaKey(a=1, b="x")], out=[DeltaKey(a=2, b="y")], session=test_session
    ).save("model_key_source")
    result = (
        dc.read_dataset(
            "model_key_source",
            delta=True,
            delta_on="key",
            delta_result_on="result_key",
            session=test_session,
        )
        .mutate(result_key=C("key"))
        .mutate(key=C("out"))
        .save("model_key_result")
    )

    assert result.to_list("result_key", "key") == [
        (DeltaKey(a=1, b="x"), DeltaKey(a=2, b="y"))
    ]

    with pytest.raises(DataChainParamsError, match="change delta key 'key'"):
        dc.read_dataset(
            "model_key_source",
            delta=True,
            delta_on="key.a",
            delta_result_on="result_key.a",
            session=test_session,
        ).mutate(result_key=C("key"), key=C("out"))


@pytest.mark.parametrize(
    "change",
    [
        lambda chain: chain.mutate(file__path="out/a"),
        lambda chain: chain.mutate(file=C("out")),
    ],
    ids=["field", "signal"],
)
def test_delta_rejects_changing_source_before_copying_key(test_session, change):
    """Modifying a source key field or parent model before copying it raises."""
    dc.read_values(
        file=[File(path="a")], out=[File(path="out/a")], session=test_session
    ).save("changed_source")
    chain = dc.read_dataset(
        "changed_source",
        delta=True,
        delta_on="file.path",
        delta_result_on="source_path",
        session=test_session,
    )

    with pytest.raises(DataChainParamsError, match="change delta key"):
        change(chain)


@pytest.mark.parametrize(
    "write",
    [
        lambda chain: chain.map(source_path=lambda file: file.path.upper()),
        lambda chain: chain.batch_map(
            source_path=lambda file: [f.path.upper() for f in file], batch=2
        ),
    ],
    ids=["map", "batch_map"],
)
def test_delta_rejects_a_udf_that_writes_the_result_key(test_session, write):
    """Computing ``delta_result_on`` inside ``map`` or ``batch_map`` is rejected."""
    dc.read_values(file=[File(path="a")], session=test_session).save("udf_source")
    chain = dc.read_dataset(
        "udf_source",
        delta=True,
        delta_on="file.path",
        delta_result_on="source_path",
        session=test_session,
    )

    with pytest.raises(DataChainParamsError, match="change delta key 'source_path'"):
        write(chain)


def test_delta_gen_pairs_against_copied_result_key_after_source_mutates(test_session):
    """``gen()`` must read the preserved ``delta_result_on`` key after source mutates.

    Passing the preserved ``src_key`` succeeds; passing the mutated ``key`` to
    emit ``src_key`` raises.
    """
    dc.read_values(key=["a", "b"], v=[1, 2], session=test_session).save(
        "delta_gen_copy_src"
    )
    copied = (
        dc.read_dataset(
            "delta_gen_copy_src",
            delta=True,
            delta_on="key",
            delta_result_on="src_key",
            session=test_session,
        )
        .mutate(src_key=C("key"))
        .mutate(key="mutated")
    )
    out = copied.gen(
        lambda src_key, v: [(src_key, v * 10)],
        output={"src_key": str, "v": int},
    ).save("delta_gen_copy_out")
    assert sorted(out.to_iter("src_key", "v")) == [("a", 10), ("b", 20)]

    with pytest.raises(DataChainParamsError, match="change delta key"):
        copied.gen(
            lambda key, v: [(key, v * 10)],
            output={"src_key": str, "v": int},
        ).save("delta_gen_copy_bad")


def test_delta_gen_partial_composite_key_copy(test_session):
    """Composite delta keys allow mixing copied ``src_path`` and intact ``file.etag``.

    Once ``file.path`` is mutated, ``gen()`` cannot use ``file.path`` to produce
    ``src_path`` or fabricate ``src_etag`` without forwarding the source key.
    """
    dc.read_values(file=[File(path="a", etag="e1")], session=test_session).save(
        "delta_comp_src"
    )
    copied = (
        dc.read_dataset(
            "delta_comp_src",
            delta=True,
            delta_on=("file.path", "file.etag"),
            delta_result_on=("src_path", "src_etag"),
            session=test_session,
        )
        .mutate(src_path=C("file.path"))
        .mutate(file__path="mutated")
        .settings(prefetch=0)
    )
    ok = copied.gen(
        lambda src_path, file: [(src_path, file.etag)],
        output={"src_path": str, "src_etag": str},
    ).save("delta_comp_ok")
    assert ok.to_list("src_path", "src_etag") == [("a", "e1")]

    with pytest.raises(DataChainParamsError, match="change delta key"):
        copied.gen(
            lambda file: [(file.path, file.etag)],
            output={"src_path": str, "src_etag": str},
        ).save("delta_comp_bad")

    with pytest.raises(DataChainParamsError, match="change delta key 'src_etag'"):
        copied.gen(
            lambda src_path: [(src_path, "bad")],
            output={"src_path": str, "src_etag": str},
        ).save("delta_comp_bad_uncopied")


def test_delta_gen_checks_source_key_before_later_copy(test_session):
    """``gen()`` preserving ``id`` followed by ``mutate(out_id=C('id'))`` succeeds.

    Altering ``id`` inside ``gen()`` before the subsequent copy fails validation.
    """
    dc.read_values(id=[1, 2], val=["a", "b"], session=test_session).save(
        "delta_gen_pass_src"
    )
    chain = dc.read_dataset(
        "delta_gen_pass_src",
        delta=True,
        delta_on="id",
        delta_result_on="out_id",
        session=test_session,
    )
    ok = (
        chain.gen(lambda id, val: [(id, val)], output={"id": int, "val": str})
        .mutate(out_id=C("id"))
        .save("delta_gen_pass_ok")
    )
    assert sorted(ok.to_iter("out_id", "val")) == [(1, "a"), (2, "b")]

    with pytest.raises(DataChainParamsError, match="change delta key"):
        (
            chain.gen(lambda id, val: [(id + 100, val)], output={"id": int, "val": str})
            .mutate(out_id=C("id"))
            .save("delta_gen_pass_bad")
        )


def test_delta_preexisting_result_key_keeps_basic_checks(test_session):
    """When source already contains ``b``, overwriting ``b`` from ``a`` satisfies delta.

    Directly mutating or mapping an unrelated value into ``b``, reading ``b`` inside
    ``gen()``, or copying ``b=C('a')`` alongside ``a=999`` in one call are rejected.
    """
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save("preexist_src")
    chain = dc.read_dataset(
        "preexist_src",
        delta=True,
        delta_on="a",
        delta_result_on="b",
        session=test_session,
    )

    assert sorted(chain.mutate(b=C("a")).save("preexist_mutate").to_values("b")) == [
        1,
        2,
    ]

    with pytest.raises(DataChainParamsError, match="change delta key 'b'"):
        chain.mutate(b=999)

    with pytest.raises(DataChainParamsError, match="change delta key 'b'"):
        chain.map(b=lambda a: a, output=int)

    assert sorted(
        chain.gen(lambda a: [(a,)], output={"b": int})
        .save("preexist_gen_ok")
        .to_values("b")
    ) == [1, 2]

    with pytest.raises(DataChainParamsError, match="change delta key"):
        chain.gen(lambda b: [(b,)], output={"b": int}).save("preexist_gen_bad")

    with pytest.raises(DataChainParamsError, match="change delta key"):
        chain.mutate(b=C("a"), a=999)
    assert sorted(
        chain.mutate(b=C("a")).mutate(a=999).save("preexist_two_step").to_values("b")
    ) == [1, 2]


def test_delta_preexisting_unrelated_result_key_plain_save_rejected(test_session):
    """Saving without populating ``delta_result_on`` fails even if source has ``b``."""
    dc.read_values(a=[1, 2], b=[10, 20], session=test_session).save(
        "preexist_unrelated_src"
    )
    with pytest.raises(DataChainParamsError, match="Delta keys must be present"):
        dc.read_dataset(
            "preexist_unrelated_src",
            delta=True,
            delta_on="a",
            delta_result_on="b",
            session=test_session,
        ).save("preexist_unrelated_out")


def test_delta_overlapping_composite_keys_preserve_copy_order(test_session):
    """Overlapping composite keys require copying ``out_etag`` before ``etag``."""
    dc.read_values(
        file=[File(path="p1", etag="e1")], val=[10], session=test_session
    ).save("delta_overlap_src")
    chain = dc.read_dataset(
        "delta_overlap_src",
        delta=True,
        delta_on=("file.path", "file.etag"),
        delta_result_on=("file.etag", "out_etag"),
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        chain.mutate(file__etag=C("file.path"))
    assert chain.mutate(out_etag=C("file.etag")).mutate(
        file__etag=C("file.path")
    ).to_list("file.etag", "out_etag") == [("p1", "e1")]


def test_delta_dropped_source_key_gen_rejected(test_session):
    """Dropping the source delta key before ``gen()`` forbids writing result key."""
    dc.read_values(
        file=[File(path="p1", etag="e1")], val=[10], session=test_session
    ).save("comp_drop_src")
    chain = dc.read_dataset(
        "comp_drop_src",
        delta=True,
        delta_on=("file.path", "file.etag"),
        delta_result_on=("file.etag", "out_etag"),
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        chain.select("val").gen(lambda val: [("evil",)], output={"out_etag": str}).save(
            "delta_dropped_src_bad"
        )


def test_delta_gen_rejects_mismatched_key_shape(test_session):
    """Emitting a scalar ``file`` or ``out_key`` when delta expects a model raises."""
    dc.read_values(file=[File(path="a")], session=test_session).save("edge_file_src")
    f_chain = dc.read_dataset(
        "edge_file_src", delta=True, delta_on="file", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        f_chain.gen(lambda file: [("evil",)], output={"file": str}).save(
            "edge_bad_shape"
        )

    dc.read_values(key=[DeltaKey(a=1, b="x")], session=test_session).save(
        "edge_key_src"
    )
    k_chain = dc.read_dataset(
        "edge_key_src",
        delta=True,
        delta_on="key",
        delta_result_on="out_key",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        k_chain.gen(
            lambda key: [(key, "evil")], output={"key": DeltaKey, "out_key": str}
        ).save("edge_bad_dst_shape")


def test_delta_dropped_preexisting_result_rejects_source_mutate(test_session):
    """Dropping a pre-existing result column ``b`` keeps source key ``a`` protected."""
    dc.read_values(a=[1, 2], b=[10, 20], val=["x", "y"], session=test_session).save(
        "edge_preexist_drop_src"
    )
    dropped = dc.read_dataset(
        "edge_preexist_drop_src",
        delta=True,
        delta_on="a",
        delta_result_on="b",
        session=test_session,
    ).select("a", "val")
    with pytest.raises(DataChainParamsError, match="change delta key 'a'"):
        dropped.mutate(a=999)


def test_delta_map_rejects_key_overwrite(test_session):
    """Overwriting delta key ``file`` via ``map()`` raises ``DataChainParamsError``."""
    dc.read_values(file=[File(path="a")], session=test_session).save("map_file_src")
    f_chain = dc.read_dataset(
        "map_file_src", delta=True, delta_on="file", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="change delta key 'file'"):
        f_chain.map(file=lambda file: File(path="evil"))


def test_delta_select_copy_preserves_key_forbids_overwrite(test_session):
    """``select(source_path=C('file.path'))`` preserves key; literals raise."""
    dc.read_values(file=[File(path="a")], session=test_session).save("sel_file_src")
    res_chain = dc.read_dataset(
        "sel_file_src",
        delta=True,
        delta_on="file.path",
        delta_result_on="source_path",
        session=test_session,
    )
    assert res_chain.settings(prefetch=0).mutate(source_path=C("file.path")).select(
        "source_path"
    ).map(file=lambda: File(path="ok"), output=File).to_list(
        "source_path", "file.path"
    ) == [("a", "ok")]
    assert res_chain.select("file.path", source_path=C("file.path")).to_list(
        "file.path", "source_path"
    ) == [("a", "a")]
    with pytest.raises(DataChainParamsError, match="change delta key 'source_path'"):
        res_chain.select(source_path="evil")
    with pytest.raises(DataChainParamsError, match="change delta key 'file__path'"):
        res_chain.select(source_path=C("file.path"), file__path="evil")


def test_delta_trailing_underscore_prefix_copy_allows_base_write(test_session):
    """Copying ``a_`` to ``out`` satisfies ``a_.b`` delta while freeing ``a``."""
    dc.read_values(
        a=[DeltaKey(a=1, b="x")], a_=[DeltaKey(a=2, b="y")], session=test_session
    ).save("edge_trail_src")
    t_chain = dc.read_dataset(
        "edge_trail_src",
        delta=True,
        delta_on="a_.b",
        delta_result_on="out.b",
        session=test_session,
    )
    res = t_chain.mutate(out=C("a_"), a=123)
    assert res.to_list("a", "out.b") == [(123, "y")]


def test_delta_rejects_mismatched_key_lengths(test_session):
    """Mismatched ``delta_on`` and ``delta_result_on`` tuple lengths raise eagerly."""
    dc.read_values(a=[1], session=test_session).save("delta_len_mismatch")
    with pytest.raises(DataChainParamsError, match="same length"):
        dc.read_dataset(
            "delta_len_mismatch",
            delta=True,
            delta_on="a",
            delta_result_on=("x", "y"),
            session=test_session,
        )


def test_delta_tainted_source_stays_untrusted_after_dropping_dst(test_session):
    """Mutating the source key marks it tainted even if ``dst`` is later dropped."""
    dc.read_values(file=[File(path="orig")], val=[1], session=test_session).save(
        "taint_src"
    )
    tchain = dc.read_dataset(
        "taint_src",
        delta=True,
        delta_on="file.path",
        delta_result_on="dst",
        session=test_session,
    )
    tainted = tchain.mutate(dst=C("file.path")).mutate(file__path="tampered")
    for dropped in [
        tainted.select_except("dst"),
        tainted.select("file"),
        tainted.mutate(tmp=C("dst")).select("tmp", "file"),
    ]:
        with pytest.raises(DataChainParamsError, match="change delta key"):
            dropped.mutate(dst=C("file.path"))
        with pytest.raises(DataChainParamsError, match="change delta key"):
            dropped.gen(lambda file: [("evil",)], output={"dst": str}).save("bad_taint")


def test_delta_preexisting_dst_tracks_self_copy_taint(test_session):
    """Self-copying ``dst=C('dst')`` stays valid after ``src`` is mutated."""
    dc.read_values(src=[1, 2], dst=[10, 20], session=test_session).save(
        "preexist_taint_src"
    )
    pre = dc.read_dataset(
        "preexist_taint_src",
        delta=True,
        delta_on="src",
        delta_result_on="dst",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key 'src'"):
        pre.mutate(src=99)
    assert pre.mutate(src=C("src")).mutate(dst=C("src")).order_by("dst").to_values(
        "dst"
    ) == [1, 2]
    assert pre.mutate(dst=C("src")).mutate(dst=C("dst")).order_by("dst").to_values(
        "dst"
    ) == [1, 2]
    copied_then_tainted = pre.mutate(dst=C("src")).mutate(src=99)
    assert copied_then_tainted.mutate(dst=C("dst")).order_by("dst").to_values(
        "dst"
    ) == [1, 2]
    assert sorted(
        copied_then_tainted.gen(lambda dst: [(dst,)], output={"dst": int})
        .save("preexist_taint_gen_ok")
        .to_values("dst")
    ) == [1, 2]
    with pytest.raises(DataChainParamsError, match="change delta key 'dst'"):
        copied_then_tainted.mutate(dst=C("src"))


def test_delta_unchanged_source_save_dropping_key_rejected(test_session):
    """Dropping the delta key before re-saving an unchanged source dataset fails."""
    dc.read_values(id=[1, 2], val=["a", "b"], session=test_session).save(
        "unchanged_delta_src"
    )
    dc.read_dataset(
        "unchanged_delta_src", delta=True, delta_on="id", session=test_session
    ).save("unchanged_delta_dst")
    with pytest.raises(DataChainParamsError, match="Delta keys must be present"):
        dc.read_dataset(
            "unchanged_delta_src", delta=True, delta_on="id", session=test_session
        ).select("val").save("unchanged_delta_dst")


def test_delta_preexisting_union_key_replaced_by_model(test_session):
    """Replacing a union-typed pre-existing ``res`` with ``C('v')`` satisfies delta."""

    class _ArmA(DataModel):
        b: str = ""

    class _ArmB(DataModel):
        other: int = 0

    dc.read_values(
        v=[DeltaKey(a=1, b="kept")],
        res=[_ArmA(b="old")],
        output={"v": DeltaKey, "res": _ArmA | _ArmB},
        session=test_session,
    ).save("union_preexist_src")
    u_chain = dc.read_dataset(
        "union_preexist_src",
        delta=True,
        delta_on="v.b",
        delta_result_on="res.b",
        session=test_session,
    )
    assert u_chain.mutate(res=C("v")).to_values("res.b") == ["kept"]


def test_delta_parent_model_write_protects_nested_key(test_session):
    """Overwriting parent model ``file`` protects nested ``delta_on='file.path'``."""
    dc.read_values(file=[File(path="orig")], val=[1], session=test_session).save(
        "parent_key_src"
    )
    tchain = dc.read_dataset(
        "parent_key_src",
        delta=True,
        delta_on="file.path",
        delta_result_on="dst",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        tchain.mutate(file=File(path="evil"))
