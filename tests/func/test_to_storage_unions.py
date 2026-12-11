"""User-scenario tests for ``to_storage()`` over unions and optional files."""

import re

import pytest

import datachain as dc
from datachain import DataModel
from datachain.lib.file import (
    AudioFragment,
    File,
    ImageFile,
    VideoFile,
    VideoFragment,
)
from datachain.lib.signal_schema import SignalResolvingTypeError
from datachain.lib.utils import DataChainParamsError


class NamedError(DataModel):
    path: str


class NumberedError(DataModel):
    path: int


class MediaItem(DataModel):
    media: ImageFile | VideoFile


@pytest.mark.parametrize(
    "signal,msg",
    [
        ("frag", "'frag' is not a file; did you mean signal='frag.video'?"),
        (
            "frags",
            (
                "'frags' is not a file; did you mean signal='frags.AudioFragment.audio'"
                " or signal='frags.VideoFragment.video'?"
            ),
        ),
        (
            "media_item",
            "'media_item' is not a file; did you mean signal='media_item.media'?",
        ),
        (
            "outer_media",
            (
                "'outer_media' is not a file; "
                "did you mean signal='outer_media.MediaItem.media'?"
            ),
        ),
        ("mixed", "'mixed' is not a file"),
    ],
)
def test_to_storage_rejects_a_signal_without_files(test_session, tmp_path, signal, msg):
    """Non-file signals suggest nested file subpaths when available or explain error."""
    file = VideoFile(source=tmp_path.as_uri(), path="v.mp4")
    fragment = VideoFragment(video=file, start=0, end=1)
    output = {
        "frag": VideoFragment,
        "frags": VideoFragment | AudioFragment,
        "media_item": MediaItem,
        "outer_media": MediaItem | int,
        "mixed": int | str,
    }
    values = [fragment, fragment, MediaItem(media=file), MediaItem(media=file), 1]
    chain = dc.read_values(
        **{k: [v] for k, v in zip(output, values, strict=True)},
        output=output,
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match=re.escape(msg) + "$"):
        chain.to_storage(tmp_path / "out", signal=signal)


@pytest.mark.parametrize(
    "values,exported",
    [([], []), ([None], []), (["a", None], None)],
)
def test_to_storage_skips_union_values_that_are_not_files(
    test_session, tmp_path, values, exported
):
    """Empty or all-None ``File | str | None`` chains no-op; non-file rows fail."""
    (tmp_path / "a.txt").write_text("content")
    file = File(source=tmp_path.as_uri(), path="a.txt")
    values = [file if v == "file" else v for v in values]
    chain = dc.read_values(
        value=values, output={"value": File | str | None}, session=test_session
    )
    output = tmp_path / "out"
    if exported is None:
        with pytest.raises(DataChainParamsError, match="'value' contains no files"):
            chain.to_storage(output, signal="value")
        assert not output.exists()
    else:
        chain.to_storage(output, signal="value")
        assert [p.read_text() for p in output.rglob("*.txt")] == exported


@pytest.mark.parametrize("other", [NamedError(path="a.txt"), NumberedError(path=1)])
def test_to_storage_reads_paths_only_from_the_file_types_of_a_union(
    test_session, tmp_path, other
):
    """Non-File models with a ``path`` field are skipped rather than read as files."""
    (tmp_path / "a.txt").write_text("content")
    file = File(source=tmp_path.as_uri(), path="a.txt")
    chain = dc.read_values(
        value=[file, other], output={"value": File | type(other)}, session=test_session
    )
    chain.to_storage(tmp_path / "out", signal="value", placement="filename")
    assert [p.read_text() for p in (tmp_path / "out").iterdir()] == ["content"]


@pytest.mark.parametrize(
    "signal,second,exported",
    [
        ("value", "b.bin", {"a.bin": b"image", "b.bin": b"video"}),
        ("value", "a.bin", None),
        ("value.ImageFile", "a.bin", {"a.bin": b"image"}),
    ],
)
def test_to_storage_filename_checks_the_files_a_union_holds(
    test_session, tmp_path, signal, second, exported
):
    """Filename collision checks operate over the active exported union arm(s)."""
    for path, data in (("left/a.bin", b"image"), (f"right/{second}", b"video")):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(data)
    chain = dc.read_values(
        value=[
            ImageFile(source=tmp_path.as_uri(), path="left/a.bin"),
            VideoFile(source=tmp_path.as_uri(), path=f"right/{second}"),
        ],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    output = tmp_path / "out"
    if exported is None:
        with pytest.raises(ValueError, match="Files with the same name found"):
            chain.to_storage(output, signal=signal, placement="filename")
    else:
        chain.to_storage(output, signal=signal, placement="filename")
        assert {p.name: p.read_bytes() for p in output.iterdir()} == exported


def test_to_storage_nested_union_signal_errors(test_session, tmp_path):
    """Invalid signal types, mixed unions, and empty subclasses raise clear errors.

    Also verifies nested ``File`` fields like ``DocFile.thumbnail`` are not
    suggested when ``DocFile | int`` holds no rows.
    """
    (tmp_path / "b.mp4").write_bytes(b"vid")
    vid = VideoFile(source=tmp_path.as_uri(), path="b.mp4")

    invalid = dc.read_values(
        v=[VideoFragment(video=vid, start=0, end=1)],
        output={"v": ImageFile | VideoFragment},
        session=test_session,
    )
    with pytest.raises(SignalResolvingTypeError, match=r"^to_storage\(\)"):
        invalid.to_storage(tmp_path / "bad_type", signal=123)  # type: ignore[arg-type]
    with pytest.raises(
        DataChainParamsError,
        match=r"did you mean signal='v\.VideoFragment\.video'",
    ):
        invalid.to_storage(tmp_path / "mixed_no_files", signal="v")

    class DocFile(File):
        thumbnail: ImageFile

    no_files = dc.read_values(v=[1], output={"v": DocFile | int}, session=test_session)
    with pytest.raises(DataChainParamsError, match="contains no files") as exc_info:
        no_files.to_storage(tmp_path / "doc_empty", signal="v")
    assert "thumbnail" not in str(exc_info.value)


def test_to_storage_nested_union_exports_after_save(test_session, tmp_path):
    """Exporting nested unions and optionals works via ``save()`` and ``C(...)``.

    Covers nested union fields, nullable unions, omitted arms in mixed unions,
    and absent arms returning an empty no-op export.
    """
    (tmp_path / "a.bin").write_bytes(b"img")
    (tmp_path / "b.mp4").write_bytes(b"vid")
    img = ImageFile(source=tmp_path.as_uri(), path="a.bin")
    vid = VideoFile(source=tmp_path.as_uri(), path="b.mp4")

    dc.read_values(file=[img], session=test_session).to_storage(
        tmp_path / "col_ref", signal=dc.C("file"), placement="filename"
    )
    assert [p.name for p in (tmp_path / "col_ref").iterdir()] == ["a.bin"]

    chain = dc.read_values(
        outer=[MediaItem(media=img), None, MediaItem(media=vid)],
        media=[img, None, vid],
        output={"outer": MediaItem | None, "media": ImageFile | VideoFile | None},
        session=test_session,
    )
    chain.save("saved_media_union")
    reloaded = dc.read_dataset("saved_media_union", session=test_session)

    reloaded.to_storage(tmp_path / "nested", signal="outer.media", placement="filename")
    assert {p.name: p.read_bytes() for p in (tmp_path / "nested").iterdir()} == {
        "a.bin": b"img",
        "b.mp4": b"vid",
    }

    reloaded.to_storage(tmp_path / "nullable", signal="media", placement="filename")
    assert {p.name: p.read_bytes() for p in (tmp_path / "nullable").iterdir()} == {
        "a.bin": b"img",
        "b.mp4": b"vid",
    }

    reloaded.to_storage(
        tmp_path / "nested_col", signal=dc.C("outer.media"), placement="filename"
    )
    assert {p.name: p.read_bytes() for p in (tmp_path / "nested_col").iterdir()} == {
        "a.bin": b"img",
        "b.mp4": b"vid",
    }

    mixed = dc.read_values(
        v=[img, VideoFragment(video=vid, start=0, end=1)],
        frag=[VideoFragment(video=vid, start=0, end=1), None],
        output={"v": ImageFile | VideoFragment, "frag": VideoFragment | None},
        session=test_session,
    )
    mixed.to_storage(tmp_path / "omitted_arm", signal="v.video", placement="filename")
    assert [p.name for p in (tmp_path / "omitted_arm").iterdir()] == ["b.mp4"]
    mixed.to_storage(tmp_path / "opt_plain", signal="frag.video", placement="filename")
    assert [p.name for p in (tmp_path / "opt_plain").iterdir()] == ["b.mp4"]

    dc.read_values(
        media=[img], output={"media": ImageFile | VideoFile}, session=test_session
    ).to_storage(
        tmp_path / "absent_arm", signal="media.VideoFile", placement="filename"
    )
    assert not (tmp_path / "absent_arm").exists()


def test_to_storage_union_promoted_all_none_is_noop(test_session, tmp_path):
    """Exporting an empty ``File`` unioned with all-``None`` files is a no-op."""
    empty_plain_file = dc.read_values(
        file=[File(path="unused")], output={"file": File}, session=test_session
    ).filter(dc.C("file.path") == "missing")
    none_file = dc.read_values(
        file=[None], output={"file": File | None}, session=test_session
    )
    promoted_all_none = empty_plain_file.union(none_file)
    promoted_all_none.to_storage(tmp_path / "promoted_none", placement="filename")
    assert not (tmp_path / "promoted_none").exists()
