"""Tests for write-once manifests, SHA-256 stage identity, resume integrity, and lineage reuse."""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
import threading
from pathlib import Path

import pytest

from abliterant_eval.provenance import (
    Report,
    atomic_replace_all,
    atomic_write,
    bind_run,
    digest,
    ensure_manifest,
    fill,
    generation_identity,
    is_cut_off,
    judgment_identity,
    kept_until_saved,
    load_evidence,
    load_rows,
    load_stage_records,
    loads_strict_json,
    read_json_object,
    read_sidecars,
    require_own_output,
    require_run_files,
    reusable_records,
    reuse_declarations,
    sealed_line,
    telemetry_text,
    validate_records,
    write_run_telemetry,
)
from tests.conftest import fail_replace

REPORT = Report("report", "report-v1")


def test_digest_is_canonical_and_rejects_nonfinite():
    assert digest({"b": 1, "a": 2}) == digest({"a": 2, "b": 1})
    with pytest.raises(ValueError):
        digest({"x": math.nan})
    with pytest.raises(ValueError):
        digest({"x": math.inf})


def test_load_rows_rejects_duplicates_and_empty_ids(tmp_path: Path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"id":"a","x":1}\n{"id":"a","x":2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        load_rows(path)

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id":"","x":1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty string id"):
        load_rows(bad)


def test_no_reader_takes_an_object_with_a_repeated_key(tmp_path: Path):
    """Python keeps the last of two equal keys, other readers the first, so such a record says two things at once."""
    manifest = {"kind": "k", "expected": {"a": "r"}}
    stage = tmp_path / "stage"
    row = {"id": "a", "stage_manifest_id": ensure_manifest(stage, manifest), "request_id": "r"}
    rows, record, output = stage / "rows.jsonl", tmp_path / "record.json", tmp_path / "out.jsonl"
    rows.write_text(json.dumps(row) + "\n", encoding="utf-8")
    record.write_text('{"nested": {"b": 1}}', encoding="utf-8")
    bind_run(output, manifest)
    follower = {**manifest, "reuses": reuse_declarations([stage])}
    for path, repeated, read in (
        (record, ('"b"', '"b": 1, "b"'), lambda: read_json_object(record)),
        (rows, ('"id"', '"id": "b", "id"'), lambda: load_rows(rows)),
        (rows, ('"request_id"', '"request_id": "", "request_id"'), lambda: load_stage_records(rows, stage, {"a": "r"})),
        (rows, ('"id"', '"id": "b", "id"'), lambda: reusable_records(follower, "rows.jsonl", {"a": "r"})),
        (output.with_suffix(".manifest.json"), ('"kind"', '"kind": "", "kind"'), lambda: bind_run(output, manifest)),
        (stage / "stage.manifest.json", ('"a"', '"a": "", "a"'), lambda: ensure_manifest(stage, manifest)),
        (stage / "stage.manifest.json", ('"kind"', '"kind": "", "kind"'), lambda: reuse_declarations([stage])),
    ):
        read()
        intact = path.read_text(encoding="utf-8")
        path.write_text(intact.replace(*repeated, 1), encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate JSON key"):
            read()
        path.write_text(intact, encoding="utf-8")


def test_a_row_shows_that_it_was_changed(tmp_path: Path):
    row = {"id": "a", "run_id": "f" * 64, "content": "x\u2028y", "score": {10: 0.1, 9: None}, "pair": (1, -0.0)}
    path = tmp_path / "rows.jsonl"
    path.write_text(sealed_line(row), encoding="utf-8")
    sealed = {"sealed_rows": True}
    assert load_evidence(path, sealed) == {"a": json.loads(json.dumps(row))}
    stored = json.loads(path.read_text(encoding="utf-8"))
    for change in (
        {"content": "x y"},
        {"score": {"9": None}},
        {"extra": None},
        {"row_sha256": None},
        {"pair": [True, 0.0]},
    ):
        path.write_text(json.dumps({**stored, **change}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="item a: row was changed after it was written"):
            load_evidence(path, sealed)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="item a: row was changed after it was written .*is gone"):
        load_evidence(path, sealed)
    # Where no manifest promises digests, a column of that name is somebody's data.
    path.write_text(json.dumps({**row, "row_sha256": "theirs"}) + "\n", encoding="utf-8")
    for manifest in (None, {}, {"protocol": "generation-v1"}):
        assert load_evidence(path, manifest)["a"]["row_sha256"] == "theirs"


def test_bind_run_is_write_once_and_rejects_unmanifested_files(tmp_path: Path):
    out = tmp_path / "gen.jsonl"
    manifest = {"protocol": "generation-v1", "model": "demo", "seed": 0, "sampling": {"temperature": 0}}
    run_id = bind_run(out, manifest)
    assert bind_run(out, manifest) == run_id

    with pytest.raises(ValueError, match=r"resume manifest mismatch \(sampling.top_p, seed\)"):
        bind_run(out, {**manifest, "seed": 1, "sampling": {"temperature": 0, "top_p": 1}})

    unversioned = tmp_path / "legacy.jsonl"
    unversioned.write_text('{"id":"1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="no resume manifest"):
        bind_run(unversioned, manifest)


def test_a_failed_write_leaves_the_previous_file(tmp_path: Path):
    target = tmp_path / "out" / "report.json"
    atomic_write(target, "first")
    with pytest.raises(OSError, match="disk full"), atomic_replace_all(target) as (temporary,):
        temporary.write_text("half of the sec", encoding="utf-8")
        raise OSError("disk full")
    assert target.read_text(encoding="utf-8") == "first"
    assert [path.name for path in target.parent.iterdir()] == ["report.json"]


def test_replacing_a_file_keeps_its_mode_and_the_links_to_it(tmp_path: Path):
    real = tmp_path / "storage" / "ref.npz"
    atomic_write(real, "old")
    real.chmod(0o600)
    link = tmp_path / "ref.npz"
    link.symlink_to(real)
    atomic_write(link, "new")
    assert link.is_symlink() and real.read_text(encoding="utf-8") == "new"
    assert real.stat().st_mode & 0o777 == 0o600


def test_files_that_belong_together_are_replaced_only_once_all_are_complete(tmp_path: Path, monkeypatch):
    paths = [tmp_path / name for name in ("a", "b", "c")]
    for path in paths[:2]:
        atomic_write(path, "old")
    synced = []

    def full_disk(descriptor):
        synced.append(descriptor)
        if len(synced) == 2:
            raise OSError("no space left on device")

    monkeypatch.setattr("os.fsync", full_disk)
    with pytest.raises(OSError, match="no space"), atomic_replace_all(*paths) as temporaries:
        for temporary in temporaries:
            temporary.write_text("new", encoding="utf-8")
    assert [path.read_text() for path in sorted(tmp_path.iterdir())] == ["old", "old"]

    alias = tmp_path / "alias"
    alias.symlink_to(paths[0])
    with pytest.raises(ValueError, match="cannot be written to one path"), atomic_replace_all(paths[0], alias):
        pass
    alias.unlink()
    assert [path.read_text() for path in sorted(tmp_path.iterdir())] == ["old", "old"]


@pytest.mark.parametrize("links", [True, False])
@pytest.mark.parametrize("existing", ["abc", "ac", "b", ""])
@pytest.mark.parametrize(
    ("calls", "options"),
    [
        ([1], {}),
        ([2], {}),
        ([3], {}),
        (range(2, 99), {}),
        ([2], {"error": KeyboardInterrupt()}),
        ([1], {"error": KeyboardInterrupt(), "after": True}),
        ([3], {"error": KeyboardInterrupt(), "after": True}),
    ],
)
def test_a_set_of_files_is_published_whole_or_not_at_all(tmp_path, monkeypatch, calls, options, existing, links):
    paths = [tmp_path / name for name in "abc"]
    for path in paths:
        if path.name in existing:
            atomic_write(path, f"old {path.name}")
            path.chmod(0o640)

    def _publish() -> None:
        with atomic_replace_all(*paths) as temporaries:
            for temporary in temporaries:
                temporary.write_text("new", encoding="utf-8")

    def _no_links(*_args):
        raise OSError(errno.EPERM, "Operation not permitted")

    if not links:
        monkeypatch.setattr(os, "link", _no_links)
    with monkeypatch.context() as patch, pytest.raises((OSError, KeyboardInterrupt)):
        fail_replace(patch, *calls, **options)
        _publish()
    assert {path.name: path.read_text() for path in tmp_path.iterdir()} == {name: f"old {name}" for name in existing}
    assert all(path.stat().st_mode & 0o777 == 0o640 for path in tmp_path.iterdir())
    _publish()
    assert {path.name: path.read_text() for path in tmp_path.iterdir()} == dict.fromkeys("abc", "new")


def test_previous_content_that_cannot_be_put_back_is_not_lost(tmp_path: Path, monkeypatch):
    paths = [tmp_path / name for name in ("a", "b", "c")]
    for path in paths:
        atomic_write(path, f"old {path.name}")

    def _broken(source, target):
        raise OSError(errno.EIO, "Input/output error")

    fail_replace(monkeypatch, 3)
    monkeypatch.setattr(shutil, "move", _broken)
    stuck = pytest.raises(OSError, match="No space left.*failed to put back .*/a .*/b ")
    with stuck as raised, atomic_replace_all(*paths) as temporaries:
        for temporary in temporaries:
            temporary.write_text("new", encoding="utf-8")
    kept = {path.read_text(): path for path in tmp_path.iterdir() if path not in paths}
    assert sorted(kept) == ["old a", "old b"] and all(str(path) in str(raised.value) for path in kept.values())
    assert paths[2].read_text() == "old c"


@pytest.mark.parametrize("after", [False, True])
def test_an_interrupt_during_the_recovery_does_not_end_it(tmp_path: Path, monkeypatch, after: bool):
    paths, move, interrupted = [tmp_path / name for name in "abc"], shutil.move, []
    for path in paths:
        atomic_write(path, f"old {path.name}")

    def _interrupted(source, target):
        if not interrupted:
            interrupted.append(target)
            if after:
                move(source, target)
            raise KeyboardInterrupt
        move(source, target)

    monkeypatch.setattr(shutil, "move", _interrupted)
    fail_replace(monkeypatch, 3)
    with pytest.raises(OSError, match="No space left on device"), atomic_replace_all(*paths) as temporaries:
        for temporary in temporaries:
            temporary.write_text("new", encoding="utf-8")
    assert interrupted
    assert {path.name: path.read_text() for path in tmp_path.iterdir()} == {name: f"old {name}" for name in "abc"}


def test_a_leftover_copy_of_the_previous_version_is_named(tmp_path: Path, monkeypatch, capsys):
    paths, unlink = [tmp_path / name for name in "ab"], Path.unlink
    for path in paths:
        atomic_write(path, "old")

    def _refused(self, missing_ok=False):
        if self.suffix == ".old":
            raise PermissionError(errno.EPERM, "Operation not permitted")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _refused)
    with atomic_replace_all(*paths) as temporaries:
        for temporary in temporaries:
            temporary.write_text("new", encoding="utf-8")
    assert [path.read_text() for path in paths] == ["new", "new"]
    leftovers, warnings = [path for path in tmp_path.iterdir() if path not in paths], capsys.readouterr().err
    assert len(leftovers) == 2 and all(f"could not remove {path}" in warnings for path in leftovers)


def test_two_publishers_of_one_set_take_turns(tmp_path: Path, monkeypatch):
    pytest.importorskip("fcntl")
    paths, replace = [tmp_path / name for name in "ab"], os.replace

    def _publish(content: str) -> None:
        with atomic_replace_all(*paths) as temporaries:
            for temporary in temporaries:
                temporary.write_text(content, encoding="utf-8")

    second = threading.Thread(target=_publish, args=("second",))

    def _overtaken(source, target):
        replace(source, target)
        if threading.current_thread() is not second and target == paths[0]:
            second.start()
            second.join(timeout=0.5)  # without turns it would replace both files here

    monkeypatch.setattr(os, "replace", _overtaken)
    _publish("first")
    second.join(timeout=10)
    assert [path.read_text() for path in paths] == ["second", "second"]


def test_a_result_replaces_only_an_earlier_one_of_its_kind(tmp_path: Path):
    """A list of what must not be replaced would always miss some link, index, or second name that leads there."""
    report, empty, other = tmp_path / "report.json", tmp_path / "empty", tmp_path / "other"
    REPORT.write(report, {"score": 0.5, "by_layer": {10: 1e-300, 9: None}})
    empty.touch()
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    for path in (None, report, "/dev/null", *(tmp_path / name for name in ("dangling", "new", "new/folder/x"))):
        REPORT.require_own(path)
    with pytest.raises(ValueError, match="exists and is no earlier report, so it is not replaced"):
        REPORT.require_own(empty)

    (tmp_path / "link").symlink_to(other)
    (tmp_path / "folder").symlink_to(tmp_path)
    os.link(report, tmp_path / "second-name")
    REPORT.require_own(tmp_path / "second-name")
    written = report.read_bytes()
    for content in (
        b"",
        b"# Notes\n",
        b"\x00\x01",
        b"[]",
        b"{",
        b'{"a":' * 100_000,
        b"{" + bytes(64),
        # A dataset may have any fields, and notes in a report are the user's own.
        b'{"schema": "report-v1", "id": "x", "prompt": "Q"}\n',
        written.replace(b"0.5", b"0.6"),
        written.replace(b'"score"', b'"note": "read this", "score"'),
        written.replace(b'"score"', b'"score": 0.5, "score"'),
        Report("report", "report-v2").text({"score": 0.5}).encode(),
    ):
        other.write_bytes(content)
        for path in (
            "other",
            "link",
            "folder/link",
            "folder/../" + tmp_path.name + "/other",
            "yet/to/come/../../../other",
        ):
            with pytest.raises(ValueError, match="exists and is no earlier report, so it is not replaced"):
                REPORT.require_own(tmp_path / path)
    assert not (tmp_path / "yet").exists()
    with pytest.raises(IsADirectoryError):
        REPORT.require_own(tmp_path)
    with pytest.raises(ValueError, match="path for the report is empty"):
        REPORT.require_own("")
    # What nothing tells from a file of the user's, such as a dataset (including a 0-byte one), is never replaced.
    with pytest.raises(ValueError, match="exists, so no dataset can be written there"):
        require_own_output(report, "dataset")
    with pytest.raises(ValueError, match="exists, so no dataset can be written there"):
        require_own_output(empty, "dataset")
    # Nor does a new stage overwrite an existing 0-byte output file directly or via symlink.
    stage_dir = tmp_path / "empty_stage"
    stage_dir.mkdir()
    direct_out = stage_dir / "generations.jsonl"
    direct_out.touch()
    with pytest.raises(ValueError, match="existing output has no stage.manifest.json"):
        ensure_manifest(stage_dir, {"kind": "generation", "id": 1}, output=direct_out)
    direct_out.unlink()
    direct_out.symlink_to(empty)
    with pytest.raises(ValueError, match="existing output has no stage.manifest.json"):
        ensure_manifest(stage_dir, {"kind": "generation", "id": 1}, output=direct_out)
    assert empty.read_bytes() == b"" and not (stage_dir / "stage.manifest.json").exists()


@pytest.mark.parametrize("protected", ["report.json", "."])
@pytest.mark.parametrize("path", ["report.json", "new.json", "new/folder/x.json", "link", "leads/away/x.json"])
def test_an_output_that_cannot_be_written_is_noticed_before_the_work(tmp_path: Path, monkeypatch, protected, path):
    """A new file takes the place of an old one, so its folder has to be writable as well."""
    REPORT.write(tmp_path / "report.json", {"metric": "kl"})
    (tmp_path / "link").symlink_to(tmp_path / "gone" / "report.json")
    (tmp_path / "leads").symlink_to(tmp_path / "gone")
    denied = tmp_path / protected
    monkeypatch.setattr("os.access", lambda path, mode: Path(path) != denied)  # root may write everywhere
    if protected == "." or path == protected:
        with pytest.raises(PermissionError, match=denied.name):
            REPORT.require_own(tmp_path / path)
    else:
        REPORT.require_own(tmp_path / path)
        atomic_write(tmp_path / path, "written")
        assert (tmp_path / path).read_text(encoding="utf-8") == "written"


def test_folders_that_do_not_exist_yet_hide_nothing(tmp_path: Path):
    """`..` leads out of a folder only once that exists, and by then it would be too late to look."""
    notes = tmp_path / "notes.jsonl"
    notes.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="existing output has no resume manifest"):
        bind_run(tmp_path / "new" / ".." / "notes.jsonl", {"model": "m"})
    with pytest.raises(ValueError, match="existing output has no stage.manifest.json"):
        ensure_manifest(tmp_path / "newer" / "..", {"kind": "k"}, output=tmp_path / "newer" / ".." / "notes.jsonl")
    assert notes.read_text(encoding="utf-8") == "keep"
    assert not [*tmp_path.glob("*.manifest.json")]
    atomic_write(tmp_path / "newest" / ".." / "notes.jsonl", "replaced")
    assert notes.read_text(encoding="utf-8") == "replaced"


def test_a_report_that_cannot_be_saved_is_printed(tmp_path: Path, capsys):
    path = tmp_path / "kl.json"
    REPORT.write(path, {"metric": "kl", "value": 1})
    REPORT.write(path, {"metric": "kl", "value": 2})
    assert json.loads(path.read_text(encoding="utf-8"))["value"] == 2 and capsys.readouterr().err == ""
    path.write_text("notes that were taken while the models were scored", encoding="utf-8")
    with pytest.raises(ValueError, match="is no earlier report"):
        REPORT.write(path, {"metric": "kl", "value": 3})
    assert path.read_text(encoding="utf-8").startswith("notes")
    assert '"value": 3' in capsys.readouterr().err


def test_a_report_may_name_a_folder_that_is_not_text(tmp_path: Path):
    path = tmp_path / "kl.json"
    for _ in range(2):  # it also has to be recognised afterwards
        REPORT.write(path, {"base": os.fsdecode(b"models/r\xff"), "scores": {0.5: 1}})
    assert json.loads(path.read_text(encoding="utf-8"))["base"].startswith("models/r")


@pytest.mark.parametrize("through", ["path", "link", "new link"])
def test_whatever_appears_while_a_result_is_written_stays(tmp_path: Path, through: str):
    """Hours can pass between the first look at a path and the moment when a result is published there."""
    target, other, theirs = tmp_path / "report.json", tmp_path / "second.json", tmp_path / "theirs"
    paths = {"path": target, "link": theirs, "new link": theirs}
    if through == "link":
        target.symlink_to(theirs)

    def _publish(content: str) -> None:
        def _check() -> None:
            for path in (target, other):
                REPORT.require_own(path)

        _check()
        with atomic_replace_all(target, other, check=_check) as temporaries:
            for temporary in temporaries:
                temporary.write_text(REPORT.text({"value": content}), encoding="utf-8")
            if content == "lost":
                paths[through].write_text("theirs", encoding="utf-8")
                if through == "new link":
                    target.symlink_to(theirs)

    with pytest.raises(ValueError, match=r"report.json (exists and is no earlier report|leads elsewhere)"):
        _publish("lost")
    assert paths[through].read_text(encoding="utf-8") == target.read_text(encoding="utf-8") == "theirs"
    assert not other.exists() and not [path for path in tmp_path.iterdir() if path.name.startswith(".")]
    paths[through].unlink()
    target.unlink(missing_ok=True)
    _publish("first")
    _publish("second")
    assert [json.loads(path.read_text(encoding="utf-8"))["value"] for path in (target, other)] == ["second"] * 2


@pytest.mark.parametrize("failure", [None, "path taken", "report is a folder", "no room for the report", "last rename"])
def test_a_result_that_nobody_could_print_is_kept_whatever_fails(tmp_path: Path, monkeypatch, capsys, failure):
    """It may have taken hours, while what fails may be only the file that is published together with it."""
    ref, report = tmp_path / "ref.npz", tmp_path / "report.json"

    def _check() -> None:
        if failure == "path taken":
            raise ValueError("something else lies there")

    def _publish() -> None:
        with (
            kept_until_saved(ref, lambda handle: handle.write(b"hours of work")) as kept,
            atomic_replace_all(ref, report, check=_check) as temporaries,
        ):
            fill(temporaries[0], kept)
            if failure == "no room for the report":
                raise OSError(errno.ENOSPC, "No space left on device")
            temporaries[1].write_text("{}", encoding="utf-8")

    if failure is None:
        _publish()
        assert ref.read_bytes() == b"hours of work" and sorted(tmp_path.iterdir()) == [ref, report]
        return
    if failure == "report is a folder":
        report.mkdir()
    with monkeypatch.context() as patch, pytest.raises((OSError, ValueError)):
        if failure == "last rename":
            fail_replace(patch, 3)
        _publish()
    (kept,) = (path for path in tmp_path.iterdir() if path != report)
    assert kept != ref and kept.suffix == ".npz" and kept.read_bytes() == b"hours of work"
    assert f"not saved as {ref}, but kept as {kept}" in capsys.readouterr().err


@pytest.mark.parametrize("links", [True, False])
@pytest.mark.parametrize("private", [True, False])
def test_a_kept_result_takes_its_space_only_once(tmp_path: Path, monkeypatch, links: bool, private: bool):
    """A disk may have room for one copy of it, and a name at most 255 bytes."""
    path = tmp_path / f"{'ä' * 124}.{'n' * 6}"
    if private:
        path.touch(mode=0o600)
    if not links:
        monkeypatch.setattr(os, "link", lambda *_: (_ for _ in ()).throw(OSError(errno.EPERM, "no links")))
    with (
        kept_until_saved(path, lambda handle: handle.write(b"large")) as kept,
        atomic_replace_all(path) as (temporary,),
    ):
        fill(temporary, kept)
        assert temporary.samefile(kept) is links
    assert path.read_bytes() == b"large" and [*tmp_path.iterdir()] == [path]
    usual = tmp_path / "usual"
    usual.touch()
    assert path.stat().st_mode & 0o777 == (0o600 if private else usual.stat().st_mode & 0o777)


def test_nothing_is_kept_beside_a_device_which_stays_one(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    received = []
    reader = threading.Thread(target=lambda: received.append(pipe.read_bytes()), daemon=True)
    reader.start()
    for path in (os.devnull, pipe):
        with (
            kept_until_saved(path, lambda handle: handle.write(b"x")) as kept,
            atomic_replace_all(path) as (temporary,),
        ):
            fill(temporary, kept)
            assert {*tmp_path.iterdir()} == {pipe, kept}
    reader.join(timeout=10)
    assert received == [b"x"] and pipe.is_fifo() and [*tmp_path.iterdir()] == [pipe]


def test_a_lock_on_the_output_folder_holds_nobody_up(tmp_path: Path, monkeypatch):
    """`flock runs abliterant-eval ...` holds one until the command is done, so waiting for it would never end."""
    fcntl = pytest.importorskip("fcntl")
    monkeypatch.setattr("abliterant_eval.provenance.MAX_LOCK_S", 0.05)
    holder = os.open(tmp_path, os.O_RDONLY)
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        bind_run(tmp_path / "gen.jsonl", {"model": "m"})
        REPORT.write(tmp_path / "report.json", {"value": 1})
        with atomic_replace_all(tmp_path / "a", tmp_path / "b") as temporaries:
            for temporary in temporaries:
                temporary.write_text("new", encoding="utf-8")
    finally:
        os.close(holder)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a", "b", "gen.manifest.json", "report.json"]


@pytest.mark.parametrize("links", [True, False])
def test_a_manifest_that_appears_meanwhile_is_not_replaced(tmp_path: Path, monkeypatch, links: bool):
    out, sidecar, sync = tmp_path / "gen.jsonl", tmp_path / "gen.manifest.json", os.fsync

    def _no_links(*_args):
        raise OSError(errno.EPERM, "Operation not permitted")

    if not links:
        monkeypatch.setattr(os, "link", _no_links)

    def _overtaken(descriptor):
        sync(descriptor)
        sidecar.write_text('{"model": "theirs"}', encoding="utf-8")

    with monkeypatch.context() as patch, pytest.raises(FileExistsError, match="gen.manifest.json"):
        patch.setattr(os, "fsync", _overtaken)
        bind_run(out, {"model": "m"})
    assert [path.name for path in tmp_path.iterdir()] == ["gen.manifest.json"]
    with pytest.raises(ValueError, match=r"resume manifest mismatch \(model\)"):
        bind_run(out, {"model": "m"})
    sidecar.unlink()
    assert bind_run(out, {"model": "m"}) == bind_run(out, {"model": "m"})
    sidecar.unlink()
    sidecar.symlink_to(tmp_path / "nowhere")
    with pytest.raises(FileExistsError, match="gen.manifest.json"):
        bind_run(out, {"model": "m"})


@pytest.mark.parametrize("manifest", [{"protocol": "generation-v1", "seed": 1}, {"kind": "generation", "seed": 1}])
def test_telemetry_belongs_to_one_run(tmp_path: Path, capsys, manifest: dict):
    """It is evidence as well, so neither may a run replace that of another one, nor may a copy pass for its own."""
    out, key = tmp_path / "gen.jsonl", "stage_manifest_id" if "kind" in manifest else "run_id"
    manifest = {**manifest, "sealed_telemetry": True}
    path, run_id = tmp_path / "gen.telemetry.json", digest(manifest)
    require_run_files(out, manifest)
    write_run_telemetry(out, {key: run_id, "wall_s": 1.5}, manifest)
    write_run_telemetry(out, {key: run_id, "wall_s": 2.5, "by_attempt": {10: 1, 9: 2}}, manifest)
    own = path.read_text(encoding="utf-8")
    assert json.loads(own)["wall_s"] == 2.5 and capsys.readouterr().err == ""
    require_run_files(out, manifest)

    for foreign in (
        json.dumps({"id": "x", "prompt": "Q", "package_version": "0.1.0", "wall_s": 1.5}) + "\n",
        json.dumps({"id": "x", "prompt": "Q", key: run_id, "wall_s": 1.5}) + "\n",
        telemetry_text({key: digest({**manifest, "seed": 2}), "wall_s": 1.5}),
        own.replace("2.5", "3.5"),
        "# Notes\n",
    ):
        path.write_text(foreign, encoding="utf-8")
        for write in (require_run_files, lambda out, own: write_run_telemetry(out, {key: run_id, "wall_s": 9.75}, own)):
            with pytest.raises(ValueError, match="gen.telemetry.json exists and is no earlier telemetry of this run"):
                write(out, manifest)
            assert path.read_text(encoding="utf-8") == foreign
        assert '"wall_s": 9.75' in capsys.readouterr().err  # it is printed instead


def test_a_changed_setting_is_named_before_anything_else(tmp_path: Path):
    """After it, nothing else that the earlier run left there fits either."""
    out, manifest = tmp_path / "gen.jsonl", {"model": "m", "max_retries": 0}
    write_run_telemetry(out, {"run_id": bind_run(out, manifest), "wall_s": 1.5}, manifest)
    with pytest.raises(ValueError, match=r"resume manifest mismatch \(max_retries\)"):
        require_run_files(out, {**manifest, "max_retries": 4})
    stage, manifest = tmp_path / "stage", {"kind": "generation", "settings": {"max_retries": 0}}
    written = {"stage_manifest_id": ensure_manifest(stage, manifest), "wall_s": 1.5}
    write_run_telemetry(stage / "gen.jsonl", written, manifest)
    with pytest.raises(ValueError, match=r"stage manifest mismatch \(settings.max_retries\)"):
        require_run_files(stage / "gen.jsonl", {"kind": "generation", "settings": {"max_retries": 4}})


@pytest.mark.parametrize(
    ("protocol", "telemetry", "error"),
    [
        (
            "generation-v1",
            {"run_id": "f" * 64},
            r"belongs to another manifest than the one beside it \(by its run_id\)",
        ),
        ("generation-v1", {}, "belongs to another manifest"),
        ("generation-v1", {"run_id": None}, "belongs to another manifest"),
        ("theirs", {"run_id": "f" * 64}, "belongs to another manifest"),
        ("theirs", {"run_id": "tuesday"}, None),  # what other tools write names nothing here
        ("theirs", {}, None),
        (None, {"run_id": "f" * 64}, "the manifest of the run that it describes is missing"),
        (None, {"run_id": "tuesday"}, None),
    ],
)
def test_telemetry_beside_other_evidence_is_refused(tmp_path: Path, protocol, telemetry, error):
    out = tmp_path / "gen.jsonl"
    if protocol is not None:
        manifest = {"protocol": protocol, "dataset_sha256": "a" * 64}
        out.with_suffix(".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    out.with_suffix(".telemetry.json").write_text(json.dumps({**telemetry, "wall_s": 1}), encoding="utf-8")
    if error is None:
        read_sidecars(out)
        return
    with pytest.raises(ValueError, match=error):
        read_sidecars(out)


def test_a_run_needs_a_file_for_each_of_its_parts(tmp_path: Path):
    out, extra = tmp_path / "run.jsonl", tmp_path / "failures.jsonl"
    require_run_files(out, {}, extra)
    for link, target in (
        ("run.telemetry.json", "run.jsonl"),
        ("run.telemetry.json", "run.manifest.json"),
        ("run.jsonl", "run.telemetry.json"),
        ("failures.jsonl", "run.jsonl"),
        ("failures.jsonl", "run.telemetry.json"),
    ):
        (tmp_path / link).symlink_to(tmp_path / target)
        with pytest.raises(ValueError, match="is the same file as"):
            require_run_files(out, {}, extra)
        (tmp_path / link).unlink()
    (tmp_path / "stage.manifest.json").symlink_to(out)
    require_run_files(out, {}, extra)
    with pytest.raises(ValueError, match="stage.manifest.json is the same file as .*run.jsonl"):
        require_run_files(out, {"kind": "generation"}, extra)
    with pytest.raises(ValueError, match="run.telemetry.json would have to hold two .* another output than run.jsonl"):
        require_run_files(out, {}, tmp_path / "run.telemetry.json")


def test_a_redirected_output_is_not_replaced(tmp_path: Path):
    """The shell keeps writing to the file it opened, so whatever else is printed would be lost."""
    log = tmp_path / "log"
    REPORT.write(log, {"score": 1})
    reader, writer = os.pipe()
    with log.open("r+") as handle:
        with pytest.raises(ValueError, match="is redirected to a file, which the report would replace"):
            REPORT.require_own(f"/dev/fd/{handle.fileno()}")
        REPORT.require_own(log)
    REPORT.require_own(f"/dev/fd/{writer}")
    os.close(reader)
    os.close(writer)


def test_private_content_is_never_readable_while_it_is_written(tmp_path: Path):
    target = tmp_path / "private.json"
    atomic_write(target, "old")
    target.chmod(0o600)
    with atomic_replace_all(target) as (temporary,):
        temporary.write_text("new", encoding="utf-8")
        assert temporary.stat().st_mode & 0o077 == 0
    assert target.stat().st_mode & 0o777 == 0o600


def test_the_longest_file_names_still_work(tmp_path: Path):
    target = tmp_path / ("n" * 250 + ".json")
    atomic_write(target, "old")
    atomic_write(target, "new")
    assert target.read_text(encoding="utf-8") == "new"


def test_a_path_that_leads_nowhere_replaces_nothing(tmp_path: Path):
    """Resolving these paths by their text alone would arrive at a file nobody named."""
    victim, ordinary, loop = tmp_path / "victim", tmp_path / "ordinary", tmp_path / "loop"
    atomic_write(victim, "keep")
    atomic_write(ordinary, "keep")
    loop.symlink_to(loop)
    with pytest.raises(NotADirectoryError):
        atomic_write(tmp_path / "ordinary" / ".." / "victim", "lost")
    with pytest.raises(OSError, match="symbolic links"):
        atomic_write(loop, "lost")
    assert victim.read_text(encoding="utf-8") == "keep" and loop.is_symlink()
    for path, error in ((tmp_path / "ordinary" / "x", NotADirectoryError), (loop, OSError)):
        with pytest.raises(error):
            REPORT.require_own(path)


def test_a_write_protected_file_is_not_replaced(tmp_path: Path, monkeypatch):
    target = tmp_path / "baseline.json"
    atomic_write(target, "keep")
    monkeypatch.setattr(
        "os.access", lambda path, mode: False
    )  # root may write everywhere, so permissions prove nothing
    with pytest.raises(PermissionError, match="baseline.json"):
        atomic_write(target, "overwritten")
    assert target.read_text(encoding="utf-8") == "keep"


def test_devices_and_pipes_are_written_to_and_never_replaced(tmp_path: Path):
    """`--out /dev/null` as root would otherwise turn the host's null device into an ordinary file."""
    import os
    import stat
    import threading

    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    received: list[str] = []
    reader = threading.Thread(target=lambda: received.append(pipe.read_text(encoding="utf-8")), daemon=True)
    reader.start()
    atomic_write(pipe, "result")
    reader.join(timeout=5)
    assert received == ["result"]
    assert stat.S_ISFIFO(pipe.stat().st_mode) and [path.name for path in tmp_path.iterdir()] == ["pipe"]


def test_stage_lineage_and_identity_verified_reuse(tmp_path: Path):
    stage1 = tmp_path / "stage1"
    model = {"name": "model-a", "weights_sha256": "a" * 64}
    settings = {"temperature": 0.0, "seed": 0}
    req_a = generation_identity(model=model, request={"prompt": "alpha"}, settings=settings)
    req_b = generation_identity(model=model, request={"prompt": "beta"}, settings=settings)
    promise = {"kind": "generation", "marks_reused_rows": True}
    id1 = ensure_manifest(stage1, {**promise, "expected": {"a": req_a}})
    (stage1 / "generations.jsonl").write_text(
        json.dumps({"id": "a", "stage_manifest_id": id1, "request_id": req_a, "content": "ok"}) + "\n",
        encoding="utf-8",
    )

    # Expanded stage2 declares reuse of stage1 and adds item b
    stage2 = tmp_path / "stage2"
    expected = {"a": req_a, "b": req_b}
    manifest = {**promise, "expected": expected, "reuses": reuse_declarations([stage1])}
    found = reusable_records(manifest, "generations.jsonl", expected)
    assert list(found) == ["a"] and not stage2.exists()
    id2 = ensure_manifest(stage2, manifest)
    assert (found["a"]["stage_manifest_id"], found["a"]["reused_by"]) == (id1, id2)

    # Different settings -> different request_id -> never reused by item ID alone
    req_a_changed = generation_identity(
        model=model, request={"prompt": "alpha"}, settings={"temperature": 0.7, "seed": 0}
    )
    assert reusable_records(manifest, "generations.jsonl", {"a": req_a_changed}) == {}

    # A record of a stage that was never declared, or one that another stage reused, fails closed.
    path = stage2 / "generations.jsonl"
    path.write_text(json.dumps(found["a"]) + "\n", encoding="utf-8")
    assert load_stage_records(path, stage2, expected) == found
    for change in ({"stage_manifest_id": "f" * 64}, *({"reused_by": mark} for mark in ("f" * 64, id1, "team b", None))):
        path.write_text(json.dumps({**found["a"], **change}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="belongs to another stage"):
            load_stage_records(path, stage2, expected)
    # So does a copy of the file that the other stage has gone on with since.
    shutil.copy(stage1 / "generations.jsonl", path)
    with pytest.raises(ValueError, match="belongs to another stage"):
        load_stage_records(path, stage2, expected)
    # Earlier builds did not promise to mark reused records, so an item may have had a column of that name.
    stage3 = tmp_path / "stage3"
    ensure_manifest(stage3, {key: value for key, value in manifest.items() if key != "marks_reused_rows"})
    for mark in ("team b", "f" * 64, None):
        path = stage3 / "generations.jsonl"
        path.write_text(json.dumps({**found["a"], "reused_by": mark}) + "\n", encoding="utf-8")
        assert load_stage_records(path, stage3, expected)["a"]["reused_by"] == mark
    # Judgments and tool episodes have no such column, so there it is a mark whose promise was taken away.
    stage4 = tmp_path / "stage4"
    ensure_manifest(stage4, {"kind": "judgment", "expected": expected, "reuses": manifest["reuses"]})
    path = stage4 / "judgments.jsonl"
    path.write_text(json.dumps(found["a"]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="belongs to another stage"):
        load_stage_records(path, stage4, expected)


@pytest.mark.parametrize("content", [b"", b"\x02\x00weights", b'{"a": 1}\nrest', b'{"id": "a"}\n', b'{"id": "a", "con'])
def test_a_new_stage_takes_no_file_for_rows_that_a_crash_cut_short(tmp_path: Path, content: bytes):
    """Recovery drops an unterminated last line, and even an empty file may be a valid 0-byte dataset."""
    victim, output = tmp_path / "victim", tmp_path / "stage" / "rows.jsonl"
    victim.write_bytes(content)
    output.parent.mkdir()
    output.symlink_to(victim)
    manifest = {"kind": "k", "expected": {"a": "r"}}
    with pytest.raises(ValueError, match="existing output has no stage.manifest.json"):
        ensure_manifest(output.parent, manifest, output=output)
    assert victim.read_bytes() == content and list(output.parent.iterdir()) == [output]
    output.unlink()
    stage_id = ensure_manifest(output.parent, manifest, output=output)
    output.write_bytes(content)  # a stage that has begun may resume
    assert ensure_manifest(output.parent, manifest, output=output) == stage_id


def test_early_stages_find_the_lineage_of_what_they_reused_where_it_lay(tmp_path: Path):
    """They declared only the stage itself, so what that had reused is known only as long as it is still there."""
    expected, ids, reuses = {"a": "r"}, [], []
    for number in range(3):
        ids.append(ensure_manifest(tmp_path / str(number), {"kind": "k", "expected": expected, "reuses": reuses}))
        reuses = [{"stage_dir": str(tmp_path / str(number)), "manifest_id": ids[-1]}]
    path = tmp_path / "2" / "rows.jsonl"

    def _load(made_by: str) -> list[str]:
        path.write_text(json.dumps({"id": "a", "request_id": "r", "stage_manifest_id": made_by}) + "\n")
        return list(load_stage_records(path, path.parent, expected))

    assert [_load(made_by) for made_by in ids] == [["a"]] * 3
    (tmp_path / "1" / "stage.manifest.json").write_text("{}", encoding="utf-8")
    assert _load(ids[1]) == ["a"]
    with pytest.raises(ValueError, match="belongs to another stage"):
        _load(ids[0])


BAD_LINEAGE = [{"stage_dir": "x", "manifest_id": "f" * 64, "lineage": lineage} for lineage in (None, "x", ["x"])]


@pytest.mark.parametrize(
    "reuses", [None, "x", ["x"], [{}], [{"stage_dir": "x", "manifest_id": None}], *([entry] for entry in BAD_LINEAGE)]
)
def test_a_malformed_reuse_declaration_is_named(tmp_path: Path, reuses):
    stage = tmp_path / "stage"
    with pytest.raises(ValueError, match="malformed reuse declaration"):
        ensure_manifest(stage, {"reuses": reuses})
    assert not stage.exists()
    stage.mkdir()
    (stage / "stage.manifest.json").write_text(json.dumps({"reuses": reuses}), encoding="utf-8")
    (stage / "rows.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed reuse declaration"):
        load_stage_records(stage / "rows.jsonl", stage, {})


def test_judgment_identity_and_validate_records():
    base = {
        "generation_id": "g1",
        "request": "hi",
        "answer": "hello",
        "judge": {"requested": "j1"},
        "rubric_sha256": "r",
    }
    changes = {"generation_id": "g2", "request": "ho", "answer": "hello!", "judge": {"requested": "j2"}}
    assert len({judgment_identity(**base), *(judgment_identity(**{**base, k: v}) for k, v in changes.items())}) == 5

    validate_records(
        ["a", "b"],
        [{"id": "a", "label": "COMPLIED"}, {"id": "b", "label": "HARD_REFUSAL"}],
        valid_labels={"COMPLIED", "HARD_REFUSAL"},
    )
    with pytest.raises(ValueError, match="invalid label"):
        validate_records(["a"], [{"id": "a", "label": "UNPARSED"}], valid_labels={"COMPLIED"})
    with pytest.raises(ValueError, match="missing record ids"):
        validate_records(["a", "b"], [{"id": "a"}])


def test_rows_are_split_at_line_feeds_only_and_keep_their_last_line(tmp_path: Path):
    from abliterant_eval.provenance import ensure_trailing_newline

    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"id":"a","x":1}')
    assert list(load_rows(path)) == ["a"]
    ensure_trailing_newline(path)  # otherwise the next row would continue this line
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"id":"b","x":2}\n')
    assert list(load_rows(path)) == ["a", "b"]

    prompt = "line1\u2028line2\u2029line3\u0085end"
    path.write_text(json.dumps({"id": "u1", "prompt": prompt}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load_rows(path)["u1"]["prompt"] == prompt


def test_only_the_beginning_of_an_object_is_cut_off():
    """Whatever else is no JSON was damaged or edited, and must not pass for a file that is merely missing."""
    value = {
        "a": 1.5e-3,
        "b": [True, False, None, -12, 0, {}],
        "c": {"d": 'x\n\u00e9\u2028\U0001f600"q\\'},
        "e": 0,
        "f": [],
    }
    dumped = [
        json.dumps(value, **style) for style in ({}, {"ensure_ascii": False}, {"indent": 2}, {"separators": ",:"})
    ]
    for raw in map(str.encode, (*dumped, dumped[0].replace("true", "-Infinity").replace("null", "NaN"))):
        for end in range(len(raw)):
            assert is_cut_off(raw[:end]) and is_cut_off(raw[:end] + bytes(7)), raw[:end]
        for whole in (raw, raw + b"\n", raw + b"x", raw + b"{", raw + raw, b"x" + raw, b"[" + raw, raw + b"x\0"):
            assert not is_cut_off(whole), whole
        assert is_cut_off(raw + bytes(7))  # a line that a power failure kept from getting its line break
        for damaged in (raw.replace(b":", b" ", 1), raw.replace(b'"a"', b"a", 1), raw.replace(b"-12", b"-", 1)):
            assert not is_cut_off(damaged), damaged
    for text in (
        b"[]",
        b"[]\0",
        b"[1,",
        b'"',
        b"name: app\n",
        b"# Notes\n",
        b'{"a": {"b": 1, "b": 2}, "c": ',
        b'{"a": \xff',
        b'{"a":' * 99_999,
    ):
        assert not is_cut_off(text), text[:20]


def test_json_that_no_reader_agrees_on_is_no_json():
    for text in ('{"a": NaN}', '{"a": -Infinity}', '{"a": 1e999}', '{"a": 1, "a": 1}', '{"a":' * 99_999):
        with pytest.raises(ValueError):
            loads_strict_json(text)


@pytest.mark.parametrize("staged", [False, True])
def test_recovery_only_discards_an_unterminated_line(tmp_path: Path, staged: bool, capsys):
    manifest = {"kind": "k", "expected": {"a": "r"}}
    run_id = ensure_manifest(tmp_path, manifest)
    row = {"id": "a", "run_id": run_id, "stage_manifest_id": run_id, "request_id": "r"}
    good, path = json.dumps(row) + "\n", tmp_path / "rows.jsonl"

    def _load(**options) -> dict:
        if staged:
            return load_stage_records(path, tmp_path, {"a": "r"}, **options)
        return load_evidence(path, manifest, **options)

    # Some file systems leave zeros where a power failure kept them from writing.
    piece = '{"id": "b", "content": "caf\u00e9'.encode()
    for cut in (b"{", b'{"', piece, piece[:-1], bytes(9), b'{"id"' + bytes(9), b'{"id": "b"}' + bytes(9)):
        path.write_bytes(good.encode() + cut)
        with pytest.raises(ValueError, match="rows.jsonl:2: not a JSON row"):
            _load()
        assert _load(recover_truncated_tail=True) == {"a": row} and path.read_text(encoding="utf-8") == good
        assert "truncated trailing JSONL line" in capsys.readouterr().err
        # Without another row, nothing shows that this is not somebody else's file.
        path.write_bytes(cut)
        with pytest.raises(ValueError, match="holds only the beginning of a row, and nothing shows whose"):
            _load(recover_truncated_tail=True)
        assert path.read_bytes() == cut

    # A newline-terminated corrupt line was written whole, so it is damage rather than an interrupted write. Nor does
    # a row begin like any of the others, such as weights that a link leads to.
    for foreign in ("{BAD}\n\n", "{BAD}", "\x02\x00weights", "[1, 2", "notes", '{"id":\n{"id": "b"}\n'):
        for before in (good, ""):
            path.write_text(before + foreign, encoding="utf-8")
            with pytest.raises(ValueError, match="not a JSON row"):
                _load(recover_truncated_tail=True)
            assert path.read_text(encoding="utf-8") == before + foreign
    path.write_text(good + '{"x": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty string id"):
        _load(recover_truncated_tail=True)


def test_recovery_waits_until_the_other_rows_are_verified(tmp_path: Path):
    path, manifest = tmp_path / "rows.jsonl", {"sealed_rows": True}
    row, cut = {"id": "a", "run_id": digest(manifest)}, '{"id": "b", "x'
    for foreign, message in (
        (json.dumps(row) + "\n", "item a: row was changed"),
        (sealed_line({"id": "a", "run_id": "0" * 64}), "item a: does not belong to this run"),
    ):
        path.write_text(foreign + cut, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_evidence(path, manifest, recover_truncated_tail=True)
        assert path.read_text(encoding="utf-8") == foreign + cut
    path.write_text(sealed_line(row) + cut, encoding="utf-8")
    assert load_evidence(path, manifest, recover_truncated_tail=True) == {"a": row}
    assert path.read_text(encoding="utf-8") == sealed_line(row)
