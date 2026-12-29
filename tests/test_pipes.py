r"""Regression tests for large `.bacz` OS pipe draining, CLI `-V` alignment/color, active timing, and SIGPIPE."""

import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.io.auto import BioIO
from baclib.io.codec import BaczCodec
from baclib.seq.models import Seqs
from clio.color import Colors

from kaptor.cli import App, _CliShared
from kaptor.db.manager import DatabaseManager
from kaptor.events import StepEvent
from kaptor.pipeline import ReadIngestor
from kaptor.tsv import KaptorTsv
from tests.conftest import simulate_paired_reads


class _FakeStd:
    r"""Minimal stream stand-in exposing `.buffer` and configurable `isatty()`."""

    def __init__(self, initial: bytes = b"", *, tty: bool = False) -> None:
        self.buffer: Any = io.BytesIO(initial)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty

    def write(self, text: str) -> int:
        return self.buffer.write(text.encode("utf-8"))

    def flush(self) -> None:
        self.buffer.flush()


class _SlowReadBuffer:
    r"""Binary stream simulating an upstream pipe stalling before yielding payload bytes."""

    def __init__(self, data: bytes, delay_s: float) -> None:
        self._buf = io.BytesIO(data)
        self._delay_s = delay_s
        self._delayed = False

    def read(self, size: int = -1) -> bytes:
        if not self._delayed:
            self._delayed = True
            time.sleep(self._delay_s)
        return self._buf.read(size)


class _FdStdin:
    r"""Wrapper around an `os.fdopen` binary pipe read descriptor for `sys.stdin` monkeypatching."""

    def __init__(self, fd: int) -> None:
        self.buffer = os.fdopen(fd, "rb")

    def isatty(self) -> bool:
        return False


class _FailWriteStd:
    r"""Writable stdout stand-in raising `BrokenPipeError` to verify POSIX SIGPIPE exit code 141."""

    def __init__(self) -> None:
        self.buffer = self

    def isatty(self) -> bool:
        return False

    def write(self, _data: Any) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        pass


def _stream_over_os_pipe(
    payload: bytes,
    monkeypatch: pytest.MonkeyPatch,
    reader_fn: Any,
    *,
    via_stdin: bool = True,
) -> tuple[Any, list[BaseException]]:
    r_fd, w_fd = os.pipe()
    errors: list[BaseException] = []

    def _writer() -> None:
        mv = memoryview(payload)
        sent = 0
        try:
            while sent < len(mv):
                sent += os.write(w_fd, mv[sent : sent + 65_536])
        except BaseException as exc:
            errors.append(exc)
        finally:
            os.close(w_fd)

    t = threading.Thread(target=_writer, daemon=True)
    t.start()
    if via_stdin:
        fake_in = _FdStdin(r_fd)
        monkeypatch.setattr(sys, "stdin", fake_in)
        try:
            res = reader_fn()
        finally:
            fake_in.buffer.close()
            t.join(timeout=10.0)
    else:
        fh = os.fdopen(r_fd, "rb")
        try:
            res = reader_fn(fh)
        finally:
            fh.close()
            t.join(timeout=10.0)
    assert not t.is_alive(), "Pipe writer thread stalled"
    return res, errors


def test_large_seek_table_os_pipe_drains_without_broken_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify >64 KiB RFC 8878 seek tables drain cleanly over OS pipes across stdin, ingest, TSV, and raw handles."""
    seqs = Seqs.from_parts([f"s{i}".encode("ascii") for i in range(100)], [b"ACGT" * 25_000] * 100)
    payload = BaczCodec.encode_bytes(seqs, compress=True, frame_size=1024)

    def _iter_all() -> list[int]:
        with ReadIngestor.open_bacz_reader("-") as rdr:
            return [len(rg) for rg in rdr.iter_batches()]

    counts, errs1 = _stream_over_os_pipe(payload, monkeypatch, _iter_all)
    assert errs1 == [] and sum(counts) == len(seqs)

    loaded_pair, errs2 = _stream_over_os_pipe(
        payload,
        monkeypatch,
        lambda: ReadIngestor().ingest_single_or_bacz("-", get_bloom_and_seeder=lambda: (None, None)),
    )
    assert errs2 == [] and loaded_pair[0] == seqs and loaded_pair[1] is None

    def _tsv_export() -> bytes:
        buf = io.BytesIO()
        KaptorTsv.export("-", buf, columns=["ids"])
        return buf.getvalue()

    tsv_out, errs3 = _stream_over_os_pipe(payload, monkeypatch, _tsv_export)
    assert errs3 == [] and len(tsv_out.splitlines()) == 101

    def _raw_handle_load(fh: Any) -> int:
        with ReadIngestor.open_bacz_reader(fh) as rdr:
            return len(rdr.load())

    n_raw, errs4 = _stream_over_os_pipe(payload, monkeypatch, _raw_handle_load, via_stdin=False)
    assert errs4 == [] and n_raw == len(seqs)

    # Early exit (`limit=1`) does not stall draining the rest of the stream
    def _early_limit() -> int:
        with ReadIngestor.open_bacz_reader("-") as rdr:
            return len(rdr.load(limit=1))

    n_early, _ = _stream_over_os_pipe(payload, monkeypatch, _early_limit)
    assert n_early == 1


def test_step_alignment_commas_tty_stderr_color_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify aligned columns, comma ints (incl. NumPy), untouched bools, TTY color, NO_COLOR, TERM=dumb, and agent mode."""
    err_tty = _FakeStd(tty=True)
    monkeypatch.setattr(sys, "stderr", err_tty)
    monkeypatch.setattr(Colors, "ENABLED", False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("CLIO_AGENT", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    cli = App.CLI
    prev_v = cli.verbose
    cli.verbose = True
    try:
        _CliShared.emit_step(cli, StepEvent("sieve", 0.002, {"reads": np.int64(10321), "ok": True}), prefix="screen")
        _CliShared.emit_step(cli, StepEvent("screen", 3.198, {"candidates": 1240}), prefix="screen")
        _CliShared.emit_step(cli, StepEvent("type", 182.5731, {"recruited": 952748517}), prefix="type")
    finally:
        cli.verbose = prev_v

    raw = err_tty.buffer.getvalue().decode("utf-8")
    assert "\033[36m" in raw and "\r\033[2K" not in raw
    lines = [Colors.strip_ansi(ln) for ln in raw.splitlines()]
    assert len(lines) == 3 and len({ln.index("(") for ln in lines}) == 1
    assert "2.0 ms" in lines[0] and "reads=10,321, ok=True" in lines[0]
    assert "3.20 s" in lines[1] and "candidates=1,240" in lines[1]
    assert "182.57 s" in lines[2] and "recruited=952,748,517" in lines[2]

    for env_key, env_val in (("NO_COLOR", "1"), ("TERM", "dumb"), ("CLIO_AGENT", "1")):
        err_plain = _FakeStd(tty=True)
        monkeypatch.setattr(sys, "stderr", err_plain)
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("CLIO_AGENT", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setenv(env_key, env_val)
        cli.verbose = True
        try:
            _CliShared.emit_step(cli, StepEvent("type", 0.5, {"calls": 1000}), prefix="type")
        finally:
            cli.verbose = prev_v
        assert "\033[36m" not in err_plain.buffer.getvalue().decode("utf-8")


def test_piped_verbose_spinner_suppression_active_timing_and_sigpipe(
    sim_panel: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify piped -V spinner suppression, interactive spinner clearing, active stdin timing, and SIGPIPE exit 141."""
    store = tmp_path / "databases.bacz"
    DatabaseManager.add_specs([sim_panel["paths"]["sim_a_k"]], store_path=store)
    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 30.0)], seed=501)
    inter = tmp_path / "iso.fastq.gz"
    BioIO.write(inter, reads, fmt="fastq")

    monkeypatch.setattr(Colors, "ENABLED", False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("CLIO_AGENT", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    # 1. Piped screen -V (stdout piped) suppresses spinner, prefixes steps, and displays `stdout`
    out_scr, err_scr = _FakeStd(tty=False), _FakeStd(tty=True)
    monkeypatch.setattr(sys, "stdout", out_scr)
    monkeypatch.setattr(sys, "stderr", err_scr)
    App.CLI(["screen", str(inter), "--store", str(store), "-V"])
    scr_bytes = out_scr.buffer.getvalue()
    scr_log = err_scr.buffer.getvalue()
    scr_plain = Colors.strip_ansi(scr_log.decode("utf-8"))
    assert b"\033[?25l" not in scr_log and "\033[36m" in scr_log.decode("utf-8")
    assert "screen · sieve" in scr_plain and "screen · screen" in scr_plain and "Archive    : stdout (" in scr_plain

    # 2. Piped type -V -o <file> (stdin piped, stdout TTY) MUST still suppress spinner
    calls_out = tmp_path / "calls.bacz"
    in_typ, out_typ, err_typ = _FakeStd(scr_bytes, tty=False), _FakeStd(tty=True), _FakeStd(tty=True)
    monkeypatch.setattr(sys, "stdin", in_typ)
    monkeypatch.setattr(sys, "stdout", out_typ)
    monkeypatch.setattr(sys, "stderr", err_typ)
    App.CLI(["type", "--store", str(store), "-V", "-o", str(calls_out)])
    typ_log = err_typ.buffer.getvalue()
    assert b"\033[?25l" not in typ_log and "type · type" in Colors.strip_ansi(typ_log.decode("utf-8"))

    # 3. Piped tsv -V -o <file> (stdin piped) suppresses spinner and excludes stdin stall time
    tsv_out = tmp_path / "calls.tsv"
    slow_in = _FakeStd(tty=False)
    slow_in.buffer = _SlowReadBuffer(calls_out.read_bytes(), delay_s=0.06)
    err_tsv = _FakeStd(tty=True)
    monkeypatch.setattr(sys, "stdin", slow_in)
    monkeypatch.setattr(sys, "stderr", err_tsv)
    t0 = time.perf_counter()
    App.CLI(["tsv", "-V", "-o", str(tsv_out)])
    wall = time.perf_counter() - t0
    assert b"\033[?25l" not in err_tsv.buffer.getvalue()
    assert wall >= 0.055 and ReadIngestor.active_elapsed_s(t0) < wall - 0.04

    # 4. Unpiped interactive TTY stderr: `-V` clears spinner silently above box; non-`-V` persists past-tense `✔`
    err_live = _FakeStd(tty=True)
    monkeypatch.setattr(sys, "stdin", _FakeStd(tty=True))
    monkeypatch.setattr(sys, "stdout", _FakeStd(tty=True))
    monkeypatch.setattr(sys, "stderr", err_live)
    App.CLI(["type", str(inter), "--store", str(store), "-V", "-o", str(tmp_path / "live.bacz")])
    live_log = err_live.buffer.getvalue()
    live_plain = Colors.strip_ansi(live_log.decode("utf-8"))
    assert b"\r\033[2K" in live_log and "type · sieve" not in live_plain and "sieve" in live_plain
    assert "✔" not in live_plain and "kaptor type" in live_plain

    err_nonv = _FakeStd(tty=True)
    monkeypatch.setattr(sys, "stderr", err_nonv)
    App.CLI(["type", str(inter), "--store", str(store), "-o", str(tmp_path / "nonv.bacz")])
    nonv_plain = Colors.strip_ansi(err_nonv.buffer.getvalue().decode("utf-8"))
    assert "✔ Typed 1 call(s)" in nonv_plain and "✔ saving · writing" not in nonv_plain

    # 4b. Interactive `db add` renders transient `databases` progress bar and finishes with `✔ Added`
    err_db = _FakeStd(tty=True)
    monkeypatch.setattr(sys, "stderr", err_db)
    App.CLI(
        [
            "db",
            "add",
            str(sim_panel["paths"]["sim_a_k"]),
            str(sim_panel["paths"]["sim_a_o"]),
            "--store",
            str(tmp_path / "p.bacz"),
        ]
    )
    db_plain = Colors.strip_ansi(err_db.buffer.getvalue().decode("utf-8"))
    assert "2/2 db" in db_plain and "✔ Added 2 database(s)" in db_plain

    # 5. Non-TTY stderr emits plain step lines without ANSI or cursor escapes
    err_plain = _FakeStd(tty=False)
    monkeypatch.setattr(sys, "stderr", err_plain)
    App.CLI(["type", str(inter), "--store", str(store), "-V", "-o", str(tmp_path / "plain.bacz")])
    plain_log = err_plain.buffer.getvalue()
    assert b"\r\033[2K" not in plain_log and b"\033[" not in plain_log and b"sieve" in plain_log

    # 6. Genuine BrokenPipeError on stdout exits with POSIX SIGPIPE code 141 via pyclio
    monkeypatch.setattr(sys, "stdout", _FailWriteStd())
    with pytest.raises(SystemExit) as sig_exc:
        App.CLI(["tsv", str(calls_out)])
    assert sig_exc.value.code == 141


def test_real_subprocess_unix_pipe_matches_disk_pipeline(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Verify multi-process `kaptor screen | kaptor type | kaptor assemble | kaptor tsv` matches on-disk TSV."""
    store = tmp_path / "databases.bacz"
    DatabaseManager.add_specs([sim_panel["paths"]["sim_a_k"]], store_path=store)
    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 30.0)], seed=502)
    inter = tmp_path / "pipe_reads.fastq.gz"
    BioIO.write(inter, reads, fmt="fastq")

    ref_asm, ref_tsv = tmp_path / "ref_asm.bacz", tmp_path / "ref.tsv"
    App.CLI(["assemble", str(inter), "--store", str(store), "-o", str(ref_asm)])
    App.CLI(["tsv", str(ref_asm), "-o", str(ref_tsv)])

    py = sys.executable
    with inter.open("rb") as fq_in:
        p1 = subprocess.Popen(
            [py, "-m", "kaptor.cli", "screen", "--store", str(store), "-s", "pipe_reads"],
            stdin=fq_in,
            stdout=subprocess.PIPE,
        )
        p2 = subprocess.Popen(
            [py, "-m", "kaptor.cli", "type", "--store", str(store)], stdin=p1.stdout, stdout=subprocess.PIPE
        )
        p3 = subprocess.Popen([py, "-m", "kaptor.cli", "assemble"], stdin=p2.stdout, stdout=subprocess.PIPE)
        p4 = subprocess.Popen([py, "-m", "kaptor.cli", "tsv"], stdin=p3.stdout, stdout=subprocess.PIPE)
        for proc in (p1, p2, p3):
            assert proc.stdout is not None
            proc.stdout.close()
        out, _ = p4.communicate(timeout=60)
        for proc in (p1, p2, p3, p4):
            assert proc.wait(timeout=30) == 0
    assert out == ref_tsv.read_bytes()
