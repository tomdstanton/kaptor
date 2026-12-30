"""End-to-end tests for `KaptorPipeline`, composable UNIX `.bacz` pipes, TTY guards, and `App.CLI`."""

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from baclib.io.auto import BioIO
from baclib.io.fastq import FastqWriter
from baclib.seq.assembly import Assemblies
from baclib.seq.models import Seqs
from baclib.seq.reads.models import ReadChemistry, Reads

from kaptor.assemble import LocusAssembler
from kaptor.cli import App
from kaptor.db.manager import DatabaseManager
from kaptor.events import StepEvent
from kaptor.pipeline import KaptorPipeline, ReadIngestor
from kaptor.screen import ScreenHits
from kaptor.typing import LocusCalls
from tests.conftest import simulate_paired_reads


class _FakeBinaryStdStream:
    """Minimal `sys.stdin`/`sys.stdout` stand-in exposing `.buffer` and configurable `isatty()`."""

    def __init__(self, initial: bytes = b"", *, tty: bool = False) -> None:
        self.buffer = io.BytesIO(initial)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty

    def write(self, text: str) -> int:
        return self.buffer.write(text.encode("utf-8"))

    def flush(self) -> None:
        self.buffer.flush()


def _run_cli_json(capsys: pytest.CaptureFixture[str], argv: list[str]) -> dict[str, Any]:
    App.CLI([*argv, "--json"])
    return json.loads(capsys.readouterr().out.strip())


def _run_piped(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    stdin_bytes: bytes = b"",
    *,
    stdin_tty: bool = False,
    stdout_tty: bool = False,
) -> bytes:
    fake_in = _FakeBinaryStdStream(stdin_bytes, tty=stdin_tty)
    fake_out = _FakeBinaryStdStream(b"", tty=stdout_tty)
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdin", fake_in)
        mp.setattr(sys, "stdout", fake_out)
        App.CLI(argv)
    return fake_out.buffer.getvalue()


def test_cli_info_agent_flags_and_tty_guards(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `info --json`, `--schema`, `--dry-run`, and `block_tty` guards on binary `.bacz` stdout."""
    info = _run_cli_json(capsys, ["info"])
    assert info["ok"] and info["result"]["name"] == "kaptor"

    with pytest.raises(SystemExit) as exc:
        App.CLI(["type", "--schema"])
    assert exc.value.code == 0
    type_schema = json.loads(capsys.readouterr().out)
    assert type_schema["title"] == "type"
    assert {"solver", "prior", "min_weight", "bic_prune"} <= set(type_schema["properties"])

    with pytest.raises(SystemExit) as asm_exc:
        App.CLI(["assemble", "--schema"])
    assert asm_exc.value.code == 0
    asm_props = json.loads(capsys.readouterr().out)["properties"]
    assert {
        "mode",
        "polisher_rounds",
        "no_collapse_bubbles",
        "k",
        "min_count",
        "min_base_qual",
        "max_tip_len",
        "max_bubble_depth_ratio",
        "mdbg_k",
        "mdbg_seeder_k",
    } <= set(asm_props)

    dry = _run_cli_json(capsys, ["type", "sample.fastq.gz", "-o", "calls.bacz", "--dry-run"])
    assert dry["ok"]

    # Refuses binary .bacz on live stdout TTY and bare stdin on live stdin TTY
    with pytest.raises(SystemExit) as tty_exc:
        _run_piped(monkeypatch, ["type", "sample.fastq.gz"], stdout_tty=True)
    assert tty_exc.value.code != 0

    with pytest.raises(SystemExit) as in_tty_exc:
        _run_piped(monkeypatch, ["type", "-o", "calls.bacz"], stdin_tty=True)
    assert in_tty_exc.value.code != 0


def test_cli_db_and_composable_bacz_pipe(
    sim_panel: dict[str, Any],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run full `kaptor db` lifecycle plus composable `screen | type | assemble` UNIX `.bacz` piping."""
    store = tmp_path / "databases.bacz"
    paths = sim_panel["paths"]

    add_res = _run_cli_json(
        capsys,
        ["db", "add", str(paths["sim_a_k"]), str(paths["sim_a_o"]), str(paths["sim_b_k"]), "--store", str(store)],
    )
    assert add_res["ok"] and set(add_res["result"]["installed"]) == {"sim_a_k", "sim_a_o", "sim_b_k"}

    ls_res = _run_cli_json(capsys, ["db", "list", "--installed", "--store", str(store)])
    assert len(ls_res["result"]) == 3

    info_res = _run_cli_json(capsys, ["db", "info", "sim_a_k", "--store", str(store)])
    assert len(info_res["result"]) == 1 and info_res["result"][0]["n_loci"] == 3

    # Paired R1 + R2 FASTQ.gz + single-file interleaved FASTQ.gz
    reads = simulate_paired_reads(
        [(sim_panel["seqs"]["sim_a_k:KL1"], 30.0), (sim_panel["seqs"]["sim_a_o:OL101"], 25.0)],
        seed=401,
    )
    r1, r2 = tmp_path / "iso_R1.fastq.gz", tmp_path / "iso_R2.fastq.gz"
    inter = tmp_path / "iso_interleaved.fastq.gz"
    FastqWriter.to_paired_files(reads, r1, r2)
    BioIO.write(inter, reads, fmt="fastq")

    # Positional `R1 R2` -> file .bacz across screen, type, and assemble
    scr_f, typ_f, asm_f = tmp_path / "s.bacz", tmp_path / "t.bacz", tmp_path / "a.bacz"
    r_scr = _run_cli_json(capsys, ["screen", str(r1), str(r2), "--store", str(store), "-o", str(scr_f)])
    assert r_scr["ok"] and r_scr["result"]["n_candidates"] >= 2
    r_typ = _run_cli_json(capsys, ["type", str(scr_f), "--store", str(store), "-o", str(typ_f)])
    assert r_typ["ok"] and r_typ["result"]["n_calls"] == 2
    assert all("flags" in c and "problems" not in c for c in r_typ["result"]["calls"])
    # `assemble` needs NO --store when fed saved `LocusCalls` `.bacz`
    r_asm = _run_cli_json(capsys, ["assemble", str(typ_f), "-o", str(asm_f)])
    assert r_asm["ok"] and r_asm["result"]["n_loci"] == 2

    # Composable UNIX pipe: raw gzipped interleaved FASTQ -> stdin -> screen -> type -> assemble -> stdout
    raw_inter = inter.read_bytes()
    b_scr = _run_piped(monkeypatch, ["screen", "--store", str(store)], stdin_bytes=raw_inter)
    b_typ = _run_piped(monkeypatch, ["type", "--store", str(store)], stdin_bytes=b_scr)
    b_asm = _run_piped(monkeypatch, ["assemble"], stdin_bytes=b_typ)

    assert len(BioIO.read(b_scr, ScreenHits)) >= 2
    piped_calls = BioIO.read(b_typ, LocusCalls)
    assert set(piped_calls.loci.tolist()) == {b"KL1", b"OL101"}
    piped_asm = BioIO.read(b_asm, Assemblies)
    assert len(piped_asm) == 2 and piped_asm.total_nodes > 0

    # Remove & reset
    rm_res = _run_cli_json(capsys, ["db", "rm", "sim_b_k", "--store", str(store)])
    assert rm_res["result"]["installed"] == ["sim_a_k", "sim_a_o"]
    rst_res = _run_cli_json(capsys, ["db", "reset", "--store", str(store)])
    assert rst_res["result"]["removed"] and not store.is_file()


def test_pipeline_bacz_reads_and_sample_inference(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Verify `KaptorPipeline.run_assemble` directly from `.bacz` `Reads`, `ReadIngestor`, and long-read stamping."""
    assert KaptorPipeline.infer_sample_name("ERR12345_R1_001.fastq.gz") == b"ERR12345"
    assert ReadIngestor.infer_sample_name("sample_graph.gfa.gz") == b"sample_graph"
    assert ReadIngestor.infer_sample_name("ont_run.fas") == b"ont_run"
    assert ReadIngestor.infer_sample_name((), fallback="ont_only.fastq.gz") == b"ont_only"
    assert KaptorPipeline.infer_sample_name("-") == b"stdin"

    with pytest.raises(ValueError, match="only be read once"):
        ReadIngestor.validate_single_stdin(["-"], "-")

    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 25.0)], seed=402)
    reads_bacz = tmp_path / "sampleX_1.bacz"
    BioIO.write(reads_bacz, reads, fmt="bacz")

    pipe = KaptorPipeline(dbs=sim_panel["dbs"])
    events: list[StepEvent] = []
    with StepEvent.listen(events.append):
        calls = pipe.run_type(reads_bacz)
    assert [ev.step for ev in events] == ["screen", "type"]
    assert events[0].to_dict()["step"] == "screen"
    assert len(calls) == 1 and calls[0].sample == b"sampleX" and calls[0].locus == b"KL1"
    asm = pipe.run_assemble(reads_bacz)
    assert len(asm) == 1 and LocusAssembler.parse_name(bytes(asm.names[0])) == (b"sampleX", b"sim_a_k", b"KL1")

    # Auto-stamp unpaired >=1,000 bp reads, infer HiFi vs ONT from quals, and preserve hybrid chemistry
    long_seq = sim_panel["seqs"]["sim_a_k:KL1"]
    untagged_long = Reads.from_seqs(Seqs.from_parts([b"lr1", b"lr2"], [long_seq, long_seq]))
    stamped = ReadIngestor.stamp_long_reads(untagged_long)
    assert bool(stamped.is_long_mask.all())
    assert stamped[0].info.chemistry is ReadChemistry.ONT
    hifi_q = (b"~}" * (len(long_seq) // 2 + 1))[: len(long_seq)]
    hifi_reads = Reads.from_parts([b"hifi1"], [long_seq], [hifi_q])
    stamped_hifi = ReadIngestor.stamp_long_reads(hifi_reads)
    assert stamped_hifi[0].info.chemistry is ReadChemistry.PACBIO_HIFI
    hybrid_raw = Reads.concat(
        [
            Reads.from_parts([b"sr1"], [long_seq[:150]], [b"I" * 150]),
            Reads.from_parts([b"lr_hifi"], [long_seq], [hifi_q], is_long=True),
        ]
    )
    hybrid_stamped = ReadIngestor.stamp_long_reads(hybrid_raw)
    assert hybrid_stamped[0].info.chemistry is ReadChemistry.ILLUMINA
    assert hybrid_stamped[1].info.chemistry is ReadChemistry.PACBIO_HIFI
    hybrid = Reads.concat([reads[:4], stamped])
    trimmed = ReadIngestor().trim_reads(hybrid)
    assert int(trimmed.is_long_mask.sum()) == 2


def test_cli_standalone_long_on_stdin_tty(
    sim_panel: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone `--long` works with zero positional args even when `stdin` is a live TTY."""
    store = tmp_path / "databases.bacz"
    DatabaseManager.add_specs([sim_panel["paths"]["sim_a_k"]], store_path=store)

    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    long_fa = tmp_path / "ont_iso.fasta"
    BioIO.write(long_fa, Seqs.from_parts([f"lr{i}".encode() for i in range(6)], [kl1] * 6), fmt="fasta")

    out_calls = tmp_path / "long_calls.bacz"
    _run_piped(
        monkeypatch,
        ["type", "--long", str(long_fa), "--store", str(store), "-o", str(out_calls)],
        stdin_tty=True,
    )
    calls = BioIO.read(out_calls, LocusCalls)
    assert len(calls) == 1 and calls[0].sample == b"ont_iso" and calls[0].locus == b"KL1"
    assert bool(calls.recruited_reads.is_long_mask.all())
