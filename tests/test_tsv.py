"""Unit and CLI tests for `kaptor.tsv` writers, `KaptorTsv`, and `kaptor tsv`."""

import gzip
import io
import json
from pathlib import Path
from typing import Any

import pytest
from baclib.io.auto import BioIO
from baclib.io.fastq import FastqWriter
from baclib.io.tsv import TsvWriter
from baclib.seq.assembly import Assemblies
from baclib.seq.reads.models import Reads
from clio.color import Colors

from kaptor.assemble import LocusAssembler
from kaptor.cli import App
from kaptor.db.models import Databases
from kaptor.pipeline import KaptorPipeline
from kaptor.screen import ScreenHit
from kaptor.tsv import (
    AssembliesTsvWriter,
    DatabasesTsvWriter,
    KaptorTsv,
    LocusCallsTsvWriter,
    LocusComparisonsTsvWriter,
    ScreenHitsTsvWriter,
)
from kaptor.typing import GeneCall, GeneCalls, GeneState, LocusCall, LocusCalls, TypingProblem
from kaptor.viz.compare import LocusComparator, LocusComparisons
from tests.conftest import simulate_paired_reads


def _make_sample_calls() -> LocusCalls:
    gc1 = GeneCalls.concat(
        [
            GeneCall(b"KL1_01_galF", gene_cluster=b"galF", gene_position=1, state=GeneState.NORMAL).to_batch(),
            GeneCall(b"KL1_02_wzy", gene_cluster=b"wzy", gene_position=2, state=GeneState.NOVEL).to_batch(),
            GeneCall(b"KL1_03_wzx", gene_cluster=b"wzx", gene_position=3, state=GeneState.TRUNCATED).to_batch(),
            GeneCall(b"KL1_04_ugd", gene_cluster=b"ugd", gene_position=4, state=GeneState.PARTIAL).to_batch(),
            GeneCall(b"KL1_05_gnd", gene_cluster=b"gnd", gene_position=5, state=GeneState.MISSING).to_batch(),
        ]
    )
    c1 = LocusCall(
        b"S1",
        b"sim_a_k",
        b"KL1",
        db_version=b"1.2.0",
        db_taxon=1001,
        type_name=b"K1",
        typeable=False,
        problem=TypingProblem.FRAGMENTED
        | TypingProblem.MISSING_GENES
        | TypingProblem.NOVEL_GENES
        | TypingProblem.TRUNCATED_GENES,
        n_pieces=2,
        n_breakpoints=1,
        depth=24.5,
        rate=0.25,
        scheme_proportion=0.6,
        sample_proportion=0.4,
        assigned_reads=120.0,
        exclusive_reads=85.0,
        completeness=0.6,
        percent_coverage=82.5,
        percent_identity=91.0,
        expected_genes_found=3,
        expected_genes_total=5,
        gene_calls=gc1,
    ).to_batch()
    gc2 = GeneCalls.concat(
        [
            GeneCall(b"OL1_01", gene_position=1, state=GeneState.NORMAL).to_batch(),
            GeneCall(b"OL1_02", gene_position=2, state=GeneState.NORMAL).to_batch(),
        ]
    )
    c2 = LocusCall(
        b"S1",
        b"sim_a_o",
        b"OL101",
        db_version=b"1.0.0",
        db_taxon=1001,
        type_name=b"O1",
        typeable=True,
        problem=TypingProblem.NONE,
        n_pieces=1,
        n_breakpoints=0,
        depth=40.0,
        rate=0.5,
        scheme_proportion=1.0,
        sample_proportion=0.6,
        assigned_reads=200.0,
        exclusive_reads=200.0,
        completeness=1.0,
        percent_coverage=100.0,
        percent_identity=99.5,
        expected_genes_found=2,
        expected_genes_total=2,
        gene_calls=gc2,
    ).to_batch()
    return LocusCalls.concat([c1, c2])


def test_locus_calls_tsv_writer_schema_units_partition_and_slice() -> None:
    """Verify normalized `[0, 1]` metrics, closed gene-state counts, `NONE` flags, slicing, and empty header."""
    calls = _make_sample_calls()
    assert issubclass(LocusCallsTsvWriter, TsvWriter)

    lines = LocusCallsTsvWriter.to_bytes(calls, float_precision=3).decode("utf-8").splitlines()
    assert len(lines) == 3
    header = lines[0].split("\t")
    assert header == list(LocusCallsTsvWriter.COLUMNS)

    row1 = dict(zip(header, lines[1].split("\t"), strict=True))
    assert row1["sample"] == "S1" and row1["db"] == "sim_a_k" and row1["db_version"] == "1.2.0"
    assert row1["taxon"] == "1001" and row1["locus"] == "KL1" and row1["type"] == "K1"
    assert row1["typeable"] == "false"
    assert row1["coverage"] == "0.825" and row1["identity"] == "0.910"
    assert row1["completeness"] == "0.600" and row1["scheme_proportion"] == "0.600"
    assert int(row1["genes_found"]) + int(row1["partial_genes"]) + int(row1["missing_genes"]) == int(
        row1["genes_total"]
    )
    assert (row1["partial_genes"], row1["missing_genes"], row1["novel_genes"], row1["truncated_genes"]) == (
        "1",
        "1",
        "1",
        "1",
    )
    assert row1["flags"] == "FRAGMENTED|MISSING_GENES|NOVEL_GENES|TRUNCATED_GENES"

    row2 = dict(zip(header, lines[2].split("\t"), strict=True))
    assert row2["typeable"] == "true" and row2["flags"] == "NONE"
    assert row2["coverage"] == "1.000" and row2["identity"] == "0.995"
    assert (row2["partial_genes"], row2["missing_genes"], row2["novel_genes"], row2["truncated_genes"]) == (
        "0",
        "0",
        "0",
        "0",
    )

    sliced = LocusCallsTsvWriter.to_bytes(
        calls[1:2], columns=["sample", "locus", "genes_found", "missing_genes", "flags"]
    ).decode("utf-8")
    assert sliced.splitlines() == ["sample\tlocus\tgenes_found\tmissing_genes\tflags", "S1\tOL101\t2\t0\tNONE"]

    empty_lines = LocusCallsTsvWriter.to_bytes(LocusCalls.empty()).decode("utf-8").splitlines()
    assert empty_lines == ["\t".join(LocusCallsTsvWriter.COLUMNS)]


def test_screen_databases_assemblies_and_comparisons_tsv_writers(sim_panel: dict[str, Any]) -> None:
    """Exercise `ScreenHitsTsvWriter`, `DatabasesTsvWriter`, `AssembliesTsvWriter`, and `LocusComparisonsTsvWriter`."""
    dbs: Databases = sim_panel["dbs"]
    hit = ScreenHit(b"S1", b"sim_a_k", b"KL1", db_taxon=1001, type_name=b"K1", proportion=0.75, rate=0.12).to_batch()
    hit_lines = ScreenHitsTsvWriter.to_bytes(hit, float_precision=2).decode("utf-8").splitlines()
    assert hit_lines[0].split("\t") == list(ScreenHitsTsvWriter.COLUMNS)
    assert hit_lines[1].startswith("S1\tsim_a_k\t1001\tKL1\tK1\t0.75\t0.12")

    db_lines = DatabasesTsvWriter.to_bytes(dbs, table="databases", float_precision=3).decode("utf-8").splitlines()
    db_hdr = db_lines[0].split("\t")
    assert db_hdr[0] == "db" and len(db_lines) == 4
    db_row = dict(zip(db_hdr, db_lines[1].split("\t"), strict=True))
    assert db_row["db"] == "sim_a_k" and db_row["id_threshold"] == "0.825" and db_row["n_loci"] == "3"

    loci_lines = DatabasesTsvWriter.to_bytes(dbs, table="loci", float_precision=4).decode("utf-8").splitlines()
    assert loci_lines[0].split("\t") == ["db", "locus", "type", "length_bp", "n_genes", "n_seeds", "gc"]
    assert len(loci_lines) == 1 + len(dbs.active_loci)

    with pytest.raises(ValueError, match="Unsupported table"):
        DatabasesTsvWriter.to_bytes(dbs, table="invalid")

    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 35.0)], seed=401, sample="S_ASM")
    calls = KaptorPipeline(dbs=dbs).typer(reads, dbs)
    asm = LocusAssembler()(calls)
    assert len(asm) >= 1

    asm_loci = AssembliesTsvWriter.to_bytes(asm, table="loci").decode("utf-8").splitlines()
    assert asm_loci[0].split("\t")[:4] == ["sample", "db", "locus", "n_unitigs"]
    assert len(asm_loci) == 1 + len(asm)

    asm_unitigs = AssembliesTsvWriter.to_bytes(asm, table="unitigs").decode("utf-8").splitlines()
    assert asm_unitigs[0].split("\t")[:4] == ["sample", "db", "locus", "unitig"]
    assert len(asm_unitigs) == 1 + asm.total_nodes

    asm_links = AssembliesTsvWriter.to_bytes(asm, table="links").decode("utf-8").splitlines()
    assert asm_links[0].split("\t") == list(AssembliesTsvWriter.TABLES["links"])
    assert len(asm_links) == 1 + asm.total_edges

    empty_asm = AssembliesTsvWriter.to_bytes(Assemblies.empty(), table="loci").decode("utf-8").splitlines()
    assert empty_asm == ["\t".join(AssembliesTsvWriter.TABLES["loci"])]

    comp = LocusComparator(refs=("sim_a_k:KL1", "sim_a_k:KL2")).compare_sources((), dbs)
    assert KaptorTsv.writer_for(LocusComparisons) == (LocusComparisonsTsvWriter, ("tracks", "genes", "edges"), "tracks")
    t_lines = LocusComparisonsTsvWriter.to_bytes(comp, table="tracks").decode("utf-8").splitlines()
    g_lines = LocusComparisonsTsvWriter.to_bytes(comp, table="genes").decode("utf-8").splitlines()
    e_lines = LocusComparisonsTsvWriter.to_bytes(comp, table="edges").decode("utf-8").splitlines()
    assert (
        len(t_lines) == 1 + len(comp) and len(g_lines) == 1 + len(comp.gene_ids) and len(e_lines) == 1 + len(comp.edges)
    )


def test_kaptor_tsv_multi_archive_gz_errors_and_generic_fallback(tmp_path: Path) -> None:
    """Verify cohort concatenation under one header, mixed-type rejection, `.tsv.gz` output, and generic `Batch`."""
    c1 = LocusCall(b"S1", b"sim_a_k", b"KL1", type_name=b"K1", depth=30.0).to_batch()
    c2 = LocusCall(b"S2", b"sim_a_k", b"KL2", type_name=b"K2", depth=15.0).to_batch()
    p1, p2 = tmp_path / "s1.bacz", tmp_path / "s2.bacz"
    BioIO.write(p1, c1, fmt="bacz")
    BioIO.write(p2, c2, fmt="bacz")

    cohort_tsv = tmp_path / "cohort.tsv"
    summary = KaptorTsv.export([p1, p2], cohort_tsv, columns=["sample,db", "locus", "depth"], float_precision=1)
    assert summary["n_inputs"] == 2 and summary["batch_type"] == "LocusCalls" and summary["table"] == "calls"
    assert cohort_tsv.read_text(encoding="utf-8").splitlines() == [
        "sample\tdb\tlocus\tdepth",
        "S1\tsim_a_k\tKL1\t30.0",
        "S2\tsim_a_k\tKL2\t15.0",
    ]

    tsv_gz = tmp_path / "cohort.tsv.gz"
    KaptorTsv.export([p1, p2], tsv_gz, columns=["sample", "locus"])
    with gzip.open(tsv_gz, "rt", encoding="utf-8") as fh:
        assert fh.read().splitlines() == ["sample\tlocus", "S1\tKL1", "S2\tKL2"]

    bad_mix = tmp_path / "hits.bacz"
    BioIO.write(bad_mix, ScreenHit(b"S1", b"sim_a_k", b"KL1").to_batch(), fmt="bacz")
    out_never = tmp_path / "should_not_exist.tsv"
    with pytest.raises(ValueError, match="Mixed .bacz archive types"):
        KaptorTsv.export([p1, bad_mix], out_never)
    assert not out_never.exists()

    reads = Reads.from_parts([b"r1", b"r2"], [b"ACGTACGT", b"TGCATGCA"], [b"IIIIIIII", b"IIIIIIII"])
    reads_bacz = tmp_path / "reads.bacz"
    BioIO.write(reads_bacz, reads, fmt="bacz")
    buf = io.BytesIO()
    gen_summary = KaptorTsv.export(reads_bacz, buf)
    assert gen_summary["batch_type"] == "Reads" and gen_summary["table"] == "default"
    assert len(buf.getvalue().decode("utf-8").splitlines()) == 3


def test_cli_tsv_pipe_and_multi_file_cohort(
    sim_panel: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise `kaptor tsv` CLI on multi-file cohorts, `--no-header`, and `stdin -> stdout` piping."""
    store = tmp_path / "databases.bacz"
    BioIO.write(store, sim_panel["dbs"], fmt="bacz")

    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 35.0)], seed=402)
    fq1, fq2 = tmp_path / "iso1_R1.fastq.gz", tmp_path / "iso1_R2.fastq.gz"
    FastqWriter.to_paired_files(reads, fq1, fq2)

    calls_bacz = tmp_path / "iso1_calls.bacz"
    App.CLI(["type", str(fq1), str(fq2), "--store", str(store), "-o", str(calls_bacz)])

    out_tsv = tmp_path / "iso1.tsv"
    App.CLI(["tsv", str(calls_bacz), "-o", str(out_tsv), "-c", "sample,db,locus,type", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["result"]["batch_type"] == "LocusCalls"
    assert payload["result"]["table"] == "calls"
    rows = out_tsv.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "sample\tdb\tlocus\ttype"
    assert any("sim_a_k\tKL1\tK1" in row for row in rows[1:])

    # Pipe binary `.bacz` from stdin directly into `kaptor tsv --no-header`
    raw_bacz = calls_bacz.read_bytes()
    out_piped = tmp_path / "piped.tsv"

    class _FakeStdin:
        def __init__(self, data: bytes) -> None:
            self.buffer = io.BytesIO(data)

        def isatty(self) -> bool:
            return False

    monkeypatch.setattr("sys.stdin", _FakeStdin(raw_bacz))
    App.CLI(["tsv", "-", "-o", str(out_piped), "--no-header", "-c", "db,locus"])
    piped_lines = out_piped.read_text(encoding="utf-8").splitlines()
    assert len(piped_lines) >= 1 and "sim_a_k\tKL1" in piped_lines

    # Export `databases.bacz` via `-t loci`
    db_loci_tsv = tmp_path / "db_loci.tsv"
    App.CLI(["tsv", str(store), "-t", "loci", "-o", str(db_loci_tsv)])
    assert db_loci_tsv.read_text(encoding="utf-8").splitlines()[0] == "db\tlocus\ttype\tlength_bp\tn_genes\tn_seeds\tgc"

    # Interactive TTY stderr renders transient progress bar for multi-archive cohort export, not 1-file export
    class _TtyErr:
        def __init__(self) -> None:
            self.buffer = io.BytesIO()

        def isatty(self) -> bool:
            return True

        def flush(self) -> None:
            self.buffer.flush()

    monkeypatch.delenv("CLIO_AGENT", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    err_multi, err_single = _TtyErr(), _TtyErr()
    monkeypatch.setattr("sys.stderr", err_multi)
    App.CLI(["tsv", str(calls_bacz), str(calls_bacz), "-o", str(tmp_path / "cohort.tsv")])
    multi_err = Colors.strip_ansi(err_multi.buffer.getvalue().decode("utf-8"))
    assert "2/2 files" in multi_err and "✔ Exported LocusCalls.calls" in multi_err

    monkeypatch.setattr("sys.stderr", err_single)
    App.CLI(["tsv", str(calls_bacz), "-o", str(tmp_path / "one.tsv")])
    single_err = Colors.strip_ansi(err_single.buffer.getvalue().decode("utf-8"))
    assert "files" not in single_err and "✔ Exported LocusCalls.calls" in single_err
