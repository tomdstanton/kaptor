"""Tests for targeted locus assembly (`LocusAssemblies` and `LocusAssembler`)."""

from pathlib import Path
from typing import Any

from baclib.io.auto import BioIO
from baclib.seq.assembly import Assembler
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.simulate import ReadSimulator

from kaptor.assemble import LocusAssembler, LocusAssemblies
from kaptor.db.models import Databases
from kaptor.typing import LocusTyper
from tests.conftest import inject_insertion, simulate_paired_reads


def test_locus_assembler_reconstructs_graphs_walks_and_bacz_gfa(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Assemble multi-scheme `LocusCalls` into `LocusAssemblies` and verify `.bacz`, GFA, and `Seqs` coercion."""
    dbs: Databases = sim_panel["dbs"]
    seqs = sim_panel["seqs"]
    reads = simulate_paired_reads(
        [(seqs["sim_a_k:KL1"], 35.0), (seqs["sim_a_o:OL101"], 30.0)],
        seed=601,
    )
    calls = LocusTyper()(reads, dbs, sample="iso_asm")
    asm = LocusAssembler()(calls)

    assert len(asm) == 2
    assert asm.samples.tolist() == [b"iso_asm", b"iso_asm"]
    assert set(asm.loci.tolist()) == {b"KL1", b"OL101"}
    assert asm[0].sample == b"iso_asm"
    assert asm[b"iso_asm_sim_a_k_KL1"].locus == b"KL1"
    assert len(asm[0].contigs) >= 1 and len(asm[0].paths) >= 1

    # Verify slicing & concat preserve `_record_fields` metadata
    first_only = asm[0:1]
    assert len(first_only) == 1 and first_only.loci.tolist() == [asm.loci[0]]
    doubled = LocusAssemblies.concat([asm, asm])
    assert len(doubled) == 4 and doubled.loci.tolist() == asm.loci.tolist() * 2
    assert doubled[1:3].loci.tolist() == [asm.loci[1], asm.loci[0]]

    spelled = asm.spelled_contigs(reads=calls.recruited_reads, polisher_rounds=1)
    assert len(spelled) >= 2
    assert int(spelled.lengths.sum()) >= 4000

    # Lossless .bacz round-trip + BioIO Seqs coercion + standard GFA export
    asm_bacz = tmp_path / "assemblies.bacz"
    BioIO.write(asm_bacz, asm, fmt="bacz")
    reloaded = BioIO.read(asm_bacz, LocusAssemblies)
    assert len(reloaded) == 2
    assert reloaded.loci.tolist() == asm.loci.tolist()
    assert reloaded.total_nodes == asm.total_nodes and len(reloaded.paths) == len(asm.paths)

    coerced_seqs = BioIO.read(asm_bacz, Seqs)
    assert len(coerced_seqs) == asm.total_nodes

    gfa_path = tmp_path / "assemblies.gfa"
    BioIO.write(gfa_path, asm, fmt="gfa")
    assert gfa_path.is_file() and b"S\t" in gfa_path.read_bytes()


def test_locus_assembler_recovers_is_insertion_locus(sim_panel: dict[str, Any]) -> None:
    """Template+mate recruitment onto `LocusCalls` enables cDBG assembly across a 400 bp exogenous insertion."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    _, wzy_start, wzy_end = sim_panel["coords"]["sim_a_k:KL1"][1]
    ins_seq = inject_insertion(kl1, (wzy_start + wzy_end) // 2, ins_len=400, seed=777)

    calls = LocusTyper()(simulate_paired_reads([(ins_seq, 35.0)], seed=602), dbs, sample="is_asm")
    asm = LocusAssembler(assembler=Assembler(k=21, min_count=2, min_base_qual=10, max_tip_len=42))(calls)
    assert len(asm) == 1 and asm[0].locus == b"KL1"
    spelled = asm.spelled_contigs()
    assert len(spelled) >= 1 and int(spelled.lengths.sum()) >= 2000


def test_locus_assembler_long_read_mdbg_dispatch(sim_panel: dict[str, Any]) -> None:
    """Noisy ONT long-read recruited calls (`ReadInfo.IS_LONG`) dispatch automatically to `SeederAssembler` (mDBG)."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    long_reads = ReadSimulator(error_model=ErrorModel.ONT, coverage=25.0, read_length=2400, length_std=150.0, seed=701)(
        Seqs.from_parts([b"KL1"], [kl1])
    )
    calls = LocusTyper()(long_reads, dbs, sample="ont_iso")
    asm = LocusAssembler()(calls)
    assert len(asm) == 1 and asm[b"ont_iso_sim_a_k_KL1"].locus == b"KL1"
    assert asm.total_nodes >= 1 and len(asm.paths) >= 1
    spelled = asm.spelled_contigs()
    assert len(spelled) >= 1 and int(spelled.lengths.max()) >= 2000
