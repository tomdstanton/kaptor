"""Tests for targeted locus assembly (`LocusAssembler` -> standard `baclib` `Assemblies`)."""

from pathlib import Path
from typing import Any

import numpy as np
from baclib.io.auto import BioIO
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.align.score import SubstitutionMatrix
from baclib.seq.assembly import Assembler, Assemblies, WalkSpeller
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import Reads
from baclib.seq.reads.simulate import ReadSimulator

from kaptor.assemble import LocusAssembler
from kaptor.db.compiler import DatabaseCompiler
from kaptor.db.models import Databases
from kaptor.pipeline import ReadIngestor
from kaptor.typing import LocusTyper
from kaptor.viz.compare import LocusComparator, TrackGeneFlags, TrackGeneState
from tests.conftest import (
    assemble_locus,
    format_gbk_record,
    inject_insertion,
    make_dna,
    mutate_dna,
    simulate_paired_reads,
    write_gbk_toml,
)


def test_locus_assembler_reconstructs_graphs_walks_and_bacz_gfa(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Assemble multi-scheme `LocusCalls` into `Assemblies` and verify `.bacz`, GFA, `WalkSpeller`, and `Seqs` coercion."""
    dbs: Databases = sim_panel["dbs"]
    seqs = sim_panel["seqs"]
    reads = simulate_paired_reads(
        [(seqs["sim_a_k:KL1"], 35.0), (seqs["sim_a_o:OL101"], 30.0)],
        seed=601,
        sample="iso_asm",
    )
    calls = LocusTyper()(reads, dbs)
    asm = LocusAssembler()(calls)

    assert isinstance(asm, Assemblies)
    assert len(asm) == 2
    assert set(asm.names.tolist()) == {b"iso_asm:sim_a_k:KL1", b"iso_asm:sim_a_o:OL101"}
    parsed = [LocusAssembler.parse_name(bytes(nm)) for nm in asm.names.tolist()]
    assert all(p[0] == b"iso_asm" for p in parsed)
    assert {p[2] for p in parsed} == {b"KL1", b"OL101"}
    assert len(asm[0].contigs) >= 1 and len(asm[0].paths) >= 1

    # Verify slicing & concat preserve record names
    first_only = asm[0:1]
    assert len(first_only) == 1 and first_only.names.tolist() == [asm.names[0]]
    doubled = Assemblies.concat([asm, asm])
    assert len(doubled) == 4 and doubled.names.tolist() == asm.names.tolist() * 2
    assert doubled[1:3].names.tolist() == [asm.names[1], asm.names[0]]

    spelled = WalkSpeller()(asm)
    assert len(spelled) >= 2 and int(spelled.lengths.sum()) >= 4000

    # Lossless .bacz round-trip + BioIO Seqs coercion + standard GFA export
    asm_bacz = tmp_path / "assemblies.bacz"
    BioIO.write(asm_bacz, asm, fmt="bacz")
    reloaded = BioIO.read(asm_bacz, Assemblies)
    assert len(reloaded) == 2 and reloaded.names.tolist() == asm.names.tolist()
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

    calls = LocusTyper()(simulate_paired_reads([(ins_seq, 35.0)], seed=602, sample="is_asm"), dbs)
    asm = LocusAssembler(assembler=Assembler(k=21, min_count=2, min_base_qual=10, max_tip_len=42))(calls)
    assert len(asm) == 1 and LocusAssembler.parse_name(bytes(asm.names[0])) == (b"is_asm", b"sim_a_k", b"KL1")
    spelled = WalkSpeller()(asm)
    assert len(spelled) >= 1 and int(spelled.lengths.sum()) >= 2000


def test_locus_assembler_long_read_mdbg_dispatch(sim_panel: dict[str, Any]) -> None:
    """Noisy ONT long-read recruited calls (`ReadInfo.IS_LONG`) dispatch automatically to `SeederAssembler` (mDBG)."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    long_reads = ReadIngestor.stamp_sample(
        ReadSimulator(error_model=ErrorModel.ONT, coverage=25.0, read_length=2400, length_std=150.0, seed=701)(
            Seqs.from_parts([b"KL1"], [kl1])
        ),
        "ont_iso",
    )
    calls = LocusTyper()(long_reads, dbs)
    asm = LocusAssembler()(calls)
    assert len(asm) == 1 and bytes(asm.names[0]) == b"ont_iso:sim_a_k:KL1"
    assert asm.total_nodes >= 1 and len(asm.paths) >= 1
    spelled = WalkSpeller()(asm)
    assert len(spelled) >= 1 and int(spelled.lengths.sum()) >= 2000


def test_two_strain_shared_flank_mixture_assembles_clean_galf(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """1:1 mixture with a 3%-diverged + internal mosaic `galF` patch assembles each locus cleanly with `NORMAL` `galF`."""
    g = sim_panel["genes"]
    mut_galf = mutate_dna(g["galF_a"], 0.03, seed=801)
    mut_ugd = mutate_dna(g["ugd_a"], 0.03, seed=802)
    kl1, kl1_c = assemble_locus(
        [("galF", g["galF_a"]), ("wzy", g["wzy_1"]), ("wzx", g["wzx_1"]), ("ugd", g["ugd_a"])], 10
    )
    kl2, kl2_c = assemble_locus(
        [
            ("galF", mut_galf),
            ("wzy", sim_panel["seqs"]["sim_a_k:KL2"][672:1305]),
            ("wzx", sim_panel["seqs"]["sim_a_k:KL2"][1341:1974]),
            ("ugd", mut_ugd),
        ],
        20,
    )
    mosaic_galf = mut_galf[:198] + g["galF_a"][198:402] + mut_galf[402:]
    kl2_iso, _ = assemble_locus(
        [
            ("galF", mosaic_galf),
            ("wzy", sim_panel["seqs"]["sim_a_k:KL2"][672:1305]),
            ("wzx", sim_panel["seqs"]["sim_a_k:KL2"][1341:1974]),
            ("ugd", mut_ugd),
        ],
        20,
    )
    gbk, _ = write_gbk_toml(
        tmp_path,
        "mix_k",
        1001,
        [format_gbk_record("KL1", kl1, kl1_c, serotype="K1"), format_gbk_record("KL2", kl2, kl2_c, serotype="K2")],
        antigen="K",
    )
    dbs = DatabaseCompiler.from_genbank(gbk)
    fl1, fr1 = make_dna(300, seed=806), make_dna(300, seed=807)
    fl2, fr2 = make_dna(300, seed=808), make_dna(300, seed=809)
    reads = simulate_paired_reads([(fl1 + kl1 + fr1, 25.0), (fl2 + kl2_iso + fr2, 25.0)], seed=803, sample="mix_galf")
    calls = LocusTyper()(reads, dbs)
    assert set(calls.loci.tolist()) == {b"KL1", b"KL2"}

    asm = LocusAssembler()(calls)
    assert len(asm) == 2
    for i in range(len(asm)):
        assert len(WalkSpeller(walker=None)(asm[i : i + 1])) == 1

    comp = LocusComparator(auto_ref=False)(asm, dbs)
    for i in range(len(comp)):
        tr = comp[i]
        galf_idx = [j for j, cl in enumerate(tr.gene_clusters.tolist()) if bytes(cl) == b"galF"]
        assert len(galf_idx) == 1
        st = TrackGeneState(int(TrackGeneFlags.STATE.extract(int(tr.gene_flags[galf_idx[0]]))))
        assert st is TrackGeneState.NORMAL


def test_hybrid_long_first_short_polishing(sim_panel: dict[str, Any]) -> None:
    """Hybrid ONT + Illumina batch builds long-first and short-read `Polisher` improves nucleotide identity."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    short_r = simulate_paired_reads([(kl1, 25.0)], seed=804, sample="hyb_pol")
    long_r = ReadIngestor.stamp_sample(
        ReadSimulator(error_model=ErrorModel.ONT, coverage=18.0, read_length=2400, length_std=120.0, seed=805)(
            Seqs.from_parts([b"KL1"], [kl1])
        ),
        "hyb_pol",
    )
    hyb = Reads.concat([short_r, long_r])
    calls = LocusTyper()(hyb, dbs)
    asm_raw = LocusAssembler(polisher_rounds=0)(calls)
    asm_pol = LocusAssembler(polisher_rounds=2)(calls)
    assert len(asm_pol) == 1 and len(asm_raw) == 1

    aln = PairwiseAligner(matrix=SubstitutionMatrix.DNA, gap_open=4, gap_extend=2, emit_cigar=True, both_strands=True)
    ref_s = Seqs.from_parts([b"ref"], [kl1])
    raw_c = WalkSpeller()(asm_raw)
    pol_c = WalkSpeller()(asm_pol)
    raw_a = aln(raw_c[int(np.argmax(raw_c.lengths)) : int(np.argmax(raw_c.lengths)) + 1], ref_s)
    pol_a = aln(pol_c[int(np.argmax(pol_c.lengths)) : int(np.argmax(pol_c.lengths)) + 1], ref_s)
    raw_id = float(raw_a.matches[0]) / float(raw_a.matches[0] + raw_a.mismatches[0] + raw_a.gaps[0])
    pol_id = float(pol_a.matches[0]) / float(pol_a.matches[0] + pol_a.mismatches[0] + pol_a.gaps[0])
    assert pol_id >= raw_id and pol_id >= 0.995
