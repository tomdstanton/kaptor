"""Tests for read-based locus typing, mixture deconvolution, gene QC, and read collection."""

from typing import Any

import pytest
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.simulate import ReadSimulator

from kaptor.db.models import Databases
from kaptor.pipeline import KaptorPipeline, ReadIngestor
from kaptor.screen import ReadScreener
from kaptor.typing import GeneState, LocusTyper, TypingProblem
from tests.conftest import (
    assemble_locus,
    diverge_orf,
    inject_frameshift,
    inject_insertion,
    inject_stop,
    make_dna,
    simulate_paired_reads,
)


def _calls_by_key(calls: Any) -> dict[tuple[bytes, bytes], Any]:
    return {(bytes(calls[i].db_keyword), bytes(calls[i].locus)): calls[i] for i in range(len(calls))}


def test_pure_single_isolate_and_screen_tool_composition(sim_panel: dict[str, Any]) -> None:
    """Single-isolate `KL1 + OL101` + background yields exact calls, zero `sim_b_k` hits, and `|` composition parity."""
    dbs: Databases = sim_panel["dbs"]
    seqs = sim_panel["seqs"]
    reads = simulate_paired_reads(
        [
            (seqs["sim_a_k:KL1"], 30.0),
            (seqs["sim_a_o:OL101"], 30.0),
            (make_dna(15_000, seed=901), 15.0),
        ],
        seed=301,
        sample="iso_01",
    )
    typer = LocusTyper()
    calls = typer(reads, dbs)
    by_key = _calls_by_key(calls)
    assert set(by_key.keys()) == {(b"sim_a_k", b"KL1"), (b"sim_a_o", b"OL101")}

    k_call = by_key[(b"sim_a_k", b"KL1")]
    assert k_call.sample == b"iso_01" and k_call.typeable and k_call.type_name == b"K1"
    assert k_call.problem == TypingProblem.NONE
    assert k_call.completeness == pytest.approx(1.0)
    assert k_call.scheme_proportion == pytest.approx(1.0, abs=1e-3)
    assert k_call.sample_proportion == pytest.approx(1.0, abs=1e-3)
    assert k_call.percent_identity >= 99.0
    assert len(k_call.recruited_reads) > 0 and k_call.recruited_reads.n_pairs > 0

    # Slice safety: calls[1:2] preserves exact recruited reads via locus_index lookup
    sliced = calls[1:2]
    assert len(sliced[0].recruited_reads) == len(calls[1].recruited_reads)

    # Unified `Tool[tuple[Reads | ScreenHits, Databases], LocusCalls]` + `BoundTool` `|` pipeline composition
    scr = ReadScreener()(reads, dbs)
    from_scr = typer(scr, dbs)
    assert from_scr.loci.tolist() == calls.loci.tolist()
    narrow = typer.bind_targets(dbs.select("sim_a_o"))(scr)
    assert narrow.loci.tolist() == [b"OL101"]
    chained_asm = KaptorPipeline(dbs=dbs).compose()(reads)
    assert len(chained_asm) == 2 and set(chained_asm.names.tolist()) == {b"iso_01:sim_a_k:KL1", b"iso_01:sim_a_o:OL101"}


def test_mixed_serotypes_deconvolve_and_prune_mosaic_ghost(sim_panel: dict[str, Any]) -> None:
    """75% `KL1` + 25% `KL2` recovers both proportions accurately and prunes mosaic `KL_1_2` via BIC."""
    dbs: Databases = sim_panel["dbs"]
    seqs = sim_panel["seqs"]
    reads = simulate_paired_reads(
        [(seqs["sim_a_k:KL1"], 45.0), (seqs["sim_a_k:KL2"], 15.0)],
        seed=302,
        sample="mix_serotype",
    )
    calls = LocusTyper()(reads, dbs)
    by_key = _calls_by_key(calls)
    assert (b"sim_a_k", b"KL1") in by_key and (b"sim_a_k", b"KL2") in by_key
    assert (b"sim_a_k", b"KL_1_2") not in by_key

    c1, c2 = by_key[(b"sim_a_k", b"KL1")], by_key[(b"sim_a_k", b"KL2")]
    assert c1.typeable and c2.typeable
    assert c1.scheme_proportion == pytest.approx(0.75, abs=0.08)
    assert c2.scheme_proportion == pytest.approx(0.25, abs=0.08)


def test_mixed_taxa_colliding_locus_names_and_taxon_proportions(sim_panel: dict[str, Any]) -> None:
    """70% taxon 1001 (`KL1` + `OL101`) + 30% taxon 2002 (`KL1`) disambiguates colliding names without double counting."""
    dbs: Databases = sim_panel["dbs"]
    seqs = sim_panel["seqs"]
    reads = simulate_paired_reads(
        [
            (seqs["sim_a_k:KL1"], 42.0),
            (seqs["sim_a_o:OL101"], 42.0),
            (seqs["sim_b_k:KL1"], 18.0),
        ],
        seed=303,
        sample="mix_taxa",
    )
    calls = LocusTyper()(reads, dbs)
    by_key = _calls_by_key(calls)
    assert set(by_key.keys()) == {(b"sim_a_k", b"KL1"), (b"sim_a_o", b"OL101"), (b"sim_b_k", b"KL1")}

    ca_k, cb_k = by_key[(b"sim_a_k", b"KL1")], by_key[(b"sim_b_k", b"KL1")]
    assert ca_k.type_name == b"K1" and cb_k.type_name == b"B_K1"
    assert ca_k.sample_proportion == pytest.approx(0.70, abs=0.08)
    assert cb_k.sample_proportion == pytest.approx(0.30, abs=0.08)


def test_premature_stop_and_frameshift_flag_truncated(sim_panel: dict[str, Any]) -> None:
    """Early stop codon or frameshift inside `wzy` flags `GeneState.TRUNCATED` and `TRUNCATED_GENES`."""
    dbs: Databases = sim_panel["dbs"]
    g = sim_panel["genes"]

    stop_wzy = inject_stop(g["wzy_1"], 60)
    stop_seq, _ = assemble_locus(
        [("galF", g["galF_a"]), ("wzy", stop_wzy), ("wzx", g["wzx_1"]), ("ugd", g["ugd_a"])], 10
    )
    c_stop = _calls_by_key(LocusTyper()(simulate_paired_reads([(stop_seq, 35.0)], seed=304), dbs))[(b"sim_a_k", b"KL1")]
    assert c_stop.problem & TypingProblem.TRUNCATED_GENES
    assert c_stop.gene_calls[1].state == GeneState.TRUNCATED

    fs_wzy = inject_frameshift(g["wzy_1"], 180)
    fs_seq, _ = assemble_locus([("galF", g["galF_a"]), ("wzy", fs_wzy), ("wzx", g["wzx_1"]), ("ugd", g["ugd_a"])], 10)
    c_fs = _calls_by_key(LocusTyper()(simulate_paired_reads([(fs_seq, 35.0)], seed=305), dbs))[(b"sim_a_k", b"KL1")]
    assert c_fs.problem & TypingProblem.TRUNCATED_GENES
    assert c_fs.gene_calls[1].state == GeneState.TRUNCATED


def test_diverged_gene_flags_novel_and_untypeable(sim_panel: dict[str, Any]) -> None:
    """A 25%-diverged gene drops below `id_threshold=82.5`, flagging `NOVEL_GENES` and `typeable=False`."""
    dbs: Databases = sim_panel["dbs"]
    g = sim_panel["genes"]
    div_wzy = diverge_orf(g["wzy_1"], 0.25, seed=888)
    div_seq, _ = assemble_locus([("galF", g["galF_a"]), ("wzy", div_wzy), ("wzx", g["wzx_1"]), ("ugd", g["ugd_a"])], 10)
    reads = simulate_paired_reads([(div_seq, 35.0)], seed=306)

    c = _calls_by_key(LocusTyper()(reads, dbs))[(b"sim_a_k", b"KL1")]
    assert c.problem & TypingProblem.NOVEL_GENES
    assert c.gene_calls[1].state == GeneState.NOVEL and c.gene_calls[1].protein_identity < 82.5
    assert not c.typeable

    relaxed = LocusTyper(allow_below_threshold=True)(reads, dbs)
    assert _calls_by_key(relaxed)[(b"sim_a_k", b"KL1")].typeable


def test_insertion_breakpoint_detection(sim_panel: dict[str, Any]) -> None:
    """An exogenous 400 bp insertion triggers `BREAKPOINTS` and recruits reads spanning the boundary."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    _, wzy_start, wzy_end = sim_panel["coords"]["sim_a_k:KL1"][1]
    ins_seq = inject_insertion(kl1, (wzy_start + wzy_end) // 2, ins_len=400, seed=777)

    calls = LocusTyper()(simulate_paired_reads([(ins_seq, 35.0)], seed=307, sample="is_mut"), dbs)
    c = _calls_by_key(calls)[(b"sim_a_k", b"KL1")]
    assert c.n_breakpoints >= 1 and (c.problem & TypingProblem.BREAKPOINTS)
    assert len(c.recruited_reads) > 0


def test_flanking_noise_rejected_vs_partial_untypeable_retained(sim_panel: dict[str, Any]) -> None:
    """Single flanking-gene hits are suppressed while genuine linked core-gene partial loci remain `Untypeable`."""
    dbs: Databases = sim_panel["dbs"]
    g = sim_panel["genes"]

    assert len(LocusTyper()(simulate_paired_reads([(g["galF_b"], 25.0)], seed=308), dbs)) == 0

    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    _, wzy_start, _ = sim_panel["coords"]["sim_a_k:KL1"][1]
    _, _, wzx_end = sim_panel["coords"]["sim_a_k:KL1"][2]
    partial_reads = simulate_paired_reads([(kl1[wzy_start:wzx_end], 30.0)], seed=309)
    calls = LocusTyper(min_completeness=0.75)(partial_reads, dbs)
    c = _calls_by_key(calls)[(b"sim_a_k", b"KL1")]
    assert not c.typeable and (c.problem & TypingProblem.MISSING_GENES)


def test_ont_homopolymer_stutter_vs_true_frameshift(sim_panel: dict[str, Any]) -> None:
    """Empirical `ErrorModel` tolerates ONT homopolymer noise on intact loci while still flagging true frameshifts."""
    dbs: Databases = sim_panel["dbs"]
    g = sim_panel["genes"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    ont_sim = ReadSimulator(error_model=ErrorModel.ONT, coverage=35.0, read_length=2400, length_std=150.0, seed=310)

    intact_reads = ReadIngestor.stamp_sample(ont_sim(Seqs.from_parts([b"KL1"], [kl1])), "ont_ok")
    c_ok = _calls_by_key(LocusTyper()(intact_reads, dbs))[(b"sim_a_k", b"KL1")]
    assert c_ok.typeable and not (c_ok.problem & TypingProblem.TRUNCATED_GENES)

    fs_wzy = inject_frameshift(g["wzy_1"], 180)
    fs_seq, _ = assemble_locus([("galF", g["galF_a"]), ("wzy", fs_wzy), ("wzx", g["wzx_1"]), ("ugd", g["ugd_a"])], 10)
    fs_reads = ReadIngestor.stamp_sample(ont_sim(Seqs.from_parts([b"KL1_fs"], [fs_seq])), "ont_fs")
    c_fs = _calls_by_key(LocusTyper()(fs_reads, dbs))[(b"sim_a_k", b"KL1")]
    assert c_fs.problem & TypingProblem.TRUNCATED_GENES
    assert c_fs.gene_calls[1].state == GeneState.TRUNCATED
