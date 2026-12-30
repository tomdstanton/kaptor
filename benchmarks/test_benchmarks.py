"""Microbenchmarks for `ReadScreener`, `LocusTyper`, `LocusAssembler`, and `LocusComparator` on synthetic multi-DB panels."""

from typing import Any

import pytest

from kaptor.assemble import LocusAssembler
from kaptor.db.models import Databases
from kaptor.screen import ReadScreener
from kaptor.typing import LocusTyper
from kaptor.viz.compare import LocusComparator
from tests.conftest import make_dna, simulate_paired_reads

pytest_plugins = ("tests.conftest",)


@pytest.mark.benchmark
def test_benchmark_screen(benchmark: Any, sim_panel: dict[str, Any]) -> None:
    """Benchmark `ReadScreener` candidate screening on a 3-scheme panel."""
    dbs: Databases = sim_panel["dbs"]
    reads = simulate_paired_reads(
        [
            (sim_panel["seqs"]["sim_a_k:KL1"], 30.0),
            (sim_panel["seqs"]["sim_a_o:OL101"], 30.0),
            (make_dna(15_000, seed=555), 10.0),
        ],
        seed=555,
    )
    _ = dbs.colored_seeds
    hits = benchmark(ReadScreener(), reads, dbs)
    assert len(hits.candidate_indices) >= 2


@pytest.mark.benchmark
def test_benchmark_type_mixture(benchmark: Any, sim_panel: dict[str, Any]) -> None:
    """Benchmark `LocusTyper` deconvolution on a 75/25 serotype mixture."""
    dbs: Databases = sim_panel["dbs"]
    reads = simulate_paired_reads(
        [
            (sim_panel["seqs"]["sim_a_k:KL1"], 30.0),
            (sim_panel["seqs"]["sim_a_k:KL2"], 10.0),
        ],
        seed=556,
    )
    _ = dbs.colored_seeds
    calls = benchmark(LocusTyper(), reads, dbs)
    assert len(calls) == 2


@pytest.mark.benchmark
def test_benchmark_assemble(benchmark: Any, sim_panel: dict[str, Any]) -> None:
    """Benchmark `LocusAssembler` graph reconstruction from typed locus calls."""
    dbs: Databases = sim_panel["dbs"]
    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 30.0)], seed=557)
    calls = LocusTyper()(reads, dbs)
    asm = benchmark(LocusAssembler(), calls)
    assert len(asm) == 1


@pytest.mark.benchmark
def test_benchmark_compare(benchmark: Any, sim_panel: dict[str, Any]) -> None:
    """Benchmark `LocusComparator` hybrid annotation and pairwise protein synteny."""
    dbs: Databases = sim_panel["dbs"]
    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 30.0)], seed=558)
    asm = LocusAssembler()(LocusTyper()(reads, dbs))
    comp = benchmark(LocusComparator(), asm, dbs)
    assert len(comp) == 2 and len(comp.edges) >= 3
