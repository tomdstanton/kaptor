r"""Offline unit tests for pure-`baclib` ground-truth containers, bitfields, and vectorized tools."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.client.ncbi import AssemblyReports
from baclib.interval import Intervals, Strand
from baclib.io.auto import BioIO
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import Reads
from baclib.seq.reads.simulate import ReadSimulator
from clio.agent import AgentResult
from clio.runner import Runner

from benchmarks.sim import (
    AssemblyQcFilter,
    AssemblyQcFlags,
    BloomReadSiever,
    DiversityPicker,
    GenomeTruths,
    MixtureSampler,
    SerotypeCallFlags,
    SerotypeResults,
    TruthGroups,
)
from tests.conftest import make_dna, simulate_paired_reads


def _raw_report(
    acc: str,
    *,
    taxid: int = 573,
    level: str = "Complete Genome",
    status: str = "current",
    tax_check: str = "OK",
    atypical: bool = False,
    completeness: float = 99.5,
    contamination: float = 0.2,
    contigs: int = 3,
    length: int = 5_400_000,
) -> dict[str, Any]:
    return {
        "accession": acc,
        "organism": {"tax_id": taxid, "organism_name": f"Taxon_{taxid}"},
        "assembly_info": {
            "assembly_level": level,
            "assembly_status": status,
            "atypical": {"is_atypical": atypical, "warnings": ["flagged"] if atypical else []},
        },
        "assembly_stats": {"number_of_contigs": contigs, "total_sequence_length": length},
        "checkm_info": {"completeness": completeness, "contamination": contamination},
        "average_nucleotide_identity": {"taxonomy_check_status": tax_check},
    }


def test_assembly_qc_flags_and_filter() -> None:
    """Verify every `AssemblyQcFlags` bit clears on its failure mode and `AssemblyQcFilter` keeps clean rows."""
    clean_pool = [_raw_report(f"GCF_000000{i:02d}5.1", length=5_300_000 + i * 20_000) for i in range(12)]
    failures = [
        _raw_report("GCF_FAIL_LVL.1", level="Scaffold"),
        _raw_report("GCF_FAIL_STAT.1", status="suppressed"),
        _raw_report("GCF_FAIL_TAX.1", tax_check="Failed"),
        _raw_report("GCF_FAIL_ATYP.1", atypical=True),
        _raw_report("GCF_FAIL_CMPL.1", completeness=95.0),
        _raw_report("GCF_FAIL_CONT.1", contamination=3.5),
        _raw_report("GCF_FAIL_REP.1", contigs=20),
        _raw_report("GCF_FAIL_LEN.1", length=9_500_000),
    ]
    reps = AssemblyReports.from_raw_dicts([*clean_pool, *failures])
    qc = AssemblyQcFilter(min_checkm=98.0, max_contam=2.0, max_replicons=12, min_quantile_pool=10)
    flags = qc.evaluate_flags(reps)

    expected_cleared = (
        ("GCF_FAIL_LVL.1", AssemblyQcFlags.COMPLETE),
        ("GCF_FAIL_STAT.1", AssemblyQcFlags.CURRENT),
        ("GCF_FAIL_TAX.1", AssemblyQcFlags.TAXONOMY_OK),
        ("GCF_FAIL_ATYP.1", AssemblyQcFlags.TYPICAL),
        ("GCF_FAIL_CMPL.1", AssemblyQcFlags.CHECKM_COMPLETENESS_OK),
        ("GCF_FAIL_CONT.1", AssemblyQcFlags.CHECKM_CONTAM_OK),
        ("GCF_FAIL_REP.1", AssemblyQcFlags.REPLICON_COUNT_OK),
        ("GCF_FAIL_LEN.1", AssemblyQcFlags.LENGTH_BOUNDS_OK),
    )
    acc_to_idx = {bytes(a).decode(): i for i, a in enumerate(reps.accessions.tolist())}
    for acc, bit in expected_cleared:
        word = int(flags[acc_to_idx[acc]])
        assert (word & bit.mask) == 0, f"{acc} should clear {bit}"

    passed = qc(reps)
    passed_accs = {bytes(a).decode() for a in passed.accessions.tolist()}
    assert len(passed) >= 10
    for acc, _ in expected_cleared:
        assert acc not in passed_accs


def test_truth_groups_and_genome_truths_bacz_roundtrip(tmp_path: Path) -> None:
    """Verify `TruthGroups.default()`, `SerotypeCallFlags`, `.bacz` round-trip, and slice-safe views."""
    groups = TruthGroups.default()
    assert groups.keys.tolist() == [b"kpsc", b"kosc", b"ab", b"ecoli_kps"]
    assert groups.taxids.tolist() == [573, 571, 470, 562]
    assert groups[0].db_keywords.tolist() == [b"kpsc_k", b"kpsc_o"]
    assert groups[3].db_keywords.tolist() == [b"ecoli_kps"]

    clean_flag = SerotypeCallFlags.encode(typeable=True, problems=0, n_pieces=1)
    assert clean_flag.is_clean and int(clean_flag) == SerotypeCallFlags.CLEAN
    assert not SerotypeCallFlags.encode(typeable=True, problems=1, n_pieces=1).is_clean
    assert not SerotypeCallFlags.encode(typeable=True, problems=0, n_pieces=2).is_clean

    calls = SerotypeResults(
        genomes=np.array([b"GCF_1.1", b"GCF_1.1", b"GCF_2.1"], dtype="S"),
        db_keywords=np.array([b"kpsc_k", b"kpsc_o", b"ecoli_kps"], dtype="S"),
        loci=np.array([b"KL1", b"OL1", b"K1"], dtype="S"),
        types=np.array([b"K1", b"O1", b"K1"], dtype="S"),
        contigs=np.array([b"NZ_1", b"NZ_1", b"NZ_2"], dtype="S"),
        intervals=Intervals(
            starts=np.array([100, 500, 200], dtype=np.int32),
            ends=np.array([300, 800, 600], dtype=np.int32),
            strands=np.array([Strand.FORWARD, Strand.REVERSE, Strand.FORWARD], dtype=np.int8),
        ),
        identities=np.array([99.5, 99.8, 99.1], dtype=np.float32),
        coverages=np.array([100.0, 100.0, 100.0], dtype=np.float32),
        scores=np.array([5000.0, 4000.0, 4500.0], dtype=np.float32),
        flags=np.full(3, SerotypeCallFlags.CLEAN, dtype=np.uint16),
    )

    ann1 = AnnotatedSeqs.from_parts(Seqs.random(n_seqs=1, length=2000, seed=11), circular=True)
    ann2 = AnnotatedSeqs.from_parts(Seqs.random(n_seqs=1, length=2000, seed=22), circular=True)
    ill1 = ReadSimulator(error_model=ErrorModel.ILLUMINA, coverage=4.0, seed=1)(ann1)
    ill2 = ReadSimulator(error_model=ErrorModel.ILLUMINA, coverage=4.0, seed=2)(ann2)
    ont1 = ReadSimulator(error_model=ErrorModel.ONT, coverage=3.0, read_length=600, length_std=100.0, seed=3)(ann1)
    ont2 = ReadSimulator(error_model=ErrorModel.ONT, coverage=3.0, read_length=600, length_std=100.0, seed=4)(ann2)

    ill_lens = np.array([len(ill1), len(ill2)], dtype=np.int32)
    ont_lens = np.array([len(ont1), len(ont2)], dtype=np.int32)
    call_lens = np.array([2, 1], dtype=np.int32)
    gt = GenomeTruths(
        groups=np.array([b"kpsc", b"ecoli_kps"], dtype="S"),
        accessions=np.array([b"GCF_1.1", b"GCF_2.1"], dtype="S"),
        taxids=np.array([573, 562], dtype=np.int32),
        n_replicons=np.array([2, 1], dtype=np.uint16),
        total_lengths=np.array([5_400_000, 4_900_000], dtype=np.int64),
        read_slots=np.array([0, 1], dtype=np.uint32),
        illumina_depths=np.array([40.0, 40.0], dtype=np.float32),
        ont_depths=np.array([30.0, 30.0], dtype=np.float32),
        seeds=np.array([101, 202], dtype=np.uint64),
        calls=calls,
        offsets=GenomeTruths.lengths_to_offsets(call_lens),
        lengths=call_lens,
        illumina_reads=Reads.concat([ill1, ill2]),
        illumina_offsets=GenomeTruths.lengths_to_offsets(ill_lens),
        illumina_lengths=ill_lens,
        ont_reads=Reads.concat([ont1, ont2]),
        ont_offsets=GenomeTruths.lengths_to_offsets(ont_lens),
        ont_lengths=ont_lens,
    )

    out_bacz = tmp_path / "truth.bacz"
    BioIO.write(out_bacz, gt, fmt="bacz")
    reloaded = BioIO.read(out_bacz, GenomeTruths)
    assert len(reloaded) == 2
    assert reloaded[0].calls.loci.tolist() == [b"KL1", b"OL1"]
    assert reloaded[1].calls.loci.tolist() == [b"K1"]

    # Slice-safe permutation check via read_slots
    flipped = reloaded[[1, 0]]
    assert bytes(flipped[0].accession) == b"GCF_2.1"
    assert len(flipped[0].illumina_reads) == len(ill2)
    assert len(flipped[1].illumina_reads) == len(ill1)
    assert len(flipped[0].ont_reads) == len(ont2)
    assert flipped[1].calls.loci.tolist() == [b"KL1", b"OL1"]


def test_diversity_picker_selects_distinct_clean_loci() -> None:
    """Verify `DiversityPicker` excludes dirty or incomplete genomes and maximizes unseen `(db, locus)` pairs."""
    clean = int(SerotypeCallFlags.CLEAN)
    dirty = int(SerotypeCallFlags.encode(typeable=True, problems=1, n_pieces=1))
    rows = [
        (b"G1", b"sim_a_k", b"KL1", clean),
        (b"G1", b"sim_a_o", b"OL101", clean),
        (b"G2", b"sim_a_k", b"KL1", clean),
        (b"G2", b"sim_a_o", b"OL101", clean),
        (b"G3", b"sim_a_k", b"KL2", clean),
        (b"G3", b"sim_a_o", b"OL102", dirty),
        (b"G4", b"sim_a_k", b"KL2", clean),
        (b"G4", b"sim_a_o", b"OL102", clean),
        (b"G5", b"sim_a_k", b"KL3", clean),
    ]
    n = len(rows)
    res = SerotypeResults(
        genomes=np.array([r[0] for r in rows], dtype="S"),
        db_keywords=np.array([r[1] for r in rows], dtype="S"),
        loci=np.array([r[2] for r in rows], dtype="S"),
        types=np.array([r[2] for r in rows], dtype="S"),
        contigs=np.full(n, b"ctg1", dtype="|S4"),
        intervals=Intervals.unstranded(np.zeros(n, dtype=np.int32), np.full(n, 1000, dtype=np.int32)),
        identities=np.full(n, 99.5, dtype=np.float32),
        coverages=np.full(n, 100.0, dtype=np.float32),
        scores=np.full(n, 1000.0, dtype=np.float32),
        flags=np.array([r[3] for r in rows], dtype=np.uint16),
    )

    picked = DiversityPicker(required_dbs=(b"sim_a_k", b"sim_a_o"), n_pick=2)(res)
    assert picked.genomes.tolist() == [b"G1", b"G1", b"G4", b"G4"]
    assert picked.loci.tolist() == [b"KL1", b"OL101", b"KL2", b"OL102"]


def test_bloom_siever_and_mixture_sampler(sim_panel: dict[str, Any]) -> None:
    """Verify `BloomReadSiever` and `MixtureSampler` keep intact `(R1, R2)` pairs and drop random decoys."""
    dbs = sim_panel["dbs"]
    reads = simulate_paired_reads(
        [
            (sim_panel["seqs"]["sim_a_k:KL1"], 20.0),
            (make_dna(20_000, seed=91), 20.0),
        ],
        seed=92,
    )
    sieved = BloomReadSiever()(reads, dbs)
    assert 0 < len(sieved) < len(reads) // 2
    assert sieved.n_pairs * 2 == len(sieved)

    half = MixtureSampler.subsample_reads(sieved, frac=0.5, seed=7)
    assert half.n_pairs * 2 == len(half)
    assert abs(half.n_pairs - sieved.n_pairs / 2) <= 2

    mixed = MixtureSampler.subsample_reads(sieved, frac=0.25, seed=8)
    assert mixed.n_pairs < half.n_pairs and mixed.n_pairs * 2 == len(mixed)


def test_clio_targets_for_arch_truth_and_benchmark_suite(tmp_path: Path) -> None:
    """Verify `clio` target discovery, dry-run bindings, inspection, and non-zero arch error exit."""
    arch_ok = Runner.run("scripts/check_architecture.py:check_architecture", ["--json"])
    assert isinstance(arch_ok, AgentResult) and arch_ok.ok is True

    bad_root = tmp_path / "bad_repo"
    (bad_root / "src/kaptor").mkdir(parents=True)
    (bad_root / "tests").mkdir(parents=True)
    (bad_root / "src/kaptor/__init__.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        Runner.run("scripts/check_architecture.py:check_architecture", ["--root", str(bad_root), "--json"])
    assert exc.value.code == 1

    truth_dry = Runner.run("benchmarks.truth:TruthCorpusBuilder", ["build", "--dry-run", "--json", "--seed", "1337"])
    assert isinstance(truth_dry, AgentResult) and truth_dry.ok is True and truth_dry.dry_run is True
    assert truth_dry.arguments is not None and truth_dry.arguments["seed"] == 1337

    mini = GenomeTruths(
        groups=np.array([b"kpsc"], dtype="S"),
        accessions=np.array([b"GCF_1.1"], dtype="S"),
        taxids=np.array([573], dtype=np.int32),
        n_replicons=np.array([1], dtype=np.uint16),
        total_lengths=np.array([5_400_000], dtype=np.int64),
        read_slots=np.array([0], dtype=np.uint32),
        illumina_depths=np.array([40.0], dtype=np.float32),
        ont_depths=np.array([30.0], dtype=np.float32),
        seeds=np.array([42], dtype=np.uint64),
        calls=SerotypeResults.empty(),
        offsets=np.zeros(1, dtype=np.int32),
        lengths=np.zeros(1, dtype=np.int32),
        illumina_reads=Reads.empty(),
        illumina_offsets=np.zeros(1, dtype=np.int32),
        illumina_lengths=np.zeros(1, dtype=np.int32),
        ont_reads=Reads.empty(),
        ont_offsets=np.zeros(1, dtype=np.int32),
        ont_lengths=np.zeros(1, dtype=np.int32),
    )
    mini_path = tmp_path / "mini.bacz"
    BioIO.write(mini_path, mini, fmt="bacz")
    inspected = Runner.run("benchmarks.truth:TruthCorpusBuilder", ["inspect", str(mini_path), "--json"])
    assert isinstance(inspected, AgentResult) and inspected.ok is True
    assert inspected.result["n_genomes"] == 1

    suite_dry = Runner.run(
        "benchmarks.suite:BenchmarkSuite.run",
        ["--dry-run", "--json", "--no-microbenchmarks", "--showcase-seed", "999"],
    )
    assert isinstance(suite_dry, AgentResult) and suite_dry.ok is True and suite_dry.dry_run is True
    assert suite_dry.arguments is not None
    assert suite_dry.arguments["microbenchmarks"] is False
    assert suite_dry.arguments["showcase_seed"] == 999
