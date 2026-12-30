r"""Real-DB ground-truth and metagenomic mixture integration tests backed by `tests/data/sim/truth.bacz`."""

from pathlib import Path
from typing import Any

import pytest
from baclib.io.auto import BioIO
from baclib.seq.assembly import WalkSpeller
from baclib.seq.reads.models import Reads

from benchmarks.sim import GenomeTruth, GenomeTruths, MixtureSampler
from kaptor.db.manager import DatabaseManager
from kaptor.pipeline import KaptorPipeline, ReadIngestor

_TRUTH_PATH = Path("tests/data/sim/truth.bacz")

pytestmark = pytest.mark.skipif(
    not DatabaseManager.default_path().is_file() or not _TRUTH_PATH.is_file(),
    reason="Requires installed official databases.bacz and committed tests/data/sim/truth.bacz",
)


def _expected_pairs(genome: GenomeTruth) -> set[tuple[bytes, bytes]]:
    return {(bytes(c.db_keyword), bytes(c.locus)) for c in genome.calls}


def _xf(reason: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(strict=True, reason=reason)


@pytest.fixture(scope="module")
def sim_ctx() -> dict[str, Any]:
    """Load committed `GenomeTruths` and resolved official `Databases` once per module."""
    truth = BioIO.read(_TRUTH_PATH, GenomeTruths)
    dbs = DatabaseManager.resolve()
    _ = dbs.colored_seeds
    return {"truth": truth, "dbs": dbs, "pipe": KaptorPipeline(dbs=dbs)}


@pytest.mark.parametrize(
    "idx",
    [
        0,
        1,
        pytest.param(2, marks=_xf("Baseline: GCF_905232115.2 misses diverged kosc_o:OL5")),
        pytest.param(3, marks=_xf("Baseline: GCF_905330835.2 assigns kosc_k:KL74/kosc_o:OL9 to kpsc orthologues")),
        pytest.param(4, marks=_xf("Baseline: GCA_059038405.1 splits ab_o:OCL2 into OCL1/OCL3")),
        pytest.param(5, marks=_xf("Baseline: GCF_042140575.1 retains ab_o:OCL15/OCL18 shadows alongside OCL1")),
        pytest.param(6, marks=_xf("Baseline: GCA_043943815.1 retains untypeable kpsc_k call alongside ecoli_kps:KL1")),
        pytest.param(7, marks=_xf("Baseline: GCA_022569795.1 calls closely related ecoli_kps:KL138 instead of KL100")),
    ],
)
def test_single_isolate_illumina_typing_and_assembly(sim_ctx: dict[str, Any], idx: int) -> None:
    """Single-isolate Illumina reads recover expected `(db, locus)` calls and assemble across all 7 schemes."""
    truth: GenomeTruths = sim_ctx["truth"]
    dbs = sim_ctx["dbs"]
    pipe: KaptorPipeline = sim_ctx["pipe"]
    genome = truth[idx]
    expected = _expected_pairs(genome)
    reads = ReadIngestor.stamp_sample(genome.illumina_reads, bytes(genome.accession))
    calls = pipe.typer(reads, dbs)
    got = {(bytes(c.db_keyword), bytes(c.locus)) for c in calls if c.typeable}
    assert got == expected, f"{bytes(genome.accession).decode()}: got {got}, expected {expected}"
    assert len(calls) == len(expected)
    asm = pipe.assembler(calls)
    assert len(asm) == len(expected) and int(WalkSpeller()(asm).lengths.max()) > 0


@pytest.mark.parametrize(
    "grp",
    [
        b"kpsc",
        pytest.param(b"kosc", marks=_xf("Baseline: GCF_905232115.2 ONT misses diverged kosc_o:OL5")),
        b"ab",
        pytest.param(b"ecoli_kps", marks=_xf("Baseline: GCA_043943815.1 ONT retains untypeable cross-scheme call")),
    ],
)
def test_long_read_typing_and_assembly(sim_ctx: dict[str, Any], grp: bytes) -> None:
    """Representative genomes per group recover expected calls on ONT 30x long reads."""
    truth: GenomeTruths = sim_ctx["truth"]
    dbs = sim_ctx["dbs"]
    pipe: KaptorPipeline = sim_ctx["pipe"]
    genome = truth[truth.groups == grp][0]
    expected = _expected_pairs(genome)
    reads = ReadIngestor.stamp_sample(genome.ont_reads, bytes(genome.accession) + b"_ont")
    c_long = pipe.typer(reads, dbs)
    got_long = {(bytes(c.db_keyword), bytes(c.locus)) for c in c_long if c.typeable}
    assert got_long == expected, f"{bytes(genome.accession).decode()} ONT: got {got_long}, expected {expected}"
    assert bool(c_long.recruited_reads.is_long_mask.all())
    a_long = pipe.assembler(c_long)
    assert len(a_long) == len(expected) and a_long.total_nodes > 0


@pytest.mark.parametrize(
    "grp",
    [
        b"kpsc",
        pytest.param(b"kosc", marks=_xf("Baseline: GCF_905232115.2 hybrid misses diverged kosc_o:OL5")),
        pytest.param(b"ab", marks=_xf("Baseline: GCA_059038405.1 hybrid retains ab_o:OCL1 shadow alongside OCL2")),
        pytest.param(b"ecoli_kps", marks=_xf("Baseline: GCA_043943815.1 hybrid retains untypeable kpsc_k call")),
    ],
)
def test_hybrid_typing_and_assembly(sim_ctx: dict[str, Any], grp: bytes) -> None:
    """Representative genomes per group recover expected calls on hybrid 20x Illumina + 15x ONT runs."""
    truth: GenomeTruths = sim_ctx["truth"]
    dbs = sim_ctx["dbs"]
    pipe: KaptorPipeline = sim_ctx["pipe"]
    genome = truth[truth.groups == grp][0]
    expected = _expected_pairs(genome)
    hyb = ReadIngestor.stamp_sample(
        Reads.concat(
            [
                MixtureSampler.sample_genome(genome, depth=20.0, long_reads=False, seed=7),
                MixtureSampler.sample_genome(genome, depth=15.0, long_reads=True, seed=8),
            ]
        ),
        bytes(genome.accession) + b"_hyb",
    )
    c_hyb = pipe.typer(hyb, dbs)
    got_hyb = {(bytes(c.db_keyword), bytes(c.locus)) for c in c_hyb if c.typeable}
    assert got_hyb == expected, f"{bytes(genome.accession).decode()} hybrid: got {got_hyb}, expected {expected}"
    assert len(pipe.assembler(c_hyb)) == len(expected)


@pytest.mark.parametrize(
    ("grp", "d0", "d1", "p0", "p1"),
    [
        (b"kpsc", 20.0, 20.0, 0.50, 0.50),
        pytest.param(
            b"kpsc",
            30.0,
            10.0,
            0.75,
            0.25,
            marks=_xf("Baseline: kpsc_o OL2a.1/OL2a.2 allelic sharing biases 3:1 scheme proportion"),
        ),
        pytest.param(
            b"kosc",
            20.0,
            20.0,
            0.50,
            0.50,
            marks=_xf("Baseline: kosc OL5 miss and KL74/OL9 kpsc orthologue swap"),
        ),
        pytest.param(
            b"kosc",
            30.0,
            10.0,
            0.75,
            0.25,
            marks=_xf("Baseline: kosc OL5 miss and KL74/OL9 kpsc orthologue swap"),
        ),
        (b"ab", 20.0, 20.0, 0.50, 0.50),
        pytest.param(
            b"ab",
            30.0,
            10.0,
            0.75,
            0.25,
            marks=_xf("Baseline: ab_o OCL2/OCL1 allelic sharing biases 3:1 scheme proportion"),
        ),
        pytest.param(
            b"ecoli_kps",
            20.0,
            20.0,
            0.50,
            0.50,
            marks=_xf("Baseline: GCA_022569795.1 calls ecoli_kps:KL138 instead of KL100"),
        ),
        pytest.param(
            b"ecoli_kps",
            30.0,
            10.0,
            0.75,
            0.25,
            marks=_xf("Baseline: GCA_022569795.1 calls ecoli_kps:KL138 instead of KL100"),
        ),
    ],
)
def test_intragroup_shared_flank_mixtures(
    sim_ctx: dict[str, Any], grp: bytes, d0: float, d1: float, p0: float, p1: float
) -> None:
    """Intra-group 2-strain mixtures recall both strains' loci and estimate scheme proportions."""
    truth: GenomeTruths = sim_ctx["truth"]
    dbs = sim_ctx["dbs"]
    pipe: KaptorPipeline = sim_ctx["pipe"]
    sub = truth[truth.groups == grp]
    g0, g1 = sub[0], sub[1]
    exp0, exp1 = _expected_pairs(g0), _expected_pairs(g1)
    expected_union = exp0 | exp1

    mixed = ReadIngestor.stamp_sample(
        MixtureSampler.mix([(g0, d0), (g1, d1)], seed=100 + int(d0)), bytes(grp) + b"_mix"
    )
    calls = pipe.typer(mixed, dbs)
    got = {(bytes(c.db_keyword), bytes(c.locus)) for c in calls if c.typeable}
    assert got == expected_union, f"{bytes(grp).decode()} ({d0}:{d1}): got {got}, expected {expected_union}"

    prop_by_pair = {(bytes(c.db_keyword), bytes(c.locus)): float(c.scheme_proportion) for c in calls}
    for pair in exp0 - exp1:
        assert abs(prop_by_pair[pair] - p0) <= 0.20, f"{pair}: prop={prop_by_pair[pair]:.3f}, target={p0}"
    for pair in exp1 - exp0:
        assert abs(prop_by_pair[pair] - p1) <= 0.20, f"{pair}: prop={prop_by_pair[pair]:.3f}, target={p1}"


@pytest.mark.parametrize(
    ("label", "g0_grp", "g0_idx", "g1_grp", "g1_idx", "seed"),
    [
        pytest.param(
            b"kpsc_kosc",
            b"kpsc",
            0,
            b"kosc",
            0,
            201,
            marks=_xf("Baseline: GCF_905232115.2 misses diverged kosc_o:OL5 in kpsc_kosc mixture"),
        ),
        pytest.param(
            b"kpsc_ab",
            b"kpsc",
            1,
            b"ab",
            0,
            202,
            marks=_xf("Baseline: GCA_059038405.1 splits ab_o:OCL2 into OCL1/OCL3 in kpsc_ab mixture"),
        ),
    ],
)
def test_cross_group_competitive_mixtures(
    sim_ctx: dict[str, Any], label: bytes, g0_grp: bytes, g0_idx: int, g1_grp: bytes, g1_idx: int, seed: int
) -> None:
    """Cross-group mixtures separate homologous outer genes across all 7 databases with zero FP schemes."""
    truth: GenomeTruths = sim_ctx["truth"]
    dbs = sim_ctx["dbs"]
    pipe: KaptorPipeline = sim_ctx["pipe"]
    g0 = truth[truth.groups == g0_grp][g0_idx]
    g1 = truth[truth.groups == g1_grp][g1_idx]
    expected = _expected_pairs(g0) | _expected_pairs(g1)

    mixed = ReadIngestor.stamp_sample(MixtureSampler.mix([(g0, 20.0), (g1, 20.0)], seed=seed), label)
    calls = pipe.typer(mixed, dbs)
    got = {(bytes(c.db_keyword), bytes(c.locus)) for c in calls if c.typeable}
    assert got == expected, f"{label.decode()}: got {got}, expected {expected}"


@pytest.mark.parametrize(
    "depth",
    [
        pytest.param(10.0, marks=_xf("Baseline: 10x downsampled GCA_007955015.2 flips OL2a.1 to OL2a.2")),
        20.0,
        40.0,
    ],
)
def test_depth_titration(sim_ctx: dict[str, Any], depth: float) -> None:
    """Downsampled Illumina reads from 40x to 10x recover expected ground-truth locus calls."""
    truth: GenomeTruths = sim_ctx["truth"]
    dbs = sim_ctx["dbs"]
    pipe: KaptorPipeline = sim_ctx["pipe"]
    genome = truth[0]
    expected = _expected_pairs(genome)
    sub = ReadIngestor.stamp_sample(
        MixtureSampler.sample_genome(genome, depth=depth, long_reads=False, seed=300 + int(depth)),
        f"titration_{int(depth)}x",
    )
    calls = pipe.typer(sub, dbs)
    got = {(bytes(c.db_keyword), bytes(c.locus)) for c in calls if c.typeable}
    assert got == expected
