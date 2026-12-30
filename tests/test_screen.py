"""Tests for candidate-locus screening (`ScreenHits` and `ReadScreener`)."""

from io import BytesIO
from pathlib import Path
from typing import Any

from baclib.io.auto import BioIO
from baclib.io.fastq import FastqReader, FastqWriter
from baclib.seq.models import Seqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import Reads
from baclib.seq.reads.simulate import ReadSimulator

from kaptor.db.models import Databases
from kaptor.pipeline import KaptorPipeline, ReadIngestor
from kaptor.screen import ReadScreener, ScreenHits
from tests.conftest import make_dna, simulate_paired_reads


def test_screener_in_memory_and_bacz_roundtrip(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Screen paired reads into `ScreenHits` (embedding `Reads`) and verify lossless `.bacz` round-trip."""
    dbs: Databases = sim_panel["dbs"]
    seqs = sim_panel["seqs"]
    reads = simulate_paired_reads(
        [
            (seqs["sim_a_k:KL1"], 20.0),
            (seqs["sim_a_o:OL101"], 20.0),
            (make_dna(12_000, seed=505), 10.0),
        ],
        seed=101,
        sample="iso_scr",
    )
    hits = ReadScreener()(reads, dbs)
    assert hits.n_mapped > 0
    assert hits.samples[0] == b"iso_scr"
    assert len(hits.reads) == len(reads)
    qnames = [bytes(hits.db_keywords[i]) + b":" + bytes(hits.loci[i]) for i in range(len(hits))]
    assert b"sim_a_k:KL1" in qnames and b"sim_a_o:OL101" in qnames

    out_bacz = tmp_path / "screen.bacz"
    BioIO.write(out_bacz, hits, fmt="bacz")
    reloaded = BioIO.read(out_bacz, ScreenHits)
    assert len(reloaded) == len(hits)
    assert reloaded.n_queries == hits.n_queries and reloaded.n_mapped == hits.n_mapped
    assert len(reloaded.reads) == len(reads) and reloaded.reads.n_pairs == reads.n_pairs


def test_screener_streaming_bloom_gzip_and_interleaved(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Stream gzipped dual-file and interleaved FASTQ through Rust Bloom sieving into `ScreenHits`."""
    dbs: Databases = sim_panel["dbs"]
    seqs = sim_panel["seqs"]
    reads = simulate_paired_reads(
        [
            (seqs["sim_a_k:KL1"], 18.0),
            (seqs["sim_b_k:KL1"], 14.0),
            (make_dna(15_000, seed=606), 12.0),
        ],
        seed=202,
    )

    r1 = tmp_path / "mix_R1.fastq.gz"
    r2 = tmp_path / "mix_R2.fastq.gz"
    inter = tmp_path / "mix_interleaved.fastq.gz"
    FastqWriter.to_paired_files(reads, r1, r2)
    BioIO.write(inter, reads, fmt="fastq")

    bf = dbs.bloom_filter()
    with FastqReader.from_paired(r1, r2, bloom=bf, seeder=dbs.seeder, min_hits=1, pair_mode="any") as rdr:
        stream_hits = ReadScreener().screen_batches(rdr.iter_batches(batch_size=128), dbs, sample="mix")
    qnames = dbs.qualified_locus_names[stream_hits.candidate_indices].tolist()
    assert b"sim_a_k:KL1" in qnames and b"sim_b_k:KL1" in qnames
    assert len(stream_hits.reads) > 0 and stream_hits.reads.n_pairs > 0

    inter_hits = KaptorPipeline(dbs=dbs).run_screen(inter, interleaved="auto", batch_size=128)
    inter_qnames = dbs.qualified_locus_names[inter_hits.candidate_indices].tolist()
    assert b"sim_a_k:KL1" in inter_qnames and b"sim_b_k:KL1" in inter_qnames
    assert inter_hits.reads.n_pairs > 0

    stream_buf = BytesIO(inter.read_bytes())
    buf_hits = KaptorPipeline(dbs=dbs).run_screen(stream_buf, interleaved="auto", batch_size=128)
    assert buf_hits.candidate_indices.tolist() == inter_hits.candidate_indices.tolist()
    assert buf_hits.n_mapped == inter_hits.n_mapped


def test_screener_prunes_offtarget_long_reads(sim_panel: dict[str, Any]) -> None:
    """Noisy ONT long reads lacking candidate-locus minimizer hits are pruned while target ONT reads remain intact."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    ont_sim = ReadSimulator(error_model=ErrorModel.ONT, n_fragments=8, read_length=2400, length_std=100.0, seed=910)
    target_reads = ont_sim(Seqs.from_parts([b"KL1"], [kl1]))
    noise_reads = ReadSimulator(
        error_model=ErrorModel.ONT, n_fragments=12, read_length=2400, length_std=100.0, seed=911
    )(Seqs.from_parts([b"noise"], [make_dna(6_000, seed=912)]))
    long_reads = ReadIngestor.stamp_sample(Reads.concat([target_reads, noise_reads]), "ont_prune")
    hits = ReadScreener().bind_targets(dbs)(long_reads)
    assert hits.samples[0] == b"ont_prune"
    qnames = dbs.qualified_locus_names[hits.candidate_indices].tolist()
    assert b"sim_a_k:KL1" in qnames
    assert len(hits.reads) == len(target_reads)
    assert bool(hits.reads.is_long_mask.all())
