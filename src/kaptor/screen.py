r"""Stage-1 uncapped seed equivalence-class screening ([`ScreenHits`][kaptor.screen.ScreenHits] and [`ReadScreener`][kaptor.screen.ReadScreener]).

Matches read minimizer seeds against `Databases.colored_seeds` via `Pseudoaligner`, merges chunked
`EquivalenceClasses` in [Rust](https://www.rust-lang.org/), runs exposure-normalized sparse
deconvolution to shortlist active candidate loci across all co-indexed schemes without secondary-hit
truncation, and bundles the compact sieved `Reads` inside `.bacz`-streamable `ScreenHits` for
downstream Stage-2 typing.
"""

from collections.abc import Iterable
from dataclasses import field
from typing import Any, ClassVar

import numpy as np
from baclib.coloring import EquivalenceClasses
from baclib.hashing import UInt64Index
from baclib.math.decomposition import DirichletModel
from baclib.pipeline import Pipeline
from baclib.seq.kmers.seeds import Pseudoaligner, Seeds
from baclib.seq.reads import Reads
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types

from kaptor.db import Databases, Loci


class ScreenHit(View["ScreenHits"]):
    r"""Zero-copy cursor over one shortlisted candidate locus inside [`ScreenHits`][kaptor.screen.ScreenHits]."""

    __slots__ = ()
    _batch: ScreenHits

    sample: Column[bytes] = Column("samples", bytes)
    db_keyword: Column[bytes] = Column("db_keywords", bytes)
    db_taxon: Column[int] = Column("db_taxa", int)
    locus_index: Column[int] = Column("locus_indices", int)
    locus: Column[bytes] = Column("loci", bytes)
    type_name: Column[bytes] = Column("types", bytes)
    rate: Column[float] = Column("rates", float)
    proportion: Column[float] = Column("proportions", float)
    assigned_reads: Column[float] = Column("assigned_reads", float)
    unique_reads: Column[float] = Column("unique_reads", float)
    exclusive_reads: Column[float] = Column("exclusive_reads", float)

    def __init__(
        self,
        sample: bytes,
        db_keyword: bytes,
        locus: bytes,
        *,
        db_taxon: int = 0,
        locus_index: int = 0,
        type_name: bytes = b"",
        rate: float = 0.0,
        proportion: float = 0.0,
        assigned_reads: float = 0.0,
        unique_reads: float = 0.0,
        exclusive_reads: float = 0.0,
    ) -> None:
        s1 = ScreenHits._scalar_bytes
        self._bind_batch(
            ScreenHits(
                samples=s1(sample),
                db_keywords=s1(db_keyword),
                db_taxa=np.array([int(db_taxon)], dtype=np.uint32),
                locus_indices=np.array([int(locus_index)], dtype=np.int32),
                loci=s1(locus),
                types=s1(type_name),
                rates=np.array([float(rate)], dtype=np.float64),
                proportions=np.array([float(proportion)], dtype=np.float64),
                assigned_reads=np.array([float(assigned_reads)], dtype=np.float64),
                unique_reads=np.array([float(unique_reads)], dtype=np.float64),
                exclusive_reads=np.array([float(exclusive_reads)], dtype=np.float64),
            ),
            0,
        )


class ScreenHits(Batch[ScreenHit]):
    r"""`.bacz`-streamable Stage-1 screening batch pairing shortlisted candidate loci with Bloom-sieved `Reads`.

    Each row corresponds to one shortlisted candidate locus ordered by ascending `locus_indices`.
    Shared batch metadata (`reads`, `query_meta`) embeds the compact Bloom-sieved and trimmed
    `Reads` batch so `kaptor screen | kaptor type` executes strictly one `.bacz` stream in, one
    `.bacz` stream out without re-reading raw FASTQ files.
    """

    _shared_fields: ClassVar[tuple[str, ...]] = ("reads", "query_meta")
    _view_type: ClassVar[type[Any] | None] = ScreenHit

    samples: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_keywords: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_taxa: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    locus_indices: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    loci: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    types: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    rates: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    proportions: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    assigned_reads: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    unique_reads: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    exclusive_reads: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    reads: Reads = field(default_factory=Reads.empty)
    query_meta: Types.Int64Array = field(default_factory=lambda: np.zeros(2, dtype=np.int64))

    @staticmethod
    def _scalar_bytes(val: bytes | str) -> Types.BytesArray:
        raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        return np.array([raw], dtype=f"|S{max(len(raw), 1)}")

    @property
    def n_queries(self) -> int:
        r"""Total number of templates/reads evaluated during Stage-1 pseudoalignment."""
        return int(self.query_meta[0]) if len(self.query_meta) >= 1 else 0

    @property
    def n_mapped(self) -> int:
        r"""Number of templates/reads producing at least one compatible seed equivalence class."""
        return int(self.query_meta[1]) if len(self.query_meta) >= 2 else 0

    @property
    def candidate_indices(self) -> Types.Int32Array:
        r"""Sorted 0-based global indices into `dbs.active_loci` shortlisted for Stage 2."""
        return self.locus_indices


class ReadScreener(Pipeline[tuple[Reads, Databases], ScreenHits]):
    r"""Uncapped seed pseudoalignment and candidate-locus shortlisting `Pipeline`.

    Resolves each seed hash to its full interned `ColorSet` across every reference locus in
    [`Databases`][kaptor.db.Databases] with no secondary-hit cap so conserved flanking alleles
    (`galF`, `ugd`, `rmlABCD`) never starve higher-indexed loci. After shortlisting candidates via
    [expectation-maximization](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm)
    or [variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods), off-target
    long reads lacking candidate minimizer matches are pruned via a parallel Rust `UInt64Index`
    while Bloom-sieved short reads remain intact for downstream alignment and mate rescue.

    Attributes:
        pseudoaligner: Configured `Pseudoaligner` matching read seeds against `Databases.colored_seeds`.
        solver: Sparse deconvolution solver backend.
        min_rate: Minimum Stage-1 exposure-normalized seed rate required for direct promotion.
        min_proportion: Minimum Stage-1 depth-invariant relative abundance required for direct promotion.
        min_assigned_reads: Minimum assigned or raw compatible read templates required for shortlisting.
        top_per_db: Maximum top raw-support sister loci retained per active database for Stage-2
            base-level discrimination.
        long_min_seed_hits: Minimum exact candidate-locus minimizer hits required to retain a long
            read (`ReadInfo.IS_LONG`) into Stage-2 mapping.

    References:
        - Bray, N. L., Pimentel, H., Melsted, P., & Pachter, L. (2016). Near-optimal probabilistic
          RNA-seq quantification. *Nature Biotechnology*, 34(5), 525-527.
        - Alanko, J. N., Vuohtoniemi, J., Mäklin, T., & Puglisi, S. J. (2023). Themisto: a scalable
          colored k-mer index for sensitive pseudoalignment against hundreds of thousands of
          bacterial genomes. *Bioinformatics*, 39(Supplement_1), i260-i269.

    Examples:
        Screen Bloom-sieved reads against resolved databases:

        ```python
        from baclib.io.auto import BioIO
        from baclib.seq.reads import Reads
        from kaptor.db import DatabaseManager
        from kaptor.screen import ReadScreener

        dbs = DatabaseManager.resolve()
        reads = BioIO.read("sieved.bacz", Reads)
        hits = ReadScreener()(reads, dbs, sample="isolate_01")
        assert len(hits) > 0
        ```
    """

    streamable: ClassVar[bool] = False
    _LONG_SEED_LENGTH_FLOOR: ClassVar[int] = 1_600

    pseudoaligner: Pseudoaligner = Pseudoaligner(min_fraction=0.5, min_hits=2, pair_mode="intersect")
    solver: DirichletModel.Solver = "em"
    min_rate: float = 1e-4
    min_proportion: float = 1e-3
    min_assigned_reads: float = 2.0
    top_per_db: int = 8
    long_min_seed_hits: int = 4

    @staticmethod
    def _pack_bytes(items: list[bytes]) -> Types.BytesArray:
        if not items:
            return Types.EMPTY_BYTES
        arr = np.array(items, dtype="S")
        return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr

    def _effective_pseudoaligner(self, reads: Reads) -> Pseudoaligner:
        if (
            len(reads) > 0
            and bool(reads.is_long_mask.all())
            and int(np.max(reads.lengths)) >= self._LONG_SEED_LENGTH_FLOOR
            and self.pseudoaligner.min_hits < self.long_min_seed_hits
        ):
            return self.pseudoaligner.replace(min_hits=self.long_min_seed_hits)
        return self.pseudoaligner

    def _prune_long_reads_to_candidates(
        self,
        reads: Reads,
        q_seeds: Seeds[Any] | None,
        cand_loci: Loci,
        dbs: Databases,
    ) -> Reads:
        long_mask = reads.is_long_mask
        if len(reads) == 0 or not bool(long_mask.any()) or len(cand_loci) == 0:
            return reads
        s_c, e_c = cand_loci.seeds.active_bounds
        if s_c >= e_c:
            return reads.select_templates(~long_mask)
        cand_index = UInt64Index.build(cand_loci.seeds.hashes[s_c:e_c])
        eff_seeds = dbs.seeder(reads) if q_seeds is None else q_seeds
        s_q, e_q = eff_seeds.active_bounds
        if s_q >= e_q:
            return reads.select_templates(~long_mask)
        hit_i32 = (cand_index.lookup_batch(eff_seeds.hashes[s_q:e_q], default=-1) >= 0).astype(np.int32)
        prefix = np.zeros(e_q - s_q + 1, dtype=np.int32)
        np.cumsum(hit_i32, out=prefix[1:])
        offs_rel = eff_seeds.offsets - np.int32(s_q)
        per_read_hits = prefix[offs_rel + eff_seeds.lengths] - prefix[offs_rel]
        req_hits = np.minimum(
            np.int32(self.long_min_seed_hits),
            np.maximum(np.int32(2), reads.lengths // np.int32(400)),
        )
        keep_mask = (~long_mask) | (per_read_hits >= req_hits)
        return reads if bool(keep_mask.all()) else reads.select_templates(keep_mask)

    def _select_candidates(
        self,
        ec: EquivalenceClasses,
        dbs: Databases,
        *,
        sample: bytes,
        reads: Reads,
        q_seeds: Seeds[Any] | None = None,
    ) -> ScreenHits:
        act_loci = dbs.active_loci
        n_loci = len(act_loci)
        q_meta = np.array([int(ec.n_queries), int(ec.n_mapped)], dtype=np.int64)
        if n_loci == 0 or len(ec) == 0:
            return ScreenHits(reads=reads, query_meta=q_meta)

        exposures = np.maximum(act_loci.seeds.lengths.astype(np.float64), 1.0)
        deconv = ec.deconvolve(
            col_weights=exposures,
            solver=self.solver,
            bic_prune=False,
        )

        raw_support = np.zeros(n_loci, dtype=np.float64)
        if ec.total_elements > 0:
            elem_rows = RaggedBatch.expand_offsets_u32(ec.offsets, ec.lengths)
            np.add.at(raw_support, ec.active_colors, ec.counts[elem_rows])

        keep = (
            (deconv.rates >= self.min_rate)
            & (deconv.proportions >= self.min_proportion)
            & (deconv.assigned_counts >= self.min_assigned_reads)
        )
        has_any_keep = bool(np.any(keep))
        db_indices = dbs.locus_db_indices
        for db_i in range(len(dbs)):
            in_db = np.flatnonzero((db_indices == db_i) & (raw_support >= self.min_assigned_reads))
            if len(in_db) == 0:
                continue
            if has_any_keep and not bool(np.any(keep[in_db])):
                continue
            order = np.lexsort((-raw_support[in_db], -deconv.assigned_counts[in_db]))
            keep[in_db[order[: self.top_per_db]]] = True

        cand_idx = np.flatnonzero(keep).astype(np.int32)
        if len(cand_idx) == 0:
            return ScreenHits(reads=reads, query_meta=q_meta)

        pruned_reads = self._prune_long_reads_to_candidates(reads, q_seeds, act_loci[cand_idx], dbs)
        cand_db = db_indices[cand_idx]
        n_c = len(cand_idx)
        return ScreenHits(
            samples=np.full(n_c, sample, dtype=f"|S{max(len(sample), 1)}"),
            db_keywords=dbs.keywords[cand_db],
            db_taxa=dbs.taxa[cand_db],
            locus_indices=cand_idx,
            loci=act_loci.seqs.ids[cand_idx],
            types=act_loci.serotypes[cand_idx],
            rates=deconv.rates[cand_idx],
            proportions=deconv.proportions[cand_idx],
            assigned_reads=deconv.assigned_counts[cand_idx],
            unique_reads=deconv.unique_counts[cand_idx],
            exclusive_reads=deconv.exclusive_counts[cand_idx],
            reads=pruned_reads,
            query_meta=q_meta,
        )

    def __call__(
        self,
        reads: Reads,
        dbs: Databases,
        *,
        sample: bytes | str = b"sample",
    ) -> ScreenHits:
        r"""Screen an in-memory `Reads` batch against `dbs` and embed `reads` into [`ScreenHits`][kaptor.screen.ScreenHits]."""
        sample_b = sample.encode("utf-8") if isinstance(sample, str) else bytes(sample)
        if len(reads) == 0 or len(dbs.active_loci) == 0:
            return ScreenHits(reads=reads)
        q_seeds = dbs.seeder(reads)
        ec = self._effective_pseudoaligner(reads)(q_seeds, dbs.colored_seeds)
        return self._select_candidates(ec, dbs, sample=sample_b, reads=reads, q_seeds=q_seeds)

    def screen_batches(
        self,
        chunks: Iterable[Reads],
        dbs: Databases,
        *,
        sample: bytes | str = b"sample",
        keep_reads: bool = True,
    ) -> ScreenHits:
        r"""Stream `Reads` chunks through `Pseudoaligner` and coalesce `EquivalenceClasses` out-of-core."""
        sample_b = sample.encode("utf-8") if isinstance(sample, str) else bytes(sample)
        if len(dbs.active_loci) == 0:
            return ScreenHits.empty()
        seeder = dbs.seeder
        colored = dbs.colored_seeds
        ecs: list[EquivalenceClasses] = []
        kept_chunks: list[Reads] = []
        seed_chunks: list[Seeds[Any]] = []
        for chunk in chunks:
            if len(chunk) == 0:
                continue
            q_s = seeder(chunk)
            ecs.append(self._effective_pseudoaligner(chunk)(q_s, colored))
            if keep_reads:
                kept_chunks.append(chunk)
                seed_chunks.append(q_s)
        if not ecs:
            return ScreenHits.empty()
        merged_ec = ecs[0] if len(ecs) == 1 else EquivalenceClasses.merge(ecs)
        sieved = (
            Reads.empty()
            if not kept_chunks
            else (kept_chunks[0] if len(kept_chunks) == 1 else Reads.concat(kept_chunks))
        )
        merged_seeds = (
            None if not seed_chunks else (seed_chunks[0] if len(seed_chunks) == 1 else Seeds.concat(seed_chunks))
        )
        return self._select_candidates(merged_ec, dbs, sample=sample_b, reads=sieved, q_seeds=merged_seeds)
