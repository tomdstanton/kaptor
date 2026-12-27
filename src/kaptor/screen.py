r"""Fast candidate-locus screening from sequencing reads ([`ScreenHits`][kaptor.screen.ScreenHits] and [`ReadScreener`][kaptor.screen.ReadScreener]).

Matches read seeds against every active reference locus in [`Databases`][kaptor.db.Databases],
shortlists likely candidate loci across all active databases, and bundles the retained reads inside
`.bacz`-streamable [`ScreenHits`][kaptor.screen.ScreenHits] for downstream typing.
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
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import Reads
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
    r"""`.bacz`-streamable batch of shortlisted candidate loci paired with their pre-filtered `Reads`.

    Each row is one candidate locus ordered by ascending `locus_indices`. Embedding the pre-filtered
    `reads` lets `kaptor screen | kaptor type` pass candidates and reads together without re-reading
    the original FASTQ files.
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
        r"""Total number of read templates evaluated during candidate screening."""
        return int(self.query_meta[0]) if len(self.query_meta) >= 1 else 0

    @property
    def n_mapped(self) -> int:
        r"""Number of read templates matching at least one reference locus."""
        return int(self.query_meta[1]) if len(self.query_meta) >= 2 else 0

    @property
    def candidate_indices(self) -> Types.Int32Array:
        r"""Sorted 0-based global indices into `dbs.active_loci` shortlisted for locus typing."""
        return self.locus_indices


class ReadScreener(Pipeline[tuple[Reads, Databases], ScreenHits]):
    r"""Fast seed-based candidate-locus screener across all active databases.

    Matches read seeds against every reference locus in [`Databases`][kaptor.db.Databases],
    shortlists active candidates across single-isolate or mixed samples, and prunes off-target
    long reads that lack candidate seed matches before locus typing.

    Attributes:
        pseudoaligner: Configured `Pseudoaligner` matching read seeds against `Databases.colored_seeds`.
        solver: Proportion estimation backend (`"em"` or `"vb"`).
        min_rate: Minimum normalized seed rate required to promote a candidate locus.
        min_proportion: Minimum relative candidate proportion required for promotion.
        min_assigned_reads: Minimum compatible read templates required to retain a candidate.
        top_per_db: Maximum top sister loci retained per active database for detailed read mapping.
        long_min_seed_hits: Optional override for the minimum candidate seed hits required to retain
            a long read (`None` derives the threshold from `ErrorModel.ONT.min_seed_hits`).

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
        from baclib.seq.reads.models import Reads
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
    _LONG_SEED_DIVERGENCE: ClassVar[float] = 0.09

    pseudoaligner: Pseudoaligner = Pseudoaligner(min_fraction=0.5, min_hits=2, pair_mode="intersect")
    solver: DirichletModel.Solver = "em"
    min_rate: float = 1e-4
    min_proportion: float = 1e-3
    min_assigned_reads: float = 2.0
    top_per_db: int = 8
    long_min_seed_hits: int | None = None

    @staticmethod
    def _pack_bytes(items: list[bytes]) -> Types.BytesArray:
        if not items:
            return Types.EMPTY_BYTES
        arr = np.array(items, dtype="S")
        return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr

    def _resolved_long_min_seed_hits(self, dbs: Databases) -> int:
        if self.long_min_seed_hits is not None:
            return int(self.long_min_seed_hits)
        ont_div = ErrorModel.ONT.replace(sub_rate=ErrorModel.ONT.sub_rate + self._LONG_SEED_DIVERGENCE)
        return ont_div.min_seed_hits(self._LONG_SEED_LENGTH_FLOOR, dbs.seeder, recall=0.99)

    def _effective_pseudoaligner(self, reads: Reads, dbs: Databases) -> Pseudoaligner:
        if (
            len(reads) > 0
            and bool(reads.is_long_mask.all())
            and int(np.max(reads.lengths)) >= self._LONG_SEED_LENGTH_FLOOR
        ):
            target_hits = self._resolved_long_min_seed_hits(dbs)
            if self.pseudoaligner.min_hits < target_hits:
                return self.pseudoaligner.replace(min_hits=target_hits)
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
            np.int32(self._resolved_long_min_seed_hits(dbs)),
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
        ec = self._effective_pseudoaligner(reads, dbs)(q_seeds, dbs.colored_seeds)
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
            ecs.append(self._effective_pseudoaligner(chunk, dbs)(q_s, colored))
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
