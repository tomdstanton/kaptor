r"""Pure-`baclib` SoA containers, bitfields, and vectorized tools for ground-truth read simulation."""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar, Never, Self, final

import numpy as np
from baclib.bitfield import BitField, BitPacked
from baclib.client.ncbi import AssemblyLevel, AssemblyReports, AssemblyStatus, TaxonomyCheck
from baclib.hashing import KeyedBase, SplitMix64
from baclib.interval import Interval, Intervals, Strand
from baclib.pipeline import Tool
from baclib.seq.reads.models import ReadInfo, Reads
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types

from kaptor.db.models import Databases
from kaptor.pipeline import ReadIngestor


class AssemblyQcFlags(BitPacked, total_bits=16):
    r"""16-bit quality-control bitword evaluated per row of `AssemblyReports`."""

    COMPLETE = BitField(shift=0, width=1)
    CURRENT = BitField(shift=1, width=1)
    TAXONOMY_OK = BitField(shift=2, width=1)
    TYPICAL = BitField(shift=3, width=1)
    CHECKM_COMPLETENESS_OK = BitField(shift=4, width=1)
    CHECKM_CONTAM_OK = BitField(shift=5, width=1)
    REPLICON_COUNT_OK = BitField(shift=6, width=1)
    LENGTH_BOUNDS_OK = BitField(shift=7, width=1)

    ALL_PASS: ClassVar[int] = 0x00FF


class SerotypeCallFlags(BitPacked, total_bits=16):
    r"""16-bit status word packing typeability, problem bitmask, and locus piece count."""

    TYPEABLE = BitField(shift=0, width=1)
    PROBLEMS = BitField(shift=1, width=5)
    N_PIECES = BitField(shift=6, width=10)

    CLEAN: ClassVar[int] = (1 << 0) | (0 << 1) | (1 << 6)

    @classmethod
    def encode(cls, *, typeable: bool, problems: int, n_pieces: int) -> SerotypeCallFlags:
        r"""Pack scalar call attributes into a 16-bit `SerotypeCallFlags` word."""
        word = (
            cls.TYPEABLE.pack(int(bool(typeable)))
            | cls.PROBLEMS.pack(int(problems) & cls.PROBLEMS.max_val)
            | cls.N_PIECES.pack(min(max(int(n_pieces), 0), cls.N_PIECES.max_val))
        )
        return cls(word)

    @property
    def is_clean(self) -> bool:
        r"""Return `True` iff this word equals `CLEAN` (`typeable=1, problems=0, n_pieces=1`)."""
        return int(self) == self.CLEAN


class TruthGroup(View["TruthGroups"]):
    r"""Zero-copy cursor over one database selection group inside `TruthGroups`."""

    __slots__ = ()
    _batch: TruthGroups

    key: Column[bytes] = Column("keys", bytes)
    taxid: Column[int] = Column("taxids", int)

    def __init__(self, key: bytes, taxid: int, db_keywords: Sequence[bytes]) -> None:
        dbs = [bytes(d) for d in db_keywords]
        self._bind_batch(
            TruthGroups(
                keys=np.array([bytes(key)], dtype="S"),
                taxids=np.array([int(taxid)], dtype=np.int32),
                db_keywords=np.array(dbs, dtype="S") if dbs else Types.EMPTY_BYTES,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.array([len(dbs)], dtype=np.int32),
            ),
            0,
        )

    @property
    def db_keywords(self) -> Types.BytesArray:
        r"""Zero-copy slice of database keyword bytes belonging to this group."""
        off = int(self._batch.offsets[self._index])
        return self._batch.db_keywords[off : off + int(self._batch.lengths[self._index])]


class TruthGroups(RaggedBatch[TruthGroup], KeyedBase):
    r"""Keyed `RaggedBatch` mapping selection group keys to NCBI TaxIDs and database keywords."""

    _key_field: ClassVar[str] = "keys"
    _ragged_fields: ClassVar[tuple[str, ...]] = ("db_keywords",)
    _view_type: ClassVar[type[Any] | None] = TruthGroup

    keys: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    taxids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    db_keywords: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)

    @classmethod
    def default(cls) -> Self:
        r"""Build the canonical 4-group panel (`kpsc`, `kosc`, `ab`, `ecoli_kps`)."""
        specs: tuple[tuple[bytes, int, tuple[bytes, ...]], ...] = (
            (b"kpsc", 573, (b"kpsc_k", b"kpsc_o")),
            (b"kosc", 571, (b"kosc_k", b"kosc_o")),
            (b"ab", 470, (b"ab_k", b"ab_o")),
            (b"ecoli_kps", 562, (b"ecoli_kps",)),
        )
        flat_dbs = [db for _, _, dbs in specs for db in dbs]
        lens = np.array([len(dbs) for _, _, dbs in specs], dtype=np.int32)
        return cls(
            keys=np.array([k for k, _, _ in specs], dtype="S"),
            taxids=np.array([t for _, t, _ in specs], dtype=np.int32),
            db_keywords=np.array(flat_dbs, dtype="S"),
            offsets=cls.lengths_to_offsets(lens),
            lengths=lens,
        )


class SerotypeResult(View["SerotypeResults"]):
    r"""Zero-copy cursor over one assembly-level typing call inside `SerotypeResults`."""

    __slots__ = ()
    _batch: SerotypeResults

    genome: Column[bytes] = Column("genomes", bytes)
    db_keyword: Column[bytes] = Column("db_keywords", bytes)
    locus: Column[bytes] = Column("loci", bytes)
    type_name: Column[bytes] = Column("types", bytes)
    contig: Column[bytes] = Column("contigs", bytes)
    identity: Column[float] = Column("identities", float)
    coverage: Column[float] = Column("coverages", float)
    score: Column[float] = Column("scores", float)
    flag: Column[SerotypeCallFlags] = Column("flags", lambda v: SerotypeCallFlags(int(v)))

    def __init__(
        self,
        genome: bytes,
        db_keyword: bytes,
        locus: bytes = b"",
        *,
        type_name: bytes = b"",
        contig: bytes = b"",
        start: int = 0,
        end: int = 0,
        strand: Strand | int = Strand.UNSTRANDED,
        identity: float = 0.0,
        coverage: float = 0.0,
        score: float = 0.0,
        flag: SerotypeCallFlags | int = 0,
    ) -> None:
        self._bind_row(
            genomes=bytes(genome),
            db_keywords=bytes(db_keyword),
            loci=bytes(locus),
            types=bytes(type_name),
            contigs=bytes(contig),
            intervals=Intervals(
                starts=np.array([int(start)], dtype=np.int32),
                ends=np.array([int(end)], dtype=np.int32),
                strands=np.array([int(Strand(int(strand)))], dtype=np.int8),
            ),
            identities=float(identity),
            coverages=float(coverage),
            scores=float(score),
            flags=int(flag),
        )

    @property
    def interval(self) -> Interval:
        r"""Zero-copy 0-based `[start, end)` locus coordinate view on `contig`."""
        return self._batch.intervals[self._index]


class SerotypeResults(Batch[SerotypeResult]):
    r"""`.bacz`-serializable SoA batch of reference assembly typing results."""

    _view_type: ClassVar[type[Any] | None] = SerotypeResult

    genomes: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_keywords: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    loci: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    types: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    contigs: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    intervals: Intervals = field(default_factory=Intervals.empty)
    identities: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    coverages: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    scores: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    flags: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)

    @property
    def is_clean(self) -> Types.BoolArray:
        r"""Boolean mask flagging rows with `typeable=1`, `problems=0`, and `n_pieces=1`."""
        return self.flags == np.uint16(SerotypeCallFlags.CLEAN)


class GenomeTruth(View["GenomeTruths"]):
    r"""Zero-copy cursor over one selected ground-truth circular genome inside `GenomeTruths`."""

    __slots__ = ()
    _batch: GenomeTruths

    group: Column[bytes] = Column("groups", bytes)
    accession: Column[bytes] = Column("accessions", bytes)
    taxid: Column[int] = Column("taxids", int)
    n_replicons: Column[int] = Column("n_replicons", int)
    total_length: Column[int] = Column("total_lengths", int)
    read_slot: Column[int] = Column("read_slots", int)
    illumina_depth: Column[float] = Column("illumina_depths", float)
    ont_depth: Column[float] = Column("ont_depths", float)
    seed: Column[int] = Column("seeds", int)

    def __init__(
        self,
        group: bytes,
        accession: bytes,
        taxid: int,
        *,
        n_replicons: int = 1,
        total_length: int = 0,
        illumina_depth: float = 40.0,
        ont_depth: float = 30.0,
        seed: int = 42,
        calls: SerotypeResults | None = None,
        illumina_reads: Reads | None = None,
        ont_reads: Reads | None = None,
    ) -> None:
        c = SerotypeResults.empty() if calls is None else calls
        ill = Reads.empty() if illumina_reads is None else illumina_reads
        ont = Reads.empty() if ont_reads is None else ont_reads
        self._bind_batch(
            GenomeTruths(
                groups=np.array([bytes(group)], dtype="S"),
                accessions=np.array([bytes(accession)], dtype="S"),
                taxids=np.array([int(taxid)], dtype=np.int32),
                n_replicons=np.array([int(n_replicons)], dtype=np.uint16),
                total_lengths=np.array([int(total_length)], dtype=np.int64),
                read_slots=np.zeros(1, dtype=np.uint32),
                illumina_depths=np.array([float(illumina_depth)], dtype=np.float32),
                ont_depths=np.array([float(ont_depth)], dtype=np.float32),
                seeds=np.array([int(seed)], dtype=np.uint64),
                calls=c,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.array([len(c)], dtype=np.int32),
                illumina_reads=ill,
                illumina_offsets=np.zeros(1, dtype=np.int32),
                illumina_lengths=np.array([len(ill)], dtype=np.int32),
                ont_reads=ont,
                ont_offsets=np.zeros(1, dtype=np.int32),
                ont_lengths=np.array([len(ont)], dtype=np.int32),
            ),
            0,
        )

    @property
    def calls(self) -> SerotypeResults:
        r"""Zero-copy `SerotypeResults` slice owned by this ground-truth genome."""
        off = int(self._batch.offsets[self._index])
        return self._batch.calls[off : off + int(self._batch.lengths[self._index])]

    @property
    def illumina_reads(self) -> Reads:
        r"""Zero-copy Bloom-sieved paired-end Illumina `Reads` slice for this genome."""
        return self._batch.reads_for_genome(self._index, long_reads=False)

    @property
    def ont_reads(self) -> Reads:
        r"""Zero-copy Bloom-sieved long ONT `Reads` slice for this genome."""
        return self._batch.reads_for_genome(self._index, long_reads=True)


class GenomeTruths(RaggedBatch[GenomeTruth], KeyedBase):
    r"""Single-archive `.bacz` ground-truth corpus embedding `SerotypeResults` and sieved `Reads`."""

    _key_field: ClassVar[str] = "accessions"
    _ragged_fields: ClassVar[tuple[str, ...]] = ("calls",)
    _shared_fields: ClassVar[tuple[str, ...]] = (
        "illumina_reads",
        "illumina_offsets",
        "illumina_lengths",
        "ont_reads",
        "ont_offsets",
        "ont_lengths",
    )
    _view_type: ClassVar[type[Any] | None] = GenomeTruth

    groups: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    accessions: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    taxids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    n_replicons: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    total_lengths: Types.Int64Array = field(default_factory=lambda: Types.EMPTY_I64)
    read_slots: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    illumina_depths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    ont_depths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    seeds: Types.UInt64Array = field(default_factory=lambda: Types.EMPTY_U64)
    calls: SerotypeResults = field(default_factory=SerotypeResults.empty)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    illumina_reads: Reads = field(default_factory=Reads.empty)
    illumina_offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    illumina_lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    ont_reads: Reads = field(default_factory=Reads.empty)
    ont_offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    ont_lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)

    def reads_for_genome(self, index: int, *, long_reads: bool = False) -> Reads:
        r"""Return the zero-copy `Reads` slice bound to row `index` via its `read_slots` cursor."""
        slot = int(self.read_slots[index])
        if long_reads:
            offs, lens, tape = self.ont_offsets, self.ont_lengths, self.ont_reads
        else:
            offs, lens, tape = self.illumina_offsets, self.illumina_lengths, self.illumina_reads
        if slot < 0 or slot >= len(offs) or len(tape) == 0:
            return Reads.empty()
        off = int(offs[slot])
        ln = int(lens[slot])
        return Reads.empty() if ln <= 0 else tape[off : off + ln]


class AssemblyQcFilter(Tool[AssemblyReports, AssemblyReports]):
    r"""Vectorized bitfield quality filter over `AssemblyReports` batches."""

    streamable: ClassVar[bool] = False

    min_checkm: float = 98.0
    max_contam: float = 2.0
    max_replicons: int = 12
    length_quantiles: tuple[float, float] = (0.05, 0.95)
    min_quantile_pool: int = 10

    def evaluate_flags(self, reps: AssemblyReports) -> Types.UInt16Array:
        r"""Evaluate all 8 `AssemblyQcFlags` bits vectorized across every row of `reps`."""
        n = len(reps)
        if n == 0:
            return Types.EMPTY_U16
        c_complete = reps.assembly_levels == np.uint8(AssemblyLevel.COMPLETE_GENOME)
        c_current = reps.assembly_statuses == np.uint8(AssemblyStatus.CURRENT)
        c_tax = reps.taxonomy_checks == np.uint8(TaxonomyCheck.OK)
        c_typical = ~reps.is_atypical
        c_checkm = reps.checkm_completeness >= np.float32(self.min_checkm)
        c_contam = reps.checkm_contamination <= np.float32(self.max_contam)
        c_rep = (reps.contig_counts >= 1) & (reps.contig_counts <= self.max_replicons)
        c_len = np.ones(n, dtype=np.bool_)

        q_lo, q_hi = self.length_quantiles
        for tid in np.unique(reps.ncbi_taxids):
            in_tid = reps.ncbi_taxids == tid
            pool_mask = in_tid & c_complete & c_current & (reps.total_lengths > 0)
            if int(np.count_nonzero(pool_mask)) >= self.min_quantile_pool:
                lo, hi = np.quantile(reps.total_lengths[pool_mask], (q_lo, q_hi))
                lens_tid = reps.total_lengths[in_tid]
                c_len[in_tid] = (lens_tid >= lo) & (lens_tid <= hi)

        flags = np.zeros(n, dtype=np.uint16)
        for cond, bf in (
            (c_complete, AssemblyQcFlags.COMPLETE),
            (c_current, AssemblyQcFlags.CURRENT),
            (c_tax, AssemblyQcFlags.TAXONOMY_OK),
            (c_typical, AssemblyQcFlags.TYPICAL),
            (c_checkm, AssemblyQcFlags.CHECKM_COMPLETENESS_OK),
            (c_contam, AssemblyQcFlags.CHECKM_CONTAM_OK),
            (c_rep, AssemblyQcFlags.REPLICON_COUNT_OK),
            (c_len, AssemblyQcFlags.LENGTH_BOUNDS_OK),
        ):
            flags |= cond.astype(np.uint16) << np.uint16(bf.shift)
        return flags

    def __call__(self, reps: AssemblyReports) -> AssemblyReports:
        r"""Return only rows where every `AssemblyQcFlags` criterion bit is set."""
        if len(reps) == 0:
            return AssemblyReports.empty()
        return reps[self.evaluate_flags(reps) == np.uint16(AssemblyQcFlags.ALL_PASS)]


class DiversityPicker(Tool[SerotypeResults, SerotypeResults]):
    r"""Greedy maximum-coverage selector choosing clean genomes with distinct `(db, locus)` calls."""

    streamable: ClassVar[bool] = False

    required_dbs: tuple[bytes, ...] = ()
    n_pick: int = 2

    def __call__(self, results: SerotypeResults) -> SerotypeResults:
        r"""Select up to `n_pick` clean genomes maximizing unseen `(db_keyword, locus)` pairs."""
        if len(results) == 0 or self.n_pick <= 0:
            return SerotypeResults.empty()
        mask = results.is_clean
        if self.required_dbs:
            req_arr = np.array(self.required_dbs, dtype="S")
            mask = mask & np.isin(results.db_keywords, req_arr)
        clean = results[mask]
        if len(clean) == 0:
            return SerotypeResults.empty()

        req_set = frozenset(self.required_dbs)
        genomes_list = clean.genomes.tolist()
        dbs_list = clean.db_keywords.tolist()
        loci_list = clean.loci.tolist()

        by_genome: dict[bytes, dict[bytes, int]] = {}
        invalid_genomes: set[bytes] = set()
        for idx, (g_b, db_b) in enumerate(zip(genomes_list, dbs_list, strict=True)):
            g_map = by_genome.setdefault(g_b, {})
            if db_b in g_map:
                invalid_genomes.add(g_b)
            else:
                g_map[db_b] = idx

        candidates: list[tuple[bytes, dict[bytes, int], frozenset[tuple[bytes, bytes]]]] = []
        for g_b, g_map in by_genome.items():
            if g_b in invalid_genomes:
                continue
            if req_set and frozenset(g_map.keys()) != req_set:
                continue
            pairs = frozenset((db_b, loci_list[row_idx]) for db_b, row_idx in g_map.items())
            candidates.append((g_b, g_map, pairs))

        if not candidates:
            return SerotypeResults.empty()

        covered: set[tuple[bytes, bytes]] = set()
        chosen_indices: list[int] = []
        remaining = list(candidates)
        while remaining and len(chosen_indices) < self.n_pick * max(len(req_set), 1):
            best_pos = max(range(len(remaining)), key=lambda i: len(remaining[i][2] - covered))
            _, g_map, pairs = remaining.pop(best_pos)
            covered.update(pairs)
            if self.required_dbs:
                chosen_indices.extend(g_map[db_b] for db_b in self.required_dbs)
            else:
                chosen_indices.extend(g_map.values())
            if len(chosen_indices) >= self.n_pick and not self.required_dbs:
                break
            if self.required_dbs and len(chosen_indices) >= self.n_pick * len(self.required_dbs):
                break

        return clean[np.array(chosen_indices, dtype=np.int32)]


class BloomReadSiever(Tool[tuple[Reads, Databases], Reads]):
    r"""Vectorized in-memory multi-database Bloom read sieve matching `ReadIngestor` thresholds."""

    streamable: ClassVar[bool] = True

    fpr: float = 0.0001

    def __call__(self, reads: Reads, dbs: Databases) -> Reads:
        r"""Retain read templates (keeping intact `(R1, R2)` pairs) hitting `dbs.bloom_filter()`."""
        if len(reads) == 0:
            return Reads.empty()
        seeder = dbs.seeder
        bloom = dbs.bloom_filter(fpr=self.fpr)
        seeds = seeder(reads)
        s, e = seeds.active_bounds
        if e <= s:
            return Reads.empty()
        hits = bloom(seeds.hashes[s:e])
        counts = np.bincount(seeds.segment_ids, weights=hits.astype(np.int32), minlength=len(reads))
        is_long = bool(reads.is_long_mask.any() and reads.n_pairs == 0)
        min_hits = ReadIngestor()._effective_bloom_hits(seeder, is_long=is_long)
        return reads.select_templates(counts >= min_hits)


@final
class MixtureSampler:
    r"""Deterministic template-preserving read subsampler and metagenomic mixture builder."""

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        raise TypeError("MixtureSampler is a static namespace and cannot be instantiated.")

    @classmethod
    def subsample_reads(cls, reads: Reads, *, frac: float, seed: int = 42) -> Reads:
        r"""Subsample `frac` of physical templates from `reads` while preserving intact `(R1, R2)` pairs."""
        if len(reads) == 0 or frac <= 0.0:
            return Reads.empty()
        if frac >= 1.0:
            return reads
        rng = np.random.default_rng(int(SplitMix64.seed_u64(int(seed) & 0xFFFFFFFFFFFFFFFF)))
        if reads.n_pairs > 0:
            starts = np.flatnonzero(ReadInfo.intact_pair_starts(reads.infos)).astype(np.int32)
            if len(starts) == 0:
                return Reads.empty()
            k = max(1, min(len(starts), int(round(float(frac) * len(starts)))))
            chosen = np.sort(rng.choice(starts, size=k, replace=False)).astype(np.int32)
            return reads.select_templates(chosen)
        k = max(1, min(len(reads), int(round(float(frac) * len(reads)))))
        chosen = np.sort(rng.choice(len(reads), size=k, replace=False)).astype(np.int32)
        return reads[chosen]

    @classmethod
    def sample_genome(
        cls,
        genome: GenomeTruth,
        *,
        depth: float,
        long_reads: bool = False,
        seed: int = 42,
    ) -> Reads:
        r"""Downsample `genome`'s baseline reads to target fold-depth `depth`."""
        base_depth = float(genome.ont_depth if long_reads else genome.illumina_depth)
        reads = genome.ont_reads if long_reads else genome.illumina_reads
        if base_depth <= 0.0 or depth <= 0.0:
            return Reads.empty()
        return cls.subsample_reads(reads, frac=float(depth) / base_depth, seed=seed)

    @classmethod
    def mix(
        cls,
        components: Sequence[tuple[GenomeTruth, float]],
        *,
        long_reads: bool = False,
        seed: int = 42,
    ) -> Reads:
        r"""Subsample and concatenate multiple `(GenomeTruth, target_depth)` components into one `Reads` batch."""
        parts: list[Reads] = []
        for idx, (genome, depth) in enumerate(components):
            sub = cls.sample_genome(
                genome,
                depth=depth,
                long_reads=long_reads,
                seed=(int(seed) ^ ((idx + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF,
            )
            if len(sub) > 0:
                parts.append(sub)
        if not parts:
            return Reads.empty()
        return parts[0] if len(parts) == 1 else Reads.concat(parts)
