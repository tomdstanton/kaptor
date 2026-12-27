r"""Read-based locus typing, mixed-strain proportion estimation, and gene QC ([`LocusCalls`][kaptor.typing.LocusCalls] and [`LocusTyper`][kaptor.typing.LocusTyper]).

Maps reads against shortlisted candidate loci, estimates locus depths and relative proportions in
single or mixed samples, checks per-gene coverage, operon continuity, structural breaks, and
translated protein integrity, and saves matching reads onto [`LocusCalls`][kaptor.typing.LocusCalls]
for optional downstream [`LocusAssembler`][kaptor.assemble.LocusAssembler] assembly.
"""

from dataclasses import field
from enum import IntEnum, IntFlag, auto
from typing import Any, ClassVar, Literal, Never, final

import numpy as np
from baclib.interval import Intervals
from baclib.math.decomposition import DirichletModel
from baclib.pipeline import Pipeline
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.alphabet import GeneticCode
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadChemistry, ReadInfo, Reads
from baclib.seq.variants import Variants
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types

from kaptor.db import Databases, Loci
from kaptor.screen import ReadScreener, ScreenHits


class GeneState(IntEnum):
    r"""Mutually exclusive integrity classification for an expected locus CDS."""

    NORMAL = 0
    PARTIAL = 1
    TRUNCATED = 2
    NOVEL = 3
    MISSING = 4


class TypingProblem(IntFlag):
    r"""Symbolic bitflags describing structural or sequence issues on a locus call."""

    NONE = 0
    FRAGMENTED = auto()
    UNEXPECTED_GENES = auto()
    MISSING_GENES = auto()
    NOVEL_GENES = auto()
    TRUNCATED_GENES = auto()
    BREAKPOINTS = auto()


@final
class ProblemFormat:
    r"""Static formatter mapping [`TypingProblem`][kaptor.typing.TypingProblem] bitmasks to compact ASCII codes."""

    FLAG_SYMBOLS: ClassVar[tuple[tuple[int, bytes], ...]] = (
        (int(TypingProblem.FRAGMENTED), b"?"),
        (int(TypingProblem.MISSING_GENES), b"-"),
        (int(TypingProblem.UNEXPECTED_GENES), b"+"),
        (int(TypingProblem.NOVEL_GENES), b"*"),
        (int(TypingProblem.TRUNCATED_GENES), b"!"),
        (int(TypingProblem.BREAKPOINTS), b"~"),
    )

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        r"""Reject instantiation of this static namespace."""
        raise TypeError("ProblemFormat is a static namespace and cannot be instantiated.")

    @classmethod
    def to_symbols(cls, mask: int | TypingProblem, n_pieces: int | None = None) -> bytes:
        r"""Render a `TypingProblem` bitmask into symbolic ASCII bytes (`?`, `-`, `+`, `*`, `!`, `~`)."""
        val = int(mask)
        if val == 0:
            return b""
        parts: list[bytes] = []
        for flag, sym in cls.FLAG_SYMBOLS:
            if val & flag:
                if flag == int(TypingProblem.FRAGMENTED) and n_pieces is not None and n_pieces > 1:
                    parts.append(b"?%d" % int(n_pieces))
                else:
                    parts.append(sym)
        return b"".join(parts)


class GeneCall(View["GeneCalls"]):
    r"""Zero-copy cursor over one expected CDS evaluation inside [`GeneCalls`][kaptor.typing.GeneCalls]."""

    __slots__ = ()
    _batch: GeneCalls

    gene_id: Column[bytes] = Column("gene_ids", bytes)
    gene_cluster: Column[bytes] = Column("gene_clusters", bytes)
    gene_position: Column[int] = Column("gene_positions", int)
    state: Column[GeneState] = Column("states", lambda v: GeneState(int(v)))
    mean_depth: Column[float] = Column("mean_depths", float)
    breadth: Column[float] = Column("breadths", float)
    protein_identity: Column[float] = Column("protein_identities", float)
    retained_fraction: Column[float] = Column("retained_fractions", float)
    lof_fraction: Column[float] = Column("lof_fractions", float)

    def __init__(
        self,
        gene_id: bytes,
        *,
        gene_cluster: bytes = b"",
        gene_position: int = 1,
        state: GeneState = GeneState.NORMAL,
        mean_depth: float = 0.0,
        breadth: float = 0.0,
        protein_identity: float = 0.0,
        retained_fraction: float = 0.0,
        lof_fraction: float = 0.0,
    ) -> None:
        gid = bytes(gene_id)
        cls_b = bytes(gene_cluster)
        self._bind_batch(
            GeneCalls(
                gene_ids=np.array([gid], dtype=f"|S{max(len(gid), 1)}"),
                gene_clusters=np.array([cls_b], dtype=f"|S{max(len(cls_b), 1)}"),
                gene_positions=np.array([int(gene_position)], dtype=np.uint16),
                states=np.array([int(state)], dtype=np.uint8),
                mean_depths=np.array([float(mean_depth)], dtype=np.float32),
                breadths=np.array([float(breadth)], dtype=np.float32),
                protein_identities=np.array([float(protein_identity)], dtype=np.float32),
                retained_fractions=np.array([float(retained_fraction)], dtype=np.float32),
                lof_fractions=np.array([float(lof_fraction)], dtype=np.float32),
            ),
            0,
        )


class GeneCalls(Batch[GeneCall]):
    r"""[Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch of per-CDS coverage, identity, and functional integrity calls."""

    _view_type: ClassVar[type[Any] | None] = GeneCall

    gene_ids: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    gene_clusters: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    gene_positions: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    states: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    mean_depths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    breadths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    protein_identities: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    retained_fractions: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    lof_fractions: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)


class LocusCall(View["LocusCalls"]):
    r"""Zero-copy cursor over one typed locus call inside [`LocusCalls`][kaptor.typing.LocusCalls]."""

    __slots__ = ()
    _batch: LocusCalls

    sample: Column[bytes] = Column("samples", bytes)
    db_keyword: Column[bytes] = Column("db_keywords", bytes)
    db_name: Column[bytes] = Column("db_names", bytes)
    db_version: Column[bytes] = Column("db_versions", bytes)
    db_organism: Column[bytes] = Column("db_organisms", bytes)
    db_taxon: Column[int] = Column("db_taxa", int)
    locus_index: Column[int] = Column("locus_indices", int)
    locus: Column[bytes] = Column("loci", bytes)
    type_name: Column[bytes] = Column("types", bytes)
    typeable: Column[bool] = Column("typeable", bool)
    problem: Column[TypingProblem] = Column("problems", lambda v: TypingProblem(int(v)))
    problem_symbols: Column[bytes] = Column("problem_symbols", bytes)
    n_pieces: Column[int] = Column("n_pieces", int)
    n_breakpoints: Column[int] = Column("n_breakpoints", int)
    depth: Column[float] = Column("depths", float)
    rate: Column[float] = Column("rates", float)
    scheme_proportion: Column[float] = Column("scheme_proportions", float)
    sample_proportion: Column[float] = Column("sample_proportions", float)
    assigned_reads: Column[float] = Column("assigned_reads", float)
    exclusive_reads: Column[float] = Column("exclusive_reads", float)
    completeness: Column[float] = Column("completeness", float)
    percent_coverage: Column[float] = Column("percent_coverages", float)
    percent_identity: Column[float] = Column("percent_identities", float)
    expected_genes_found: Column[int] = Column("expected_genes_found", int)
    expected_genes_total: Column[int] = Column("expected_genes_total", int)

    def __init__(
        self,
        sample: bytes,
        db_keyword: bytes,
        locus: bytes,
        *,
        db_name: bytes = b"",
        db_version: bytes = b"",
        db_organism: bytes = b"",
        db_taxon: int = 0,
        locus_index: int = 0,
        type_name: bytes = b"",
        typeable: bool = True,
        problem: TypingProblem = TypingProblem.NONE,
        n_pieces: int = 1,
        n_breakpoints: int = 0,
        depth: float = 0.0,
        rate: float = 0.0,
        scheme_proportion: float = 1.0,
        sample_proportion: float = 1.0,
        assigned_reads: float = 0.0,
        exclusive_reads: float = 0.0,
        completeness: float = 1.0,
        percent_coverage: float = 100.0,
        percent_identity: float = 100.0,
        expected_genes_found: int = 0,
        expected_genes_total: int = 0,
        gene_calls: GeneCalls | None = None,
    ) -> None:
        gc = GeneCalls.empty() if gene_calls is None else gene_calls
        s1 = LocusCalls._scalar_bytes
        syms = ProblemFormat.to_symbols(problem, n_pieces=n_pieces)
        self._bind_batch(
            LocusCalls(
                samples=s1(sample),
                db_keywords=s1(db_keyword),
                db_names=s1(db_name),
                db_versions=s1(db_version),
                db_organisms=s1(db_organism),
                db_taxa=np.array([int(db_taxon)], dtype=np.uint32),
                locus_indices=np.array([int(locus_index)], dtype=np.int32),
                loci=s1(locus),
                types=s1(type_name),
                typeable=np.array([bool(typeable)], dtype=np.bool_),
                problems=np.array([int(problem)], dtype=np.uint8),
                problem_symbols=s1(syms),
                n_pieces=np.array([int(n_pieces)], dtype=np.uint16),
                n_breakpoints=np.array([int(n_breakpoints)], dtype=np.uint16),
                depths=np.array([float(depth)], dtype=np.float32),
                rates=np.array([float(rate)], dtype=np.float64),
                scheme_proportions=np.array([float(scheme_proportion)], dtype=np.float32),
                sample_proportions=np.array([float(sample_proportion)], dtype=np.float32),
                assigned_reads=np.array([float(assigned_reads)], dtype=np.float64),
                exclusive_reads=np.array([float(exclusive_reads)], dtype=np.float64),
                completeness=np.array([float(completeness)], dtype=np.float32),
                percent_coverages=np.array([float(percent_coverage)], dtype=np.float32),
                percent_identities=np.array([float(percent_identity)], dtype=np.float32),
                expected_genes_found=np.array([int(expected_genes_found)], dtype=np.uint16),
                expected_genes_total=np.array([int(expected_genes_total)], dtype=np.uint16),
                gene_calls=gc,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.array([len(gc)], dtype=np.int32),
            ),
            0,
        )

    @property
    def gene_calls(self) -> GeneCalls:
        r"""Zero-copy [`GeneCalls`][kaptor.typing.GeneCalls] slice for this locus call."""
        off = int(self._batch.offsets[self._index])
        return self._batch.gene_calls[off : off + int(self._batch.lengths[self._index])]

    @property
    def recruited_reads(self) -> Reads:
        r"""Zero-copy contiguous slice of recruited template+mate `Reads` assigned to this call."""
        return self._batch.reads_for_call(self._index)


class LocusCalls(RaggedBatch[LocusCall]):
    r"""`.bacz`-streamable `RaggedBatch` of quantitative locus calls, per-gene metrics, and recruited `Reads`.

    Embeds posterior-recruited template+mate `Reads` (keyed by `recruited_locus_indices`) so
    `kaptor type | kaptor assemble` runs strictly one `.bacz` stream in, one `.bacz` stream out
    while preserving intact `(R1, R2)` `PAIR_TAG` pairing across arbitrary call slices.
    """

    _ragged_fields: ClassVar[tuple[str, ...]] = ("gene_calls",)
    _shared_fields: ClassVar[tuple[str, ...]] = (
        "recruited_reads",
        "recruited_locus_indices",
        "recruited_offsets",
        "recruited_lengths",
    )
    _view_type: ClassVar[type[Any] | None] = LocusCall

    samples: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_keywords: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_versions: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_organisms: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_taxa: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    locus_indices: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    loci: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    types: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    typeable: Types.BoolArray = field(default_factory=lambda: Types.EMPTY_BOOL)
    problems: Types.UInt8Array = field(default_factory=lambda: Types.EMPTY_U8)
    problem_symbols: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    n_pieces: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    n_breakpoints: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    depths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    rates: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    scheme_proportions: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    sample_proportions: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    assigned_reads: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    exclusive_reads: Types.Float64Array = field(default_factory=lambda: Types.EMPTY_F64)
    completeness: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    percent_coverages: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    percent_identities: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    expected_genes_found: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    expected_genes_total: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    gene_calls: GeneCalls = field(default_factory=GeneCalls.empty)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    recruited_reads: Reads = field(default_factory=Reads.empty)
    recruited_locus_indices: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    recruited_offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    recruited_lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)

    @staticmethod
    def _scalar_bytes(val: bytes | str) -> Types.BytesArray:
        raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        return np.array([raw], dtype=f"|S{max(len(raw), 1)}")

    def reads_for_call(self, call_index: int) -> Reads:
        r"""Return the zero-copy recruited template+mate `Reads` slice belonging to `self[call_index]`."""
        if len(self.recruited_reads) == 0 or len(self.recruited_locus_indices) == 0:
            return Reads.empty()
        loc_idx = int(self.locus_indices[call_index])
        hits = np.flatnonzero(self.recruited_locus_indices == loc_idx)
        if len(hits) == 0:
            return Reads.empty()
        slot = int(hits[0])
        off = int(self.recruited_offsets[slot])
        ln = int(self.recruited_lengths[slot])
        return Reads.empty() if ln <= 0 else self.recruited_reads[off : off + ln]


class LocusTyper(Pipeline[tuple[Reads, Databases], LocusCalls]):
    r"""Multi-database read locus typer and mixed-strain abundance estimator.

    Maps reads against shortlisted candidate loci, resolves shared flanking reads to estimate each
    locus's depth and relative proportion, evaluates gene coverage, operon linkage, breakpoints,
    and protein sequence integrity, and collects the matching reads onto
    [`LocusCalls`][kaptor.typing.LocusCalls].

    Attributes:
        screener: [`ReadScreener`][kaptor.screen.ReadScreener] that shortlists candidate loci.
        mapper: Paired and long-read `ReadMapper` used to align reads to candidates.
        protein_aligner: `PairwiseAligner` comparing translated genes to reference proteins.
        solver: Proportion estimation backend (`"em"` or `"vb"`).
        bic_prune: Whether to prune spurious mosaic candidates via model selection.
        min_weight: Minimum local abundance weight kept during mixture pruning.
        min_depth: Minimum depth required to count a coding position as covered.
        min_gene_breadth: Minimum fraction of a gene covered to mark it present.
        min_completeness: Minimum fraction of expected genes required for a `Typeable` call.
        truncation_threshold: Minimum retained protein length fraction before flagging `!`.
        allow_below_threshold: Whether calls with novel (`*`) expected genes remain `Typeable`.
        recruit_min_weight: Minimum read assignment weight to keep a read for locus assembly.
        error_model: Platform `ErrorModel`, `"empirical"` (fits `ErrorModel.from_alignments` on
            single-platform runs and uses per-read `"auto"` on hybrid runs), `"auto"`, or `None`.

    References:
        - Wyres, K. L., et al. (2016). Identification of Klebsiella capsule synthesis loci from
          whole genome data. *Microbial Genomics*, 2(12), e000102.
        - Lam, M. M. C., et al. (2022). Kaptive 2.0: updated capsule and lipopolysaccharide locus
          typing for the Klebsiella pneumoniae species complex. *Microbial Genomics*, 8(3), 000800.

    Examples:
        Type reads directly from saved [`ScreenHits`][kaptor.screen.ScreenHits] against installed databases:

        ```python
        from baclib.io.auto import BioIO
        from kaptor.db import DatabaseManager
        from kaptor.screen import ScreenHits
        from kaptor.typing import LocusTyper

        dbs = DatabaseManager.resolve()
        hits = BioIO.read("screen.bacz", ScreenHits)
        calls = LocusTyper().type_screened(hits, dbs)
        assert len(calls) > 0
        ```
    """

    streamable: ClassVar[bool] = False
    _PARTIAL_BREADTH_FLOOR: ClassVar[float] = 0.10
    _PARTIAL_COMPLETENESS_FLOOR: ClassVar[float] = 0.25
    _JUNCTION_MIN_LOCUS_DEPTH: ClassVar[float] = 5.0
    _INTERGENIC_TILE_BP: ClassVar[int] = 150
    _BREAKPOINT_CLIP_FRACTION: ClassVar[float] = 0.50
    _SHADOW_COMPLETE_FLOOR: ClassVar[float] = 0.90
    _SHADOW_AA_IDENTITY: ClassVar[float] = 60.0

    screener: ReadScreener = ReadScreener()
    mapper: ReadMapper = ReadMapper(
        min_aln_score=30,
        secondary_ratio=0.8,
        softmax_temp=4.0,
        mate_rescue=True,
        split_reads=True,
    )
    protein_aligner: PairwiseAligner = PairwiseAligner(emit_cigar=True)
    solver: DirichletModel.Solver = "em"
    bic_prune: bool = True
    min_weight: float = 0.01
    min_depth: float = 1.0
    min_gene_breadth: float = 0.5
    min_completeness: float = 0.5
    truncation_threshold: float = 0.95
    allow_below_threshold: bool = False
    recruit_min_weight: float = 0.05
    error_model: ErrorModel | Literal["auto", "empirical"] | None = "empirical"

    @staticmethod
    def _ensure_chemistry(reads: Reads) -> Reads:
        if len(reads) == 0:
            return reads
        unk_mask = ReadInfo.CHEMISTRY.extract_array(reads.infos) == np.uint32(0)
        if not bool(np.any(unk_mask)):
            return reads
        chem_bits = np.where(
            reads.is_long_mask,
            np.uint32(ReadInfo.CHEMISTRY.pack(int(ReadChemistry.ONT))),
            np.uint32(ReadInfo.CHEMISTRY.pack(int(ReadChemistry.ILLUMINA))),
        )
        return reads.replace(infos=np.where(unk_mask, reads.infos | chem_bits, reads.infos))

    @staticmethod
    def _pack_bytes(items: list[bytes]) -> Types.BytesArray:
        if not items:
            return Types.EMPTY_BYTES
        arr = np.array(items, dtype="S")
        return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr

    def _prune_homologous_shadows(
        self,
        retained_evals: list[dict[str, Any]],
        cand_loci: Loci,
    ) -> list[dict[str, Any]]:
        by_db: dict[int, list[dict[str, Any]]] = {}
        for ev in retained_evals:
            by_db.setdefault(ev["db_idx"], []).append(ev)
        kept: list[dict[str, Any]] = []
        for group in by_db.values():
            if len(group) == 1:
                kept.extend(group)
                continue
            ordered = sorted(group, key=lambda e: (-e["completeness"], -e["rate"]))
            accepted: list[dict[str, Any]] = []
            acc_prot_idx: list[int] = []
            for ev in ordered:
                q_idx = [ev["g_off"] + j for j in range(ev["g_len"]) if bool(ev["found_mask"][j])]
                has_dom = any(
                    a["completeness"] >= self._SHADOW_COMPLETE_FLOOR and a["rate"] > ev["rate"] for a in accepted
                )
                if has_dom and ev["completeness"] < self._SHADOW_COMPLETE_FLOOR and q_idx and acc_prot_idx:
                    q_seqs = cand_loci.translations[np.array(q_idx, dtype=np.int32)]
                    t_seqs = cand_loci.translations[np.array(acc_prot_idx, dtype=np.int32)]
                    n_q, n_t = len(q_seqs), len(t_seqs)
                    q_arr = np.repeat(np.arange(n_q, dtype=np.int32), n_t)
                    t_arr = np.tile(np.arange(n_t, dtype=np.int32), n_q)
                    alns = self.protein_aligner(
                        q_seqs,
                        t_seqs,
                        query_indices=q_arr,
                        target_indices=t_arr,
                        emit_cigar=True,
                    )
                    best_id = np.zeros(n_q, dtype=np.float64)
                    for k in range(len(alns)):
                        qi = int(alns.query_indices[k])
                        ti = int(alns.target_indices[k])
                        denom = max(int(q_seqs.lengths[qi]), int(t_seqs.lengths[ti]), 1)
                        pct = float(alns.matches[k]) * 100.0 / float(denom)
                        if pct > best_id[qi]:
                            best_id[qi] = pct
                    if bool(np.all(best_id >= self._SHADOW_AA_IDENTITY)):
                        continue
                accepted.append(ev)
                acc_prot_idx.extend(q_idx)
            kept.extend(accepted)
        return kept

    def _compute_protein_metrics(
        self,
        reads: Reads,
        cand_loci: Loci,
        reweighted: Any,
        gene_breadths: Types.Float32Array,
    ) -> tuple[Types.Float32Array, Types.Float32Array, Types.Float32Array]:
        n_genes = len(cand_loci.gene_intervals)
        if n_genes == 0:
            return Types.EMPTY_F32, Types.EMPTY_F32, Types.EMPTY_F32

        pidents = np.where(gene_breadths >= self.min_gene_breadth, 100.0, 0.0).astype(np.float32)
        retained = np.where(gene_breadths >= self.min_gene_breadth, 1.0, gene_breadths).astype(np.float32)
        lof_fracs = np.zeros(n_genes, dtype=np.float32)

        reads = self._ensure_chemistry(reads)
        sample_q = reads.quals[: min(len(reads.quals), 8192)]
        eff_min_qual = 0.0 if (len(sample_q) > 0 and int(np.max(sample_q)) < 10) else 10.0
        eff_em: ErrorModel | Literal["auto"] | None
        if self.error_model == "empirical":
            long_mask = reads.is_long_mask
            is_hybrid = bool(long_mask.any()) and not bool(long_mask.all())
            eff_em = (
                "auto"
                if is_hybrid
                else ErrorModel.from_alignments(reads, cand_loci.seqs, reweighted, min_mapq=0, mask_variants=True)
            )
        else:
            eff_em = self.error_model
        variants = Variants.from_alignments(
            reads,
            cand_loci.seqs,
            reweighted,
            mode="continuous",
            phasing="micro",
            min_af=0.1,
            min_qual=eff_min_qual,
            error_model=eff_em,
        )
        if len(variants) == 0:
            return pidents, retained, lof_fracs

        # 1. Phased compound LoF consequences across all continuous variants
        ann = cand_loci.to_annotated_seqs()
        csq = variants.csq(ann, code=GeneticCode.BACTERIAL)
        if len(csq) > 0:
            wt_safe = np.maximum(csq.wt_lengths_aa, 1).astype(np.float32)
            len_ratio = np.where(csq.wt_lengths_aa > 0, np.minimum(csq.mut_lengths_aa / wt_safe, 1.0), 1.0)
            eff_ret = np.where(csq.is_lof, csq.retained_fractions, len_ratio)
            is_lof = csq.is_lof | (eff_ret < self.truncation_threshold)
            for idx in np.flatnonzero(is_lof).tolist():
                f_i = int(csq.feature_indices[idx])
                if 0 <= f_i < n_genes:
                    v_idx = csq[idx].variant_indices
                    if len(v_idx) > 0:
                        freq = float(np.mean(variants.frequencies[v_idx]))
                        lof_fracs[f_i] = min(1.0, max(float(lof_fracs[f_i]), freq))

        # 2. Dominant-allele consensus protein translation for full-gene AA identity & truncation
        dom_mask = variants.frequencies >= 0.5
        if not bool(np.any(dom_mask)):
            return pidents, retained, lof_fracs

        dom_vars = variants[dom_mask]
        dom_phased = dom_vars.replace(haplotype_ids=np.zeros(len(dom_vars), dtype=np.int32))
        dom_csq, dom_prots = dom_phased.mutated_proteins(ann, code=GeneticCode.BACTERIAL)
        if len(dom_csq) == 0:
            return pidents, retained, lof_fracs

        valid_rows: list[int] = []
        target_feats: list[int] = []
        for row_i in range(len(dom_csq)):
            f_i = int(dom_csq.feature_indices[row_i])
            if 0 <= f_i < n_genes and float(gene_breadths[f_i]) >= self.min_gene_breadth:
                wt_l = int(dom_csq.wt_lengths_aa[row_i])
                mut_l = int(dom_csq.mut_lengths_aa[row_i])
                len_r = min(1.0, float(mut_l) / float(wt_l)) if wt_l > 0 else 1.0
                row_lof = bool(dom_csq.is_lof[row_i])
                ret_f = float(dom_csq.retained_fractions[row_i]) if row_lof else len_r
                retained[f_i] = min(float(retained[f_i]), ret_f)
                if row_lof or ret_f < self.truncation_threshold:
                    lof_fracs[f_i] = max(float(lof_fracs[f_i]), 1.0)
                if int(dom_prots.lengths[row_i]) > 0:
                    valid_rows.append(row_i)
                    target_feats.append(f_i)

        if valid_rows:
            q_prots = dom_prots[np.array(valid_rows, dtype=np.int32)]
            t_idx = np.array(target_feats, dtype=np.int32)
            alns = self.protein_aligner(
                q_prots,
                cand_loci.translations,
                query_indices=np.arange(len(q_prots), dtype=np.int32),
                target_indices=t_idx,
                emit_cigar=True,
            )
            for aln_i in range(len(alns)):
                f_i = int(t_idx[aln_i])
                aln_cols = int(alns.matches[aln_i]) + int(alns.mismatches[aln_i]) + int(alns.gaps[aln_i])
                denom = max(aln_cols, int(cand_loci.ref_prot_lengths[f_i]), 1)
                if aln_cols > 0:
                    pidents[f_i] = float(alns.matches[aln_i]) * 100.0 / float(denom)

        return pidents, retained, lof_fracs

    def type_screened(
        self,
        screen: ScreenHits,
        dbs: Databases,
        *,
        sample: bytes | str | None = None,
    ) -> LocusCalls:
        r"""Type loci directly from [`ScreenHits`][kaptor.screen.ScreenHits] without re-screening."""
        if len(screen) == 0 or len(screen.reads) == 0 or len(dbs.active_loci) == 0:
            return LocusCalls.empty()
        eff_sample = (
            bytes(screen.samples[0])
            if sample is None
            else (sample.encode("utf-8") if isinstance(sample, str) else bytes(sample))
        )
        qmap = {bytes(name): i for i, name in enumerate(dbs.qualified_locus_names.tolist())}
        resolved: list[int] = []
        for i in range(len(screen)):
            key = bytes(screen.db_keywords[i]) + b":" + bytes(screen.loci[i])
            if (idx := qmap.get(key)) is not None:
                resolved.append(idx)
        if not resolved:
            return LocusCalls.empty()
        cand_global = np.unique(np.array(resolved, dtype=np.int32))
        return self._type_candidates(screen.reads, dbs, cand_global, sample_b=eff_sample)

    def __call__(
        self,
        reads: Reads,
        dbs: Databases,
        *,
        sample: bytes | str = b"sample",
    ) -> LocusCalls:
        r"""Screen, type, and deconvolve surface loci from `reads` against multi-scheme `dbs`."""
        sample_b = sample.encode("utf-8") if isinstance(sample, str) else bytes(sample)
        if len(reads) == 0 or len(dbs.active_loci) == 0:
            return LocusCalls.empty()
        screen = self.screener(reads, dbs, sample=sample_b)
        if len(screen.candidate_indices) == 0:
            return LocusCalls.empty()
        return self._type_candidates(reads, dbs, screen.candidate_indices, sample_b=sample_b)

    def _type_candidates(
        self,
        reads: Reads,
        dbs: Databases,
        cand_global: Types.Int32Array,
        *,
        sample_b: bytes,
    ) -> LocusCalls:
        act_loci = dbs.active_loci
        if len(cand_global) == 0 or len(reads) == 0 or len(act_loci) == 0:
            return LocusCalls.empty()

        # Map reads against shortlisted candidates and solve locus proportions
        cand_loci = act_loci[cand_global]
        n_cand = len(cand_loci)
        index = MapIndexer(seeder=dbs.seeder, colorer=None)(cand_loci.seqs)
        eff_mapper = self.mapper.replace(max_secondary=max(n_cand, self.mapper.max_secondary, 16))
        raw_mappings = eff_mapper(reads, index)
        if len(raw_mappings) == 0:
            return LocusCalls.empty()

        reweighted, deconv = raw_mappings.deconvolve(
            n_cand,
            target_lengths=cand_loci.seqs.lengths,
            solver=self.solver,
            min_weight=self.min_weight,
            bic_prune=self.bic_prune,
        )
        active_local = np.flatnonzero(deconv.rates > 0.0).astype(np.int32)
        if len(active_local) == 0:
            return LocusCalls.empty()
        active_mappings = reweighted[reweighted.weights > 0.0]
        if len(active_mappings) == 0:
            return LocusCalls.empty()

        # Evaluate per-gene coverage, operon linkage, breakpoints, and protein integrity
        gene_locus_local = cand_loci.segment_ids
        gene_cov = active_mappings.interval_coverage(
            cand_loci.seqs,
            cand_loci.gene_intervals,
            target_indices=gene_locus_local,
            min_depth=self.min_depth,
            use_weights=True,
        )
        locus_cov = active_mappings.interval_coverage(
            cand_loci.seqs,
            min_depth=self.min_depth,
            use_weights=True,
        )
        breakpoints = active_mappings.breakpoints(cand_loci.seqs)
        gene_pidents, gene_retained, gene_lof = self._compute_protein_metrics(
            reads,
            cand_loci,
            active_mappings,
            gene_cov.breadths,
        )

        # Evaluate adjacent covered gene junctions in one vectorized batch (tiling wide non-coding promoters)
        j_left_s: list[int] = []
        j_left_e: list[int] = []
        j_right_s: list[int] = []
        j_right_e: list[int] = []
        j_targets: list[int] = []
        j_groups: list[tuple[int, int]] = []
        tile_bp = self._INTERGENIC_TILE_BP
        for loc_i in active_local.tolist():
            g_off = int(cand_loci.offsets[loc_i])
            g_len = int(cand_loci.lengths[loc_i])
            covered_pos = [
                g for g in range(g_off, g_off + g_len) if float(gene_cov.breadths[g]) >= self.min_gene_breadth
            ]
            j_id = 0
            for a, b in zip(covered_pos[:-1], covered_pos[1:], strict=True):
                if int(cand_loci.gene_positions[b]) != int(cand_loci.gene_positions[a]) + 1:
                    continue
                a_s, a_e = int(cand_loci.gene_intervals.starts[a]), int(cand_loci.gene_intervals.ends[a])
                b_s, b_e = int(cand_loci.gene_intervals.starts[b]), int(cand_loci.gene_intervals.ends[b])
                if b_s - a_e <= tile_bp:
                    j_left_s.append(a_s)
                    j_left_e.append(a_e)
                    j_right_s.append(b_s)
                    j_right_e.append(b_e)
                    j_targets.append(loc_i)
                    j_groups.append((loc_i, j_id))
                else:
                    wins: list[tuple[int, int]] = [(max(a_s, a_e - tile_bp), a_e)]
                    pos = a_e
                    while pos < b_s:
                        nxt = min(pos + tile_bp, b_s)
                        if b_s - nxt < 50:
                            nxt = b_s
                        wins.append((pos, nxt))
                        pos = nxt
                    wins.append((b_s, min(b_e, b_s + tile_bp)))
                    for (ls, le), (rs, re) in zip(wins[:-1], wins[1:], strict=True):
                        j_left_s.append(ls)
                        j_left_e.append(le)
                        j_right_s.append(rs)
                        j_right_e.append(re)
                        j_targets.append(loc_i)
                        j_groups.append((loc_i, j_id))
                j_id += 1

        broken_j_by_local: dict[int, int] = {}
        linked_j_by_local: dict[int, int] = {}
        if j_targets:
            jsup = active_mappings.junction_support(
                Intervals.unstranded(np.array(j_left_s, dtype=np.int32), np.array(j_left_e, dtype=np.int32)),
                Intervals.unstranded(np.array(j_right_s, dtype=np.int32), np.array(j_right_e, dtype=np.int32)),
                target_indices=np.array(j_targets, dtype=np.uint32),
            )
            group_broken: dict[tuple[int, int], bool] = {}
            for idx, grp in enumerate(j_groups):
                group_broken[grp] = group_broken.get(grp, False) or (int(jsup.template_counts[idx]) == 0)
            for (loc_i, _), is_broken in group_broken.items():
                if is_broken:
                    broken_j_by_local[loc_i] = broken_j_by_local.get(loc_i, 0) + 1
                else:
                    linked_j_by_local[loc_i] = linked_j_by_local.get(loc_i, 0) + 1

        all_db_indices = dbs.locus_db_indices
        evaluated: list[dict[str, Any]] = []
        typeable_dbs: set[int] = set()

        for loc_i in active_local.tolist():
            g_global = int(cand_global[loc_i])
            db_i = int(all_db_indices[g_global])
            id_thresh = float(dbs.id_thresholds[db_i])
            g_off = int(cand_loci.offsets[loc_i])
            g_len = int(cand_loci.lengths[loc_i])
            g_slice = slice(g_off, g_off + g_len)

            g_depths = gene_cov.mean_depths[g_slice]
            g_breadths = gene_cov.breadths[g_slice]
            g_pident = gene_pidents[g_slice]
            g_ret = gene_retained[g_slice]
            g_lof = gene_lof[g_slice]
            g_lens_bp = cand_loci.genes.lengths[g_slice].astype(np.float64)
            g_starts = cand_loci.gene_intervals.starts[g_slice]
            g_ends = cand_loci.gene_intervals.ends[g_slice]

            locus_len = int(cand_loci.seqs.lengths[loc_i])
            bp_mask = (
                (breakpoints.target_indices == loc_i)
                & (breakpoints.positions > 25)
                & (breakpoints.positions < max(25, locus_len - 25))
                & (breakpoints.clip_fractions >= self._BREAKPOINT_CLIP_FRACTION)
            )
            bp_pos = breakpoints.positions[bp_mask]
            bp_frac = breakpoints.clip_fractions[bp_mask]
            n_bp = int(len(bp_pos))

            found_mask = g_breadths >= self.min_gene_breadth
            n_found = int(np.count_nonzero(found_mask))
            completeness = float(n_found) / float(g_len) if g_len > 0 else 0.0
            tot_gene_bp = float(np.sum(g_lens_bp))
            pcov = (
                float(np.sum(g_breadths.astype(np.float64) * g_lens_bp) * 100.0 / tot_gene_bp)
                if tot_gene_bp > 0
                else 0.0
            )
            if n_found > 0 and float(np.sum(g_lens_bp[found_mask])) > 0.0:
                locus_depth = float(
                    np.sum(g_depths[found_mask].astype(np.float64) * g_lens_bp[found_mask])
                    / np.sum(g_lens_bp[found_mask])
                )
            else:
                locus_depth = float(locus_cov.mean_depths[loc_i])

            states = np.full(g_len, int(GeneState.NORMAL), dtype=np.uint8)
            for j in range(g_len):
                br = float(g_breadths[j])
                if br < self._PARTIAL_BREADTH_FLOOR:
                    states[j] = int(GeneState.MISSING)
                    continue
                if br < self.min_gene_breadth:
                    states[j] = int(GeneState.PARTIAL)
                    continue
                interior_bp = bool(
                    np.any(
                        (bp_pos > int(g_starts[j]) + 15)
                        & (bp_pos < int(g_ends[j]) - 15)
                        & (bp_frac >= self._BREAKPOINT_CLIP_FRACTION)
                    )
                )
                is_trunc = (
                    (float(g_lof[j]) >= 0.5)
                    or (float(g_ret[j]) < self.truncation_threshold and locus_depth >= 5.0)
                    or interior_bp
                )
                if is_trunc:
                    states[j] = int(GeneState.TRUNCATED)
                elif float(g_pident[j]) < id_thresh:
                    states[j] = int(GeneState.NOVEL)

            has_novel = bool(np.any(states == int(GeneState.NOVEL)))
            has_trunc = bool(np.any(states == int(GeneState.TRUNCATED)))
            n_broken = broken_j_by_local.get(loc_i, 0) if locus_depth >= self._JUNCTION_MIN_LOCUS_DEPTH else 0
            n_pieces = 1 + n_broken

            prob = TypingProblem.NONE
            if n_pieces > 1:
                prob |= TypingProblem.FRAGMENTED
            if completeness < 1.0:
                prob |= TypingProblem.MISSING_GENES
            if has_novel:
                prob |= TypingProblem.NOVEL_GENES
            if has_trunc:
                prob |= TypingProblem.TRUNCATED_GENES
            if n_bp > 0:
                prob |= TypingProblem.BREAKPOINTS

            pident = float(np.mean(g_pident[found_mask])) if n_found > 0 else 0.0
            is_typeable = (completeness >= self.min_completeness) and (self.allow_below_threshold or not has_novel)
            if is_typeable:
                typeable_dbs.add(db_i)

            evaluated.append(
                {
                    "local_idx": loc_i,
                    "global_idx": g_global,
                    "db_idx": db_i,
                    "id_thresh": id_thresh,
                    "completeness": completeness,
                    "pcov": pcov,
                    "pident": pident,
                    "depth": locus_depth,
                    "rate": float(deconv.rates[loc_i]),
                    "assigned": float(deconv.assigned_counts[loc_i]),
                    "exclusive": float(deconv.exclusive_counts[loc_i]),
                    "typeable": is_typeable,
                    "prob": prob,
                    "n_pieces": n_pieces,
                    "n_bp": n_bp,
                    "n_found": n_found,
                    "n_total": g_len,
                    "n_linked": linked_j_by_local.get(loc_i, 0),
                    "g_off": g_off,
                    "g_len": g_len,
                    "found_mask": found_mask,
                    "gene_calls": GeneCalls(
                        gene_ids=cand_loci.genes.ids[g_slice],
                        gene_clusters=cand_loci.gene_clusters[g_slice],
                        gene_positions=cand_loci.gene_positions[g_slice],
                        states=states,
                        mean_depths=g_depths,
                        breadths=g_breadths,
                        protein_identities=g_pident,
                        retained_fractions=g_ret,
                        lof_fractions=g_lof,
                    ),
                }
            )

        # Cross-reactive flanking noise rejection vs genuine partial/novel Untypeable locus retention
        retained_evals: list[dict[str, Any]] = []
        for ev in evaluated:
            if ev["depth"] < self.min_depth:
                continue
            if ev["completeness"] >= self.min_completeness:
                retained_evals.append(ev)
                continue
            # Partial/novel retention gate: keep only if scheme has no typeable call, >=25% genes are present
            # (rejecting 1-2 ORF IS-element hitchhikers), identity meets threshold, and physical linkage exists.
            if (
                ev["db_idx"] not in typeable_dbs
                and ev["completeness"] >= self._PARTIAL_COMPLETENESS_FLOOR
                and ev["n_found"] >= 1
                and ev["pident"] >= ev["id_thresh"]
                and (ev["n_linked"] >= 1 or (ev["n_bp"] > 0 and ev["n_found"] >= 2))
            ):
                retained_evals.append(ev)

        if not retained_evals:
            return LocusCalls.empty()

        retained_evals = self._prune_homologous_shadows(retained_evals, cand_loci)

        # Sort by (db_idx asc, rate desc) for deterministic reporting
        retained_evals.sort(key=lambda e: (e["db_idx"], -e["rate"]))

        # Within-scheme and cross-taxon abundance normalization
        db_rate_sums: dict[int, float] = {}
        for ev in retained_evals:
            db_rate_sums[ev["db_idx"]] = db_rate_sums.get(ev["db_idx"], 0.0) + ev["rate"]

        taxon_scheme_rates: dict[int, list[float]] = {}
        for db_i, r_sum in db_rate_sums.items():
            tax = int(dbs.taxa[db_i])
            taxon_scheme_rates.setdefault(tax, []).append(r_sum)
        taxon_rates = {tax: float(np.median(vals)) for tax, vals in taxon_scheme_rates.items()}
        total_taxon_rate = sum(taxon_rates.values())

        n_calls = len(retained_evals)
        samples_list: list[bytes] = []
        db_kw_list: list[bytes] = []
        db_name_list: list[bytes] = []
        db_ver_list: list[bytes] = []
        db_org_list: list[bytes] = []
        db_taxa_arr = np.empty(n_calls, dtype=np.uint32)
        locus_idx_arr = np.empty(n_calls, dtype=np.int32)
        loci_list: list[bytes] = []
        types_list: list[bytes] = []
        typeable_arr = np.empty(n_calls, dtype=np.bool_)
        probs_arr = np.empty(n_calls, dtype=np.uint8)
        prob_sym_list: list[bytes] = []
        n_pieces_arr = np.empty(n_calls, dtype=np.uint16)
        n_bp_arr = np.empty(n_calls, dtype=np.uint16)
        depths_arr = np.empty(n_calls, dtype=np.float32)
        rates_arr = np.empty(n_calls, dtype=np.float64)
        scheme_prop_arr = np.empty(n_calls, dtype=np.float32)
        sample_prop_arr = np.empty(n_calls, dtype=np.float32)
        assigned_arr = np.empty(n_calls, dtype=np.float64)
        exclusive_arr = np.empty(n_calls, dtype=np.float64)
        comp_arr = np.empty(n_calls, dtype=np.float32)
        pcov_arr = np.empty(n_calls, dtype=np.float32)
        pident_arr = np.empty(n_calls, dtype=np.float32)
        found_arr = np.empty(n_calls, dtype=np.uint16)
        total_arr = np.empty(n_calls, dtype=np.uint16)
        gc_parts: list[GeneCalls] = []
        gc_lens = np.empty(n_calls, dtype=np.int32)

        rec_parts: list[Reads] = []
        rec_loci = np.empty(n_calls, dtype=np.int32)
        rec_lens = np.empty(n_calls, dtype=np.int32)

        for c_i, ev in enumerate(retained_evals):
            db_i = ev["db_idx"]
            g_global = ev["global_idx"]
            tax = int(dbs.taxa[db_i])
            s_prop = ev["rate"] / db_rate_sums[db_i] if db_rate_sums[db_i] > 0.0 else 0.0
            t_prop = taxon_rates[tax] / total_taxon_rate if total_taxon_rate > 0.0 else 0.0

            kw_b = bytes(dbs.keywords[db_i])
            loc_b = bytes(act_loci.seqs.ids[g_global])
            samples_list.append(sample_b)
            db_kw_list.append(kw_b)
            db_name_list.append(bytes(dbs.names[db_i]))
            db_ver_list.append(bytes(dbs.versions[db_i]))
            db_org_list.append(bytes(dbs.organisms[db_i]))
            db_taxa_arr[c_i] = tax
            locus_idx_arr[c_i] = g_global
            loci_list.append(loc_b)
            types_list.append(bytes(act_loci.serotypes[g_global]))
            typeable_arr[c_i] = bool(ev["typeable"])
            probs_arr[c_i] = int(ev["prob"])
            prob_sym_list.append(ProblemFormat.to_symbols(ev["prob"], n_pieces=ev["n_pieces"]))
            n_pieces_arr[c_i] = int(ev["n_pieces"])
            n_bp_arr[c_i] = int(ev["n_bp"])
            depths_arr[c_i] = float(ev["depth"])
            rates_arr[c_i] = float(ev["rate"])
            scheme_prop_arr[c_i] = float(s_prop)
            sample_prop_arr[c_i] = float(t_prop * s_prop)
            assigned_arr[c_i] = float(ev["assigned"])
            exclusive_arr[c_i] = float(ev["exclusive"])
            comp_arr[c_i] = float(ev["completeness"])
            pcov_arr[c_i] = float(ev["pcov"])
            pident_arr[c_i] = float(ev["pident"])
            found_arr[c_i] = int(ev["n_found"])
            total_arr[c_i] = int(ev["n_total"])
            gc_parts.append(ev["gene_calls"])
            gc_lens[c_i] = len(ev["gene_calls"])

            hit_q = active_mappings.query_indices[
                (active_mappings.target_indices == int(ev["local_idx"]))
                & (active_mappings.weights >= self.recruit_min_weight)
            ]
            call_reads = reads.select_templates(hit_q)
            rec_loci[c_i] = g_global
            rec_lens[c_i] = len(call_reads)
            if len(call_reads) > 0:
                rec_parts.append(call_reads)

        all_gc = GeneCalls.concat(gc_parts) if gc_parts else GeneCalls.empty()
        all_rec = Reads.empty() if not rec_parts else (rec_parts[0] if len(rec_parts) == 1 else Reads.concat(rec_parts))
        rec_offs = RaggedBatch.lengths_to_offsets(rec_lens)

        return LocusCalls(
            samples=self._pack_bytes(samples_list),
            db_keywords=self._pack_bytes(db_kw_list),
            db_names=self._pack_bytes(db_name_list),
            db_versions=self._pack_bytes(db_ver_list),
            db_organisms=self._pack_bytes(db_org_list),
            db_taxa=db_taxa_arr,
            locus_indices=locus_idx_arr,
            loci=self._pack_bytes(loci_list),
            types=self._pack_bytes(types_list),
            typeable=typeable_arr,
            problems=probs_arr,
            problem_symbols=self._pack_bytes(prob_sym_list),
            n_pieces=n_pieces_arr,
            n_breakpoints=n_bp_arr,
            depths=depths_arr,
            rates=rates_arr,
            scheme_proportions=scheme_prop_arr,
            sample_proportions=sample_prop_arr,
            assigned_reads=assigned_arr,
            exclusive_reads=exclusive_arr,
            completeness=comp_arr,
            percent_coverages=pcov_arr,
            percent_identities=pident_arr,
            expected_genes_found=found_arr,
            expected_genes_total=total_arr,
            gene_calls=all_gc,
            offsets=RaggedBatch.lengths_to_offsets(gc_lens),
            lengths=gc_lens,
            recruited_reads=all_rec,
            recruited_locus_indices=rec_loci,
            recruited_offsets=rec_offs,
            recruited_lengths=rec_lens,
        )
