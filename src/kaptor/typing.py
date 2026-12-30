r"""Read-based locus typing, mixed-strain proportion estimation, and gene QC ([`LocusCalls`][kaptor.typing.LocusCalls] and [`LocusTyper`][kaptor.typing.LocusTyper]).

Maps reads against shortlisted candidate loci, estimates locus depths and relative proportions in
single or mixed samples, checks per-gene coverage, operon continuity, structural breaks, and
translated protein integrity, and saves matching reads onto [`LocusCalls`][kaptor.typing.LocusCalls]
for optional downstream [`LocusAssembler`][kaptor.assemble.LocusAssembler] assembly.
"""

from dataclasses import field
from enum import IntEnum, IntFlag, auto
from typing import Any, ClassVar, Literal

import numpy as np
from baclib.interval import Intervals
from baclib.math.decomposition import Deconvolver
from baclib.pipeline import Tool
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.alphabet import GeneticCode
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadChemistry, ReadInfo, Reads
from baclib.seq.variants import Variants
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types

from kaptor.db.models import Databases, Loci
from kaptor.screen import ReadScreener, ScreenHits


class GeneState(IntEnum):
    r"""Mutually exclusive integrity classification for an expected locus CDS."""

    NORMAL = 0
    PARTIAL = 1
    TRUNCATED = 2
    NOVEL = 3
    MISSING = 4


class TypingProblem(IntFlag):
    r"""Bitflags describing structural or sequence issues on a locus call."""

    NONE = 0
    FRAGMENTED = auto()
    UNEXPECTED_GENES = auto()
    MISSING_GENES = auto()
    NOVEL_GENES = auto()
    TRUNCATED_GENES = auto()
    BREAKPOINTS = auto()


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
        self._bind_row(
            gene_ids=bytes(gene_id),
            gene_clusters=bytes(gene_cluster),
            gene_positions=int(gene_position),
            states=int(state),
            mean_depths=float(mean_depth),
            breadths=float(breadth),
            protein_identities=float(protein_identity),
            retained_fractions=float(retained_fraction),
            lof_fractions=float(lof_fraction),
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
        self._bind_batch(
            LocusCalls(
                samples=np.array([bytes(sample)], dtype="S"),
                db_keywords=np.array([bytes(db_keyword)], dtype="S"),
                db_names=np.array([bytes(db_name)], dtype="S"),
                db_versions=np.array([bytes(db_version)], dtype="S"),
                db_organisms=np.array([bytes(db_organism)], dtype="S"),
                db_taxa=np.array([int(db_taxon)], dtype=np.uint32),
                locus_indices=np.array([int(locus_index)], dtype=np.int32),
                loci=np.array([bytes(locus)], dtype="S"),
                types=np.array([bytes(type_name)], dtype="S"),
                typeable=np.array([bool(typeable)], dtype=np.bool_),
                problems=np.array([int(problem)], dtype=np.uint8),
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


class LocusTyper(Tool[tuple[Reads | ScreenHits, Databases], LocusCalls]):
    r"""Multi-database read locus typer and mixed-strain abundance estimator.

    Accepts either raw/sieved `Reads` or pre-shortlisted [`ScreenHits`][kaptor.screen.ScreenHits]
    paired with [`Databases`][kaptor.db.models.Databases], resolves shared flanking reads to
    estimate each locus's depth and relative proportion, evaluates gene coverage, operon linkage,
    breakpoints, and protein sequence integrity, and collects matching reads onto
    [`LocusCalls`][kaptor.typing.LocusCalls] for downstream `LocusAssembler` assembly.

    Attributes:
        screener: [`ReadScreener`][kaptor.screen.ReadScreener] that shortlists candidate loci.
        mapper: Paired and long-read `ReadMapper` used to align reads to candidates.
        protein_aligner: `PairwiseAligner` comparing translated genes to reference proteins.
        deconvolver: `Deconvolver` estimating exposure-normalized locus abundances and pruning spurious mosaics.
        min_depth: Minimum depth required to count a coding position as covered.
        min_gene_breadth: Minimum fraction of a gene covered to mark it present.
        min_completeness: Minimum fraction of expected genes required for a `Typeable` call.
        truncation_threshold: Minimum retained protein length fraction before flagging `TRUNCATED_GENES`.
        allow_below_threshold: Whether calls with `NOVEL_GENES` expected genes remain `Typeable`.
        recruit_min_weight: Minimum read assignment weight to keep a read for locus assembly.
        error_model: Platform `ErrorModel`, `"empirical"` (fits `ErrorModel.from_alignments` on
            single-platform runs and uses per-read `"auto"` on hybrid runs), `"auto"`, or `None`.

    Examples:
        Type reads directly from saved [`ScreenHits`][kaptor.screen.ScreenHits] via `BoundTool`:

        ```python
        from baclib.io.auto import BioIO
        from kaptor.db.manager import DatabaseManager
        from kaptor.screen import ScreenHits
        from kaptor.typing import LocusTyper

        dbs = DatabaseManager.resolve()
        hits = BioIO.read("screen.bacz", ScreenHits)
        calls = LocusTyper().bind_targets(dbs)(hits)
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
    _RECRUIT_RESCUE_SHORT_IDENTITY: ClassVar[float] = 0.94
    _RECRUIT_RESCUE_LONG_IDENTITY: ClassVar[float] = 0.82

    screener: ReadScreener = ReadScreener()
    mapper: ReadMapper = ReadMapper(
        min_aln_score=30,
        secondary_ratio=0.8,
        softmax_temp=4.0,
        mate_rescue=True,
        split_reads=True,
    )
    protein_aligner: PairwiseAligner = PairwiseAligner(emit_cigar=True)
    deconvolver: Deconvolver = Deconvolver(solver="em", min_weight=0.01, bic_prune=True)
    min_depth: float = 1.0
    min_gene_breadth: float = 0.5
    min_completeness: float = 0.5
    truncation_threshold: float = 0.95
    allow_below_threshold: bool = False
    recruit_min_weight: float = 0.05
    recruit_tie_ratio: float = 0.95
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

    def _prune_homologous_shadows(
        self,
        surv_idx: Types.Int32Array,
        cand_db_idx: Types.Int32Array,
        cand_comp: Types.Float32Array,
        cand_rates: Types.Float64Array,
        cand_g_off: Types.Int32Array,
        cand_g_len: Types.Int32Array,
        found_genes: Types.BoolArray,
        cand_loci: Loci,
    ) -> Types.Int32Array:
        if len(surv_idx) <= 1:
            return surv_idx
        kept_list: list[int] = []
        for db_i in np.unique(cand_db_idx[surv_idx]).tolist():
            grp = surv_idx[cand_db_idx[surv_idx] == db_i]
            if len(grp) == 1:
                kept_list.append(int(grp[0]))
                continue
            ord_grp = grp[np.lexsort((-cand_rates[grp], -cand_comp[grp]))]
            accepted: list[int] = []
            acc_prot_idx: list[int] = []
            for idx_i in ord_grp.tolist():
                off_i = int(cand_g_off[idx_i])
                len_i = int(cand_g_len[idx_i])
                q_idx = [off_i + j for j in range(len_i) if bool(found_genes[off_i + j])]
                has_dom = any(
                    float(cand_comp[a]) >= self._SHADOW_COMPLETE_FLOOR
                    and float(cand_rates[a]) > float(cand_rates[idx_i])
                    for a in accepted
                )
                if has_dom and float(cand_comp[idx_i]) < self._SHADOW_COMPLETE_FLOOR and q_idx and acc_prot_idx:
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
                accepted.append(idx_i)
                acc_prot_idx.extend(q_idx)
            kept_list.extend(accepted)
        return np.array(kept_list, dtype=np.int32)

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

    def __call__(self, inputs: Reads | ScreenHits, dbs: Databases, /) -> LocusCalls:
        r"""Screen (if needed), type, and deconvolve surface loci from `Reads` or `ScreenHits` against `dbs`."""
        if len(dbs.active_loci) == 0:
            return LocusCalls.empty()
        if isinstance(inputs, ScreenHits):
            if len(inputs) == 0 or len(inputs.reads) == 0:
                return LocusCalls.empty()
            eff_sample = (
                bytes(inputs.samples[0])
                if len(inputs.samples) > 0 and len(bytes(inputs.samples[0])) > 0
                else ReadScreener.sample_from_reads(inputs.reads)
            )
            qmap = {bytes(name): i for i, name in enumerate(dbs.qualified_locus_names.tolist())}
            resolved: list[int] = []
            for i in range(len(inputs)):
                key = bytes(inputs.db_keywords[i]) + b":" + bytes(inputs.loci[i])
                if (idx := qmap.get(key)) is not None:
                    resolved.append(idx)
            if not resolved:
                return LocusCalls.empty()
            cand_global = np.unique(np.array(resolved, dtype=np.int32))
            return self._type_candidates(inputs.reads, dbs, cand_global, sample_b=eff_sample)
        if len(inputs) == 0:
            return LocusCalls.empty()
        sample_b = ReadScreener.sample_from_reads(inputs)
        screen = self.screener(inputs, dbs)
        if len(screen.candidate_indices) == 0:
            return LocusCalls.empty()
        return self._type_candidates(screen.reads, dbs, screen.candidate_indices, sample_b=sample_b)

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
            self.deconvolver,
            target_lengths=cand_loci.seqs.lengths,
        )
        active_local = np.flatnonzero(deconv.rates > 0.0).astype(np.int32)
        if len(active_local) == 0:
            return LocusCalls.empty()
        active_mask = reweighted.weights > 0.0
        active_mappings = reweighted[active_mask]
        if len(active_mappings) == 0:
            return LocusCalls.empty()
        active_raw_w = raw_mappings.weights[active_mask]

        # Evaluate per-gene coverage, operon linkage, breakpoints, and protein integrity
        gene_locus_local = cand_loci.segment_ids
        gene_cov = active_mappings.interval_coverage(
            cand_loci.seqs,
            cand_loci.gene_intervals,
            target_indices=gene_locus_local,
            min_depth=self.min_depth,
            weighted=True,
        )
        locus_cov = active_mappings.interval_coverage(
            cand_loci.seqs,
            min_depth=self.min_depth,
            weighted=True,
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
        m = len(active_local)
        cand_global_arr = cand_global[active_local].astype(np.int32)
        cand_db_idx = all_db_indices[cand_global_arr].astype(np.int32)
        cand_id_thresh = dbs.id_thresholds[cand_db_idx]
        cand_rates = deconv.rates[active_local].astype(np.float64)
        cand_assigned = deconv.assigned_counts[active_local].astype(np.float64)
        cand_exclusive = deconv.exclusive_counts[active_local].astype(np.float64)
        cand_g_off = cand_loci.offsets[active_local].astype(np.int32)
        cand_g_len = cand_loci.lengths[active_local].astype(np.int32)

        cand_comp = np.zeros(m, dtype=np.float32)
        cand_pcov = np.zeros(m, dtype=np.float32)
        cand_pident = np.zeros(m, dtype=np.float32)
        cand_depths = np.zeros(m, dtype=np.float32)
        cand_typeable = np.zeros(m, dtype=np.bool_)
        cand_probs = np.zeros(m, dtype=np.uint8)
        cand_n_pieces = np.ones(m, dtype=np.uint16)
        cand_n_bp = np.zeros(m, dtype=np.uint16)
        cand_found = np.zeros(m, dtype=np.uint16)
        cand_total = cand_g_len.astype(np.uint16)
        cand_linked = np.zeros(m, dtype=np.int32)

        all_states = np.full(len(cand_loci.gene_intervals), int(GeneState.NORMAL), dtype=np.uint8)
        found_genes = gene_cov.breadths >= self.min_gene_breadth

        for i in range(m):
            loc_i = int(active_local[i])
            id_thresh = float(cand_id_thresh[i])
            g_off = int(cand_g_off[i])
            g_len = int(cand_g_len[i])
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

            found_mask = found_genes[g_slice]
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

            st_slice = all_states[g_slice]
            for j in range(g_len):
                br = float(g_breadths[j])
                if br < self._PARTIAL_BREADTH_FLOOR:
                    st_slice[j] = int(GeneState.MISSING)
                    continue
                if br < self.min_gene_breadth:
                    st_slice[j] = int(GeneState.PARTIAL)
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
                    st_slice[j] = int(GeneState.TRUNCATED)
                elif float(g_pident[j]) < id_thresh:
                    st_slice[j] = int(GeneState.NOVEL)

            has_novel = bool(np.any(st_slice == int(GeneState.NOVEL)))
            has_trunc = bool(np.any(st_slice == int(GeneState.TRUNCATED)))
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

            cand_comp[i] = completeness
            cand_pcov[i] = pcov
            cand_pident[i] = float(np.mean(g_pident[found_mask])) if n_found > 0 else 0.0
            cand_depths[i] = locus_depth
            cand_typeable[i] = (completeness >= self.min_completeness) and (self.allow_below_threshold or not has_novel)
            cand_probs[i] = int(prob)
            cand_n_pieces[i] = n_pieces
            cand_n_bp[i] = n_bp
            cand_found[i] = n_found
            cand_linked[i] = linked_j_by_local.get(loc_i, 0)

        # Vectorized retention gate: full candidates or genuine partial/novel Untypeable calls
        db_has_typeable = np.zeros(len(dbs), dtype=np.bool_)
        np.logical_or.at(db_has_typeable, cand_db_idx, cand_typeable)
        partial_ok = (
            ~db_has_typeable[cand_db_idx]
            & (cand_comp >= self._PARTIAL_COMPLETENESS_FLOOR)
            & (cand_found >= 1)
            & (cand_pident >= cand_id_thresh)
            & ((cand_linked >= 1) | ((cand_n_bp > 0) & (cand_found >= 2)))
        )
        keep_mask = (cand_depths >= self.min_depth) & ((cand_comp >= self.min_completeness) | partial_ok)
        surv_idx = np.flatnonzero(keep_mask).astype(np.int32)
        if len(surv_idx) == 0:
            return LocusCalls.empty()

        kept_idx = self._prune_homologous_shadows(
            surv_idx, cand_db_idx, cand_comp, cand_rates, cand_g_off, cand_g_len, found_genes, cand_loci
        )
        order = kept_idx[np.lexsort((-cand_rates[kept_idx], cand_db_idx[kept_idx]))]
        n_calls = len(order)

        sel_local = active_local[order]
        sel_global = cand_global_arr[order]
        sel_db = cand_db_idx[order]
        sel_rates = cand_rates[order]
        sel_taxa = dbs.taxa[sel_db]

        # Within-scheme and cross-taxon abundance normalization
        db_rate_sums = np.bincount(sel_db, weights=sel_rates, minlength=len(dbs))
        scheme_denom = db_rate_sums[sel_db]
        scheme_prop_arr = np.where(scheme_denom > 0.0, sel_rates / np.maximum(scheme_denom, 1e-30), 0.0).astype(
            np.float32
        )

        taxon_scheme_rates: dict[int, list[float]] = {}
        for db_i in np.unique(sel_db).tolist():
            taxon_scheme_rates.setdefault(int(dbs.taxa[db_i]), []).append(float(db_rate_sums[db_i]))
        taxon_rates = {tax: float(np.median(vals)) for tax, vals in taxon_scheme_rates.items()}
        total_taxon_rate = sum(taxon_rates.values())
        tax_prop_arr = (
            np.array([taxon_rates[int(t)] / total_taxon_rate for t in sel_taxa.tolist()], dtype=np.float32)
            if total_taxon_rate > 0.0
            else np.zeros(n_calls, dtype=np.float32)
        )
        sample_prop_arr = (tax_prop_arr * scheme_prop_arr).astype(np.float32)

        all_gc_full = GeneCalls(
            gene_ids=cand_loci.genes.ids,
            gene_clusters=cand_loci.gene_clusters,
            gene_positions=cand_loci.gene_positions,
            states=all_states,
            mean_depths=gene_cov.mean_depths,
            breadths=gene_cov.breadths,
            protein_identities=gene_pidents,
            retained_fractions=gene_retained,
            lof_fractions=gene_lof,
        )
        gc_lens = cand_g_len[order]
        gc_slices = [
            np.arange(int(cand_g_off[idx_i]), int(cand_g_off[idx_i]) + int(cand_g_len[idx_i]), dtype=np.int32)
            for idx_i in order.tolist()
        ]
        all_gc = all_gc_full[np.concatenate(gc_slices)] if (gc_slices and int(gc_lens.sum()) > 0) else GeneCalls.empty()

        rec_parts: list[Reads] = []
        rec_lens = np.empty(n_calls, dtype=np.int32)
        cand_to_call = np.full(n_cand, -1, dtype=np.int32)
        cand_to_call[sel_local] = np.arange(n_calls, dtype=np.int32)
        m_call = cand_to_call[active_mappings.target_indices.astype(np.int32, copy=False)]
        ns_mask = (m_call >= 0) & (~active_mappings.is_supplementary)
        sel_m = ns_mask if bool(np.any(ns_mask)) else (m_call >= 0)
        if bool(np.any(sel_m)):
            q_m = active_mappings.query_indices[sel_m].astype(np.int32, copy=False)
            c_m = m_call[sel_m]
            w_m = active_mappings.weights[sel_m].astype(np.float64, copy=False)
            l_m = active_raw_w[sel_m].astype(np.float64, copy=False)
            ts_m = active_mappings.target_intervals.starts[sel_m].astype(np.int32, copy=False)
            te_m = active_mappings.target_intervals.ends[sel_m].astype(np.int32, copy=False)
            fid_m = active_mappings.fidents[sel_m].astype(np.float32, copy=False)
            min_fid_m = np.where(
                reads.is_long_mask[q_m],
                np.float32(self._RECRUIT_RESCUE_LONG_IDENTITY),
                np.float32(self._RECRUIT_RESCUE_SHORT_IDENTITY),
            )
            fit_m = fid_m >= min_fid_m
            ord_qc = np.lexsort((c_m, q_m))
            qs, cs, ws, ls = q_m[ord_qc], c_m[ord_qc], w_m[ord_qc], l_m[ord_qc]
            grp_starts = np.empty(len(ord_qc), dtype=np.bool_)
            grp_starts[0] = True
            grp_starts[1:] = (qs[1:] != qs[:-1]) | (cs[1:] != cs[:-1])
            s_idx = np.flatnonzero(grp_starts)
            q_u, c_u = qs[s_idx], cs[s_idx]
            w_qc = np.maximum.reduceat(ws, s_idx)
            l_qc = np.maximum.reduceat(ls, s_idx)

            tpl_of_read = np.arange(len(reads), dtype=np.int32)
            if len(reads) >= 2:
                r2_idx = np.flatnonzero(ReadInfo.intact_pair_starts(reads.infos)).astype(np.int32) + 1
                tpl_of_read[r2_idx] = r2_idx - 1
            uniq_tpl, inv_tpl = np.unique(tpl_of_read[q_u], return_inverse=True)
            m_inv_tpl = np.searchsorted(uniq_tpl, tpl_of_read[q_m])
            w_mat = np.zeros((len(uniq_tpl), n_calls), dtype=np.float64)
            l_mat = np.zeros((len(uniq_tpl), n_calls), dtype=np.float64)
            np.maximum.at(w_mat, (inv_tpl, c_u), w_qc)
            np.add.at(l_mat, (inv_tpl, c_u), l_qc)
            l_eff = np.where(w_mat >= self.recruit_min_weight, l_mat, 0.0)
            max_l = l_eff.max(axis=1)
            for c_i in range(n_calls):
                keep_t = (
                    (w_mat[:, c_i] >= self.recruit_min_weight)
                    & (max_l > 0.0)
                    & (l_eff[:, c_i] >= self.recruit_tie_ratio * max_l)
                )
                if n_calls > 1:
                    cm_idx = np.flatnonzero((c_m == c_i) & fit_m)
                    if len(cm_idx) > 0:
                        loc_len = int(cand_loci.seqs.lengths[int(sel_local[c_i])])
                        if loc_len > 0:
                            cm_tpl = m_inv_tpl[cm_idx]
                            s_c = np.clip(ts_m[cm_idx], 0, loc_len)
                            e_c = np.clip(te_m[cm_idx], 0, loc_len)
                            diff_all = np.zeros(loc_len + 1, dtype=np.int32)
                            np.add.at(diff_all, s_c, 1)
                            np.subtract.at(diff_all, e_c, 1)
                            cov_all = np.cumsum(diff_all[:-1])
                            st_mask = keep_t[cm_tpl]
                            diff_st = np.zeros(loc_len + 1, dtype=np.int32)
                            if bool(np.any(st_mask)):
                                np.add.at(diff_st, s_c[st_mask], 1)
                                np.subtract.at(diff_st, e_c[st_mask], 1)
                            cov_st = np.cumsum(diff_st[:-1])
                            min_fill = max(2, int(round(0.15 * float(cand_depths[int(order[c_i])]))))
                            dropout = (cov_st < min_fill) & (cov_all >= np.maximum(min_fill, 2 * cov_st + 2))
                            if bool(np.any(dropout)):
                                pref = np.concatenate((np.zeros(1, dtype=np.int32), np.cumsum(dropout, dtype=np.int32)))
                                resc = pref[e_c] > pref[s_c]
                                if bool(np.any(resc)):
                                    keep_t = keep_t.copy()
                                    keep_t[cm_tpl[resc]] = True
                call_reads = reads.select_templates(uniq_tpl[keep_t]) if bool(np.any(keep_t)) else Reads.empty()
                rec_lens[c_i] = len(call_reads)
                if len(call_reads) > 0:
                    rec_parts.append(call_reads)
        else:
            rec_lens.fill(0)

        all_rec = Reads.empty() if not rec_parts else (rec_parts[0] if len(rec_parts) == 1 else Reads.concat(rec_parts))
        return LocusCalls(
            samples=np.full(n_calls, sample_b, dtype=f"|S{max(len(sample_b), 1)}"),
            db_keywords=dbs.keywords[sel_db],
            db_names=dbs.names[sel_db],
            db_versions=dbs.versions[sel_db],
            db_organisms=dbs.organisms[sel_db],
            db_taxa=sel_taxa,
            locus_indices=sel_global,
            loci=act_loci.seqs.ids[sel_global],
            types=act_loci.serotypes[sel_global],
            typeable=cand_typeable[order],
            problems=cand_probs[order],
            n_pieces=cand_n_pieces[order],
            n_breakpoints=cand_n_bp[order],
            depths=cand_depths[order],
            rates=sel_rates,
            scheme_proportions=scheme_prop_arr,
            sample_proportions=sample_prop_arr,
            assigned_reads=cand_assigned[order],
            exclusive_reads=cand_exclusive[order],
            completeness=cand_comp[order],
            percent_coverages=cand_pcov[order],
            percent_identities=cand_pident[order],
            expected_genes_found=cand_found[order],
            expected_genes_total=cand_total[order],
            gene_calls=all_gc,
            offsets=RaggedBatch.lengths_to_offsets(gc_lens),
            lengths=gc_lens,
            recruited_reads=all_rec,
            recruited_locus_indices=sel_global,
            recruited_offsets=RaggedBatch.lengths_to_offsets(rec_lens),
            recruited_lengths=rec_lens,
        )
