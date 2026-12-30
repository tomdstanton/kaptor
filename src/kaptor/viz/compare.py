r"""Locus gene annotation and multi-track synteny comparison ([`LocusComparisons`][kaptor.viz.compare.LocusComparisons] and [`LocusComparator`][kaptor.viz.compare.LocusComparator]).

Operates purely on [baclib](https://github.com/tomdstanton/baclib) SoA containers (`Assemblies`,
`Genomes`, `AnnotatedSeqs`, `Intervals`, `PairwiseAligner`, `GeneFinder`) with zero plotting
dependencies so `kaptor compare` and `kaptor tsv` run headless and pipe `.bacz` archives directly
into `kaptor viz`.
"""

from collections.abc import Sequence
from dataclasses import field
from enum import IntEnum
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from baclib.bitfield import BitField, BitPacked
from baclib.hashing import KeyedBase
from baclib.interval import Intervals
from baclib.io.auto import BioIO
from baclib.io.base import BioFormat
from baclib.pipeline import Tool
from baclib.seq.align.mapper import MapIndexer, ReadMapper
from baclib.seq.align.pairwise import PairwiseAligner
from baclib.seq.alphabet import GeneticCode
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies, WalkSpeller
from baclib.seq.gene import GeneFinder
from baclib.seq.genome import Genomes
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import FeatureKey, Seqs
from baclib.struct import Batch, Column, RaggedBatch, View
from baclib.types import Types

from kaptor.assemble import LocusAssembler
from kaptor.db.models import Databases
from kaptor.typing import LocusCalls


class TrackGeneState(IntEnum):
    r"""Gene integrity and annotation origin classification inside [`LocusComparisons`][kaptor.viz.compare.LocusComparisons]."""

    NORMAL = 0
    PARTIAL = 1
    TRUNCATED = 2
    NOVEL = 3
    MISSING = 4
    DE_NOVO = 5


class TrackGeneFlags(BitPacked, total_bits=16):
    r"""16-bit bitword packing `TrackGeneState`, reference flag, and contig piece index per gene."""

    STATE = BitField(shift=0, width=3)
    IS_REFERENCE = BitField(shift=3, width=1)
    PIECE_INDEX = BitField(shift=4, width=12)

    @classmethod
    def encode(
        cls,
        *,
        state: TrackGeneState | int = TrackGeneState.NORMAL,
        is_reference: bool = False,
        piece_index: int = 0,
    ) -> TrackGeneFlags:
        r"""Pack gene state, reference indicator, and contig piece index into one 16-bit word."""
        word = (
            cls.STATE.pack(int(state) & cls.STATE.max_val)
            | cls.IS_REFERENCE.pack(int(bool(is_reference)))
            | cls.PIECE_INDEX.pack(min(max(int(piece_index), 0), cls.PIECE_INDEX.max_val))
        )
        return cls(word)


class SyntenyEdge(View["SyntenyEdges"]):
    r"""Zero-copy cursor over one cross-track protein homology link inside [`SyntenyEdges`][kaptor.viz.compare.SyntenyEdges]."""

    __slots__ = ()
    _batch: SyntenyEdges

    query_track: Column[int] = Column("query_tracks", int)
    target_track: Column[int] = Column("target_tracks", int)
    query_gene: Column[int] = Column("query_genes", int)
    target_gene: Column[int] = Column("target_genes", int)
    identity: Column[float] = Column("identities", float)
    coverage: Column[float] = Column("coverages", float)
    score: Column[int] = Column("scores", int)

    def __init__(
        self,
        query_track: int,
        target_track: int,
        query_gene: int,
        target_gene: int,
        *,
        identity: float = 0.0,
        coverage: float = 0.0,
        score: int = 0,
    ) -> None:
        self._bind_row(
            query_tracks=int(query_track),
            target_tracks=int(target_track),
            query_genes=int(query_gene),
            target_genes=int(target_gene),
            identities=float(identity),
            coverages=float(coverage),
            scores=int(score),
        )


class SyntenyEdges(Batch[SyntenyEdge]):
    r"""SoA batch of pairwise protein homology edges connecting genes across locus tracks."""

    _view_type: ClassVar[type[Any] | None] = SyntenyEdge

    query_tracks: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    target_tracks: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    query_genes: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    target_genes: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    identities: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    coverages: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    scores: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)


class LocusComparison(View["LocusComparisons"]):
    r"""Zero-copy cursor over one locus track inside [`LocusComparisons`][kaptor.viz.compare.LocusComparisons]."""

    __slots__ = ()
    _batch: LocusComparisons

    name: Column[bytes] = Column("names", bytes)
    sample: Column[bytes] = Column("samples", bytes)
    db_keyword: Column[bytes] = Column("db_keywords", bytes)
    locus: Column[bytes] = Column("loci", bytes)
    type_name: Column[bytes] = Column("types", bytes)
    kind: Column[bytes] = Column("kinds", bytes)
    track_offset_bp: Column[int] = Column("track_offsets_bp", int)
    track_orientation: Column[int] = Column("track_orientations", int)
    total_bp: Column[int] = Column("total_bps", int)
    n_piece: Column[int] = Column("n_pieces", int)

    @property
    def _gene_slice(self) -> slice:
        off = int(self._batch.offsets[self._index])
        return slice(off, off + int(self._batch.lengths[self._index]))

    @property
    def gene_ids(self) -> Types.BytesArray:
        r"""Zero-copy slice of gene identifiers belonging to this track."""
        return self._batch.gene_ids[self._gene_slice]

    @property
    def gene_clusters(self) -> Types.BytesArray:
        r"""Zero-copy slice of gene cluster symbols belonging to this track."""
        return self._batch.gene_clusters[self._gene_slice]

    @property
    def gene_products(self) -> Types.BytesArray:
        r"""Zero-copy slice of gene product annotations belonging to this track."""
        return self._batch.gene_products[self._gene_slice]

    @property
    def gene_identities(self) -> Types.Float32Array:
        r"""Zero-copy slice of gene amino-acid identities (%)."""
        return self._batch.gene_identities[self._gene_slice]

    @property
    def gene_coverages(self) -> Types.Float32Array:
        r"""Zero-copy slice of gene alignment coverages (%)."""
        return self._batch.gene_coverages[self._gene_slice]

    @property
    def gene_depths(self) -> Types.Float32Array:
        r"""Zero-copy slice of per-gene sequencing depths."""
        return self._batch.gene_depths[self._gene_slice]

    @property
    def gene_flags(self) -> Types.UInt16Array:
        r"""Zero-copy slice of [`TrackGeneFlags`][kaptor.viz.compare.TrackGeneFlags] words."""
        return self._batch.gene_flags[self._gene_slice]

    @property
    def homology_ids(self) -> Types.Int32Array:
        r"""Zero-copy slice of connected-component homology IDs (`-1` for singletons)."""
        return self._batch.homology_ids[self._gene_slice]

    @property
    def plot_intervals(self) -> Intervals:
        r"""Zero-copy 1D arranged `[start, end)` gene intervals within this track."""
        return self._batch.plot_intervals[self._gene_slice]

    @property
    def piece_ids(self) -> Types.BytesArray:
        r"""Zero-copy slice of contig piece labels per gene."""
        return self._batch.piece_ids[self._gene_slice]


class LocusComparisons(RaggedBatch[LocusComparison], KeyedBase):
    r"""`.bacz`-streamable multi-track locus annotation and synteny comparison container.

    Packs per-track gene annotations, 1D arranged coordinates, connected-component homology family
    IDs, a shared `baclib` `Genomes` synteny graph, and cross-track `SyntenyEdges` so downstream
    `Visualizer` and `LocusComparisonsTsvWriter` perform zero alignment or database compute.
    """

    _key_field: ClassVar[str] = "names"
    _ragged_fields: ClassVar[tuple[str, ...]] = (
        "gene_ids",
        "gene_clusters",
        "gene_products",
        "gene_identities",
        "gene_coverages",
        "gene_depths",
        "gene_flags",
        "homology_ids",
        "plot_intervals",
        "piece_ids",
    )
    _shared_fields: ClassVar[tuple[str, ...]] = ("genomes", "edges")
    _view_type: ClassVar[type[Any] | None] = LocusComparison

    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    samples: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_keywords: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    loci: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    types: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    kinds: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    track_offsets_bp: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    track_orientations: Types.Int8Array = field(default_factory=lambda: Types.EMPTY_I8)
    total_bps: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    n_pieces: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    gene_ids: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    gene_clusters: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    gene_products: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    gene_identities: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    gene_coverages: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    gene_depths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    gene_flags: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    homology_ids: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    plot_intervals: Intervals = field(default_factory=Intervals.empty)
    piece_ids: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    genomes: Genomes = field(default_factory=Genomes.empty)
    edges: SyntenyEdges = field(default_factory=SyntenyEdges.empty)


class LocusComparator(Tool[tuple[Assemblies | LocusCalls | Genomes | AnnotatedSeqs, Databases], LocusComparisons]):
    r"""Hybrid reference + *de novo* locus annotator and pairwise protein synteny engine.

    Accepts `Assemblies` (from `kaptor assemble` or GFA), `LocusCalls`, `Genomes`, `AnnotatedSeqs`,
    or explicit reference selectors (`refs=("kpsc_k:KL1", ...)`) paired with `Databases`, builds
    ordered gene tracks, computes pairwise protein homology via `PairwiseAligner`, clusters shared
    gene families, and aligns colinear horizontal track offsets per scheme.
    """

    streamable: ClassVar[bool] = False
    _EDGE_TOLERANCE_BP: ClassVar[int] = 10
    _TRUNCATION_FRAC: ClassVar[float] = 0.95
    _OVERLAP_FRAC: ClassVar[float] = 0.30
    _MIN_UNANCHORED_BP: ClassVar[int] = 500
    _MAX_PIECE_CONTAINMENT: ClassVar[float] = 0.85

    gene_finder: GeneFinder = field(default_factory=lambda: GeneFinder(meta=True))
    mapper: ReadMapper = field(
        default_factory=lambda: ReadMapper(min_aln_score=20, max_secondary=32, secondary_ratio=0.5)
    )
    aligner: PairwiseAligner = field(default_factory=lambda: PairwiseAligner(emit_cigar=True))
    min_identity: float = 40.0
    min_coverage: float = 50.0
    piece_gap_bp: int = 500
    auto_ref: bool = True
    refs: tuple[str, ...] = ()

    @staticmethod
    def _overlap_fraction(s0: int, e0: int, s1: int, e1: int) -> float:
        ov = min(e0, e1) - max(s0, s1)
        if ov <= 0:
            return 0.0
        denom = min(max(e0 - s0, 1), max(e1 - s1, 1))
        return float(ov) / float(denom)

    @staticmethod
    def _deduplicate_contained_contigs(contigs: Seqs[Any], max_containment: float) -> Seqs[Any]:
        if len(contigs) <= 1:
            return contigs
        order = np.argsort(-contigs.lengths.astype(np.int64)).tolist()
        seeder = MinimizerSeeder(k=15, w=5, canonical=True, hasher=NtHash2.DNA)
        mapper = ReadMapper(aligner=None, split_reads=True, max_secondary=0)
        kept: list[int] = []
        for ci in order:
            c_len = int(contigs.lengths[ci])
            if kept and c_len > 0:
                idx = MapIndexer(seeder=seeder, colorer=None)(contigs[np.array(kept, dtype=np.int32)])
                maps = mapper(contigs[ci : ci + 1], idx)
                if len(maps) > 0:
                    ivs = sorted(
                        zip(maps.query_intervals.starts.tolist(), maps.query_intervals.ends.tolist(), strict=True)
                    )
                    covered, cur_s, cur_e = 0, ivs[0][0], ivs[0][1]
                    for s_i, e_i in ivs[1:]:
                        if s_i <= cur_e:
                            cur_e = max(cur_e, e_i)
                        else:
                            covered += max(0, cur_e - cur_s)
                            cur_s, cur_e = s_i, e_i
                    covered += max(0, cur_e - cur_s)
                    if float(covered) / float(c_len) >= max_containment:
                        continue
            kept.append(ci)
        return contigs[np.sort(np.array(kept, dtype=np.int32))]

    @staticmethod
    def _union_find_families(n_genes: int, edges: SyntenyEdges) -> Types.Int32Array:
        if n_genes == 0:
            return Types.EMPTY_I32
        parent = list(range(n_genes))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        for q_g, t_g in zip(edges.query_genes.tolist(), edges.target_genes.tolist(), strict=True):
            _union(int(q_g), int(t_g))

        roots = [_find(i) for i in range(n_genes)]
        counts: dict[int, int] = {}
        for r in roots:
            counts[r] = counts.get(r, 0) + 1
        fam_map: dict[int, int] = {}
        out = np.full(n_genes, -1, dtype=np.int32)
        for i, r in enumerate(roots):
            if counts[r] >= 2:
                if r not in fam_map:
                    fam_map[r] = len(fam_map)
                out[i] = fam_map[r]
        return out

    @staticmethod
    def _resolve_db_locus(
        dbs: Databases,
        db_keyword: bytes,
        locus_id: bytes,
    ) -> tuple[int, int] | None:
        if len(dbs) == 0 or len(dbs.active_loci) == 0:
            return None
        act = dbs.active_loci
        db_idx = dbs.locus_db_indices
        kw_arr = dbs.keywords[db_idx]
        hits = np.flatnonzero((kw_arr == db_keyword) & (act.seqs.ids == locus_id))
        if len(hits) == 0:
            return None
        g_loc = int(hits[0])
        return int(db_idx[g_loc]), g_loc

    @staticmethod
    def _track_dict(
        name: bytes,
        sample: bytes,
        db_keyword: bytes,
        locus: bytes,
        type_name: bytes,
        kind: bytes,
        *,
        orientation: int = 1,
        total_bp: int = 0,
        n_pieces: int = 1,
        gene_ids: Types.BytesArray = Types.EMPTY_BYTES,
        gene_clusters: Types.BytesArray = Types.EMPTY_BYTES,
        gene_products: Types.BytesArray = Types.EMPTY_BYTES,
        gene_identities: Types.Float32Array = Types.EMPTY_F32,
        gene_coverages: Types.Float32Array = Types.EMPTY_F32,
        gene_depths: Types.Float32Array = Types.EMPTY_F32,
        gene_flags: Types.UInt16Array = Types.EMPTY_U16,
        plot_intervals: Intervals | None = None,
        piece_ids: Types.BytesArray = Types.EMPTY_BYTES,
        proteins: Seqs[Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "sample": sample,
            "db_keyword": db_keyword,
            "locus": locus,
            "type_name": type_name,
            "kind": kind,
            "orientation": orientation,
            "total_bp": total_bp,
            "n_pieces": n_pieces,
            "gene_ids": gene_ids,
            "gene_clusters": gene_clusters,
            "gene_products": gene_products,
            "gene_identities": gene_identities,
            "gene_coverages": gene_coverages,
            "gene_depths": gene_depths,
            "gene_flags": gene_flags,
            "plot_intervals": Intervals.empty() if plot_intervals is None else plot_intervals,
            "piece_ids": piece_ids,
            "proteins": Seqs.empty() if proteins is None else proteins,
        }

    def _build_reference_track(self, dbs: Databases, db_i: int, g_loc: int) -> dict[str, Any]:
        act = dbs.active_loci
        kw_b, loc_b, type_b = bytes(dbs.keywords[db_i]), bytes(act.seqs.ids[g_loc]), bytes(act.serotypes[g_loc])
        g_off, g_len = int(act.offsets[g_loc]), int(act.lengths[g_loc])
        g_sl = slice(g_off, g_off + g_len)
        flags = np.full(
            g_len,
            int(TrackGeneFlags.encode(state=TrackGeneState.NORMAL, is_reference=True, piece_index=0)),
            dtype=np.uint16,
        )
        return self._track_dict(
            b"ref:%b:%b" % (kw_b, loc_b),
            b"reference",
            kw_b,
            loc_b,
            type_b,
            b"reference",
            total_bp=int(act.seqs.lengths[g_loc]),
            gene_ids=act.genes.ids[g_sl],
            gene_clusters=act.gene_clusters[g_sl],
            gene_products=act.gene_products[g_sl],
            gene_identities=np.full(g_len, 100.0, dtype=np.float32),
            gene_coverages=np.full(g_len, 100.0, dtype=np.float32),
            gene_depths=np.zeros(g_len, dtype=np.float32),
            gene_flags=flags,
            plot_intervals=act.gene_intervals[g_sl],
            piece_ids=np.full(g_len, loc_b, dtype=f"|S{max(len(loc_b), 1)}") if g_len > 0 else Types.EMPTY_BYTES,
            proteins=act.translations[g_sl],
        )

    def _build_call_tracks(self, calls: LocusCalls, dbs: Databases) -> list[dict[str, Any]]:
        tracks: list[dict[str, Any]] = []
        act = dbs.active_loci
        for i in range(len(calls)):
            samp_b = bytes(calls.samples[i])
            kw_b = bytes(calls.db_keywords[i])
            loc_b = bytes(calls.loci[i])
            type_b = bytes(calls.types[i])
            gc = calls[i].gene_calls
            n_g = len(gc)
            resolved = self._resolve_db_locus(dbs, kw_b, loc_b)
            if resolved is not None:
                _, g_loc = resolved
                r_off = int(act.offsets[g_loc])
                r_len = int(act.lengths[g_loc])
                r_sl = slice(r_off, r_off + r_len)
                if r_len == n_g:
                    ivs = act.gene_intervals[r_sl]
                    prots = act.translations[r_sl]
                    prods = act.gene_products[r_sl]
                    tot_bp = int(act.seqs.lengths[g_loc])
                else:
                    starts = np.arange(n_g, dtype=np.int32) * 1000
                    ivs = Intervals(starts, starts + 900, np.ones(n_g, dtype=np.int8))
                    prots = Seqs.from_parts([bytes(x) for x in gc.gene_ids.tolist()], [b""] * n_g)
                    prods = np.full(n_g, b"", dtype="|S1")
                    tot_bp = max(n_g * 1000, 1)
            else:
                starts = np.arange(n_g, dtype=np.int32) * 1000
                ivs = Intervals(starts, starts + 900, np.ones(n_g, dtype=np.int8))
                prots = Seqs.from_parts([bytes(x) for x in gc.gene_ids.tolist()], [b""] * n_g)
                prods = np.full(n_g, b"", dtype="|S1")
                tot_bp = max(n_g * 1000, 1)

            flags = np.array(
                [
                    int(TrackGeneFlags.encode(state=TrackGeneState(int(st)), is_reference=False, piece_index=0))
                    for st in gc.states.tolist()
                ],
                dtype=np.uint16,
            )
            tracks.append(
                {
                    "name": b"%b:%b:%b" % (samp_b, kw_b, loc_b),
                    "sample": samp_b,
                    "db_keyword": kw_b,
                    "locus": loc_b,
                    "type_name": type_b,
                    "kind": b"call",
                    "orientation": 1,
                    "total_bp": tot_bp,
                    "n_pieces": max(int(calls.n_pieces[i]), 1),
                    "gene_ids": gc.gene_ids,
                    "gene_clusters": gc.gene_clusters,
                    "gene_products": prods,
                    "gene_identities": gc.protein_identities,
                    "gene_coverages": (gc.breadths * np.float32(100.0)).astype(np.float32),
                    "gene_depths": gc.mean_depths,
                    "gene_flags": flags,
                    "plot_intervals": ivs,
                    "piece_ids": np.full(n_g, loc_b, dtype=f"|S{max(len(loc_b), 1)}") if n_g > 0 else Types.EMPTY_BYTES,
                    "proteins": prots,
                }
            )
        return tracks

    def _annotate_assembly_record(self, asm_one: Assemblies, dbs: Databases) -> dict[str, Any]:
        rec_name = bytes(asm_one.names[0]) if len(asm_one.names) > 0 else b"assembly"
        samp_b, kw_b, loc_b = LocusAssembler.parse_name(rec_name)
        contigs = WalkSpeller(walker=None)(asm_one) if len(asm_one.paths) > 0 else WalkSpeller()(asm_one)
        if len(contigs) == 0:
            contigs = asm_one.active_contigs
        contigs = self._deduplicate_contained_contigs(contigs, self._MAX_PIECE_CONTAINMENT)
        if len(contigs) == 0:
            return self._track_dict(rec_name, samp_b, kw_b, loc_b, b"", b"assembly", n_pieces=0)

        resolved = self._resolve_db_locus(dbs, kw_b, loc_b) if kw_b else None
        type_b = b""
        id_thresh = 82.5
        db_loci = dbs.active_loci
        ref_gene_slice: slice | None = None
        if resolved is not None:
            db_i, g_loc = resolved
            type_b = bytes(db_loci.serotypes[g_loc])
            id_thresh = float(dbs.id_thresholds[db_i])
            r_off, r_len = int(db_loci.offsets[g_loc]), int(db_loci.lengths[g_loc])
            ref_gene_slice = slice(r_off, r_off + r_len)
        elif len(dbs) > 0 and kw_b:
            db_hits = np.flatnonzero(dbs.keywords == kw_b)
            if len(db_hits) > 0:
                db_i = int(db_hits[0])
                id_thresh = float(dbs.id_thresholds[db_i])

        # 1. Map reference database genes onto spelled contigs (prefer matched locus genes, fallback full DB)
        ref_hits_by_ctg: dict[int, list[dict[str, Any]]] = {c: [] for c in range(len(contigs))}
        if len(db_loci) > 0 and len(db_loci.genes) > 0:
            if ref_gene_slice is not None:
                ref_genes = db_loci.genes[ref_gene_slice]
                ref_prots = db_loci.translations[ref_gene_slice]
                ref_clusters = db_loci.gene_clusters[ref_gene_slice]
                ref_products = db_loci.gene_products[ref_gene_slice]
                ref_strands = db_loci.gene_intervals.strands[ref_gene_slice]
                ref_pos = db_loci.gene_positions[ref_gene_slice]
            else:
                ref_genes = db_loci.genes
                ref_prots = db_loci.translations
                ref_clusters = db_loci.gene_clusters
                ref_products = db_loci.gene_products
                ref_strands = db_loci.gene_intervals.strands
                ref_pos = db_loci.gene_positions

            seeder = MinimizerSeeder(k=15, w=10, canonical=True, hasher=NtHash2.DNA)
            ctg_idx = MapIndexer(seeder=seeder, colorer=None)(contigs)
            maps = self.mapper(ref_genes, ctg_idx)
            if len(maps) > 0:
                hit_order = np.argsort(-maps.scores.astype(np.int64))
                chosen_by_ctg: dict[int, list[tuple[int, int, int, int]]] = {c: [] for c in range(len(contigs))}
                for h_i in hit_order.tolist():
                    c_i, q_i = int(maps.target_indices[h_i]), int(maps.query_indices[h_i])
                    ts, te = int(maps.target_intervals.starts[h_i]), int(maps.target_intervals.ends[h_i])
                    st = int(maps.query_intervals.strands[h_i])
                    if te - ts < 60 or any(
                        self._overlap_fraction(ts, te, es, ee) >= self._OVERLAP_FRAC
                        for es, ee, _, _ in chosen_by_ctg[c_i]
                    ):
                        continue
                    chosen_by_ctg[c_i].append((ts, te, st, q_i))

                ext_meta = [(c_i, ts, te, st, q_i) for c_i, items in chosen_by_ctg.items() for ts, te, st, q_i in items]
                if ext_meta:
                    extracted = contigs.extract(
                        np.array([m[0] for m in ext_meta], dtype=np.int32),
                        np.array([m[1] for m in ext_meta], dtype=np.int32),
                        np.array([m[2] for m in ext_meta], dtype=np.int32),
                        np.array([m[3] for m in ext_meta], dtype=np.int8),
                    )
                    trans = extracted.translate(code=GeneticCode.BACTERIAL, to_stop=True)
                    q_ref_idx = np.array([m[4] for m in ext_meta], dtype=np.int32)
                    p_alns = self.aligner(
                        trans,
                        ref_prots,
                        query_indices=np.arange(len(trans), dtype=np.int32),
                        target_indices=q_ref_idx,
                        emit_cigar=True,
                    )
                    aln_by_row: dict[int, int] = {int(p_alns.query_indices[k]): k for k in range(len(p_alns))}
                    for r_i, (c_i, ts, te, st, q_i) in enumerate(ext_meta):
                        ctg_len = int(contigs.lengths[c_i])
                        ref_aa_len = max(int(ref_prots.lengths[q_i]), 1)
                        obs_aa_len = int(trans.lengths[r_i])
                        pident = 0.0
                        pcov = min(100.0, float(te - ts) * 100.0 / float(max(int(ref_genes.lengths[q_i]), 1)))
                        if (ak := aln_by_row.get(r_i)) is not None:
                            cols = int(p_alns.matches[ak]) + int(p_alns.mismatches[ak]) + int(p_alns.gaps[ak])
                            denom = max(cols, ref_aa_len, 1)
                            pident = float(p_alns.matches[ak]) * 100.0 / float(denom)
                        near_edge = ts <= self._EDGE_TOLERANCE_BP or (ctg_len - te) <= self._EDGE_TOLERANCE_BP
                        ret_frac = float(obs_aa_len) / float(ref_aa_len)
                        if near_edge and ret_frac < self._TRUNCATION_FRAC:
                            state = TrackGeneState.PARTIAL
                        elif ret_frac < self._TRUNCATION_FRAC:
                            state = TrackGeneState.TRUNCATED
                        elif pident < id_thresh:
                            state = TrackGeneState.NOVEL
                        else:
                            state = TrackGeneState.NORMAL
                        ref_hits_by_ctg[c_i].append(
                            {
                                "start": ts,
                                "end": te,
                                "strand": 1 if st >= 0 else -1,
                                "ref_strand": 1 if int(ref_strands[q_i]) >= 0 else -1,
                                "ref_pos": int(ref_pos[q_i]),
                                "gene_id": bytes(ref_genes.ids[q_i]),
                                "cluster": bytes(ref_clusters[q_i]),
                                "product": bytes(ref_products[q_i]),
                                "identity": pident,
                                "coverage": pcov,
                                "state": state,
                                "protein": bytes(trans[r_i].seq),
                            }
                        )

        # Drop tiny unanchored slivers (< 500 bp with 0 reference hits) when anchored contigs exist
        has_anchored = any(len(v) > 0 for v in ref_hits_by_ctg.values())
        kept_ctg_indices = [
            c_i
            for c_i in range(len(contigs))
            if not (
                has_anchored and len(ref_hits_by_ctg[c_i]) == 0 and int(contigs.lengths[c_i]) < self._MIN_UNANCHORED_BP
            )
        ]

        # 2. Orient contigs colinearly with reference gene strands and order pieces by median reference position
        oriented_seqs: list[bytes] = []
        oriented_ids: list[bytes] = []
        piece_order_keys: list[tuple[float, int]] = []
        oriented_hits: list[list[dict[str, Any]]] = []
        flipped_count = 0

        for slot_i, c_i in enumerate(kept_ctg_indices):
            c_len = int(contigs.lengths[c_i])
            c_hits = ref_hits_by_ctg[c_i]
            same_votes = sum(1 for h in c_hits if h["strand"] == h["ref_strand"])
            opp_votes = len(c_hits) - same_votes
            flip = opp_votes > same_votes
            if flip:
                flipped_count += 1
                c_seq = bytes(contigs[c_i : c_i + 1].reverse_complement()[0].seq)
                adj_hits = [
                    {**h, "start": c_len - h["end"], "end": c_len - h["start"], "strand": -h["strand"]} for h in c_hits
                ]
            else:
                c_seq = bytes(contigs[c_i].seq)
                adj_hits = list(c_hits)
            oriented_seqs.append(c_seq)
            oriented_ids.append(bytes(contigs.ids[c_i]))
            oriented_hits.append(adj_hits)
            med_pos = float(np.median([h["ref_pos"] for h in adj_hits])) if adj_hits else float(10_000 + slot_i)
            piece_order_keys.append((med_pos, slot_i))

        piece_order = [c_i for _, c_i in sorted(piece_order_keys)]
        ordered_contigs = Seqs.from_parts(
            [oriented_ids[c] for c in piece_order],
            [oriented_seqs[c] for c in piece_order],
        )

        # 3. De novo GeneFinder pass to recover unannotated / inserted ORFs (IS elements, novel genes)
        pred_genes = self.gene_finder(ordered_contigs)
        pred_prots = (
            pred_genes.translate(code=GeneticCode.BACTERIAL, to_stop=True) if len(pred_genes) > 0 else Seqs.empty()
        )
        denovo_by_slot: dict[int, list[dict[str, Any]]] = {slot: [] for slot in range(len(piece_order))}
        for g_i in range(len(pred_genes)):
            slot = int(pred_genes.contig_indices[g_i])
            gs = int(pred_genes.intervals.starts[g_i])
            ge = int(pred_genes.intervals.ends[g_i])
            gst = 1 if int(pred_genes.intervals.strands[g_i]) >= 0 else -1
            existing = oriented_hits[piece_order[slot]]
            if any(self._overlap_fraction(gs, ge, h["start"], h["end"]) >= self._OVERLAP_FRAC for h in existing):
                continue
            orf_id = bytes(pred_genes.seqs.ids[g_i]) or (b"orf_%d_%d" % (slot + 1, g_i + 1))
            denovo_by_slot[slot].append(
                {
                    "start": gs,
                    "end": ge,
                    "strand": gst,
                    "gene_id": orf_id,
                    "cluster": b"",
                    "product": b"de novo ORF",
                    "identity": 0.0,
                    "coverage": 100.0,
                    "state": TrackGeneState.DE_NOVO,
                    "protein": bytes(pred_prots[g_i].seq),
                }
            )

        # 4. Arrange 1D coordinates across pieces separated by piece_gap_bp
        cursor = 0
        out_ids: list[bytes] = []
        out_clusters: list[bytes] = []
        out_products: list[bytes] = []
        out_ident: list[float] = []
        out_cov: list[float] = []
        out_flags: list[int] = []
        out_starts: list[int] = []
        out_ends: list[int] = []
        out_strands: list[int] = []
        out_pieces: list[bytes] = []
        out_prots: list[bytes] = []

        for slot, c_i in enumerate(piece_order):
            p_len = int(ordered_contigs.lengths[slot])
            p_id = oriented_ids[c_i]
            combined = sorted([*oriented_hits[c_i], *denovo_by_slot[slot]], key=lambda h: (h["start"], h["end"]))
            for h in combined:
                out_ids.append(h["gene_id"])
                out_clusters.append(h["cluster"])
                out_products.append(h["product"])
                out_ident.append(float(h["identity"]))
                out_cov.append(float(h["coverage"]))
                out_flags.append(int(TrackGeneFlags.encode(state=h["state"], is_reference=False, piece_index=slot)))
                out_starts.append(cursor + int(h["start"]))
                out_ends.append(cursor + int(h["end"]))
                out_strands.append(int(h["strand"]))
                out_pieces.append(p_id)
                out_prots.append(h["protein"])
            cursor += p_len + self.piece_gap_bp

        total_bp = max(0, cursor - self.piece_gap_bp)
        n_g = len(out_ids)
        return self._track_dict(
            rec_name,
            samp_b,
            kw_b,
            loc_b,
            type_b,
            b"assembly",
            orientation=-1 if flipped_count > max(len(kept_ctg_indices), 1) / 2 else 1,
            total_bp=total_bp,
            n_pieces=len(piece_order),
            gene_ids=np.array(out_ids, dtype="S") if n_g else Types.EMPTY_BYTES,
            gene_clusters=np.array(out_clusters, dtype="S") if n_g else Types.EMPTY_BYTES,
            gene_products=np.array(out_products, dtype="S") if n_g else Types.EMPTY_BYTES,
            gene_identities=np.array(out_ident, dtype=np.float32),
            gene_coverages=np.array(out_cov, dtype=np.float32),
            gene_depths=np.zeros(n_g, dtype=np.float32),
            gene_flags=np.array(out_flags, dtype=np.uint16),
            plot_intervals=Intervals(
                np.array(out_starts, dtype=np.int32),
                np.array(out_ends, dtype=np.int32),
                np.array(out_strands, dtype=np.int8),
            )
            if n_g
            else Intervals.empty(),
            piece_ids=np.array(out_pieces, dtype="S") if n_g else Types.EMPTY_BYTES,
            proteins=Seqs.from_parts(out_ids, out_prots) if n_g else Seqs.empty(),
        )

    def _build_genome_tracks(self, batch: Genomes | AnnotatedSeqs) -> list[dict[str, Any]]:
        tracks: list[dict[str, Any]] = []
        for i in range(len(batch)):
            if isinstance(batch, AnnotatedSeqs):
                rec_id, tot_bp = bytes(batch.seqs.ids[i]), int(batch.seqs.lengths[i])
                feats = batch[i].features
                cds_mask = feats.keys == np.uint8(int(FeatureKey.CDS))
                if bool(np.any(cds_mask)):
                    ivs = feats.intervals[cds_mask]
                    n_g = len(ivs)
                    prots = (
                        batch.seqs[i : i + 1]
                        .extract(np.zeros(n_g, dtype=np.int32), ivs.starts, ivs.ends, ivs.strands)
                        .translate(code=GeneticCode.BACTERIAL, to_stop=True)
                    )
                    g_ids = np.array([b"%b_g%d" % (rec_id, j + 1) for j in range(n_g)], dtype="S")
                else:
                    pred = self.gene_finder(batch.seqs[i : i + 1])
                    ivs, n_g = pred.intervals, len(pred.intervals)
                    prots = pred.translate(code=GeneticCode.BACTERIAL, to_stop=True) if n_g > 0 else Seqs.empty()
                    g_ids = pred.seqs.ids if n_g > 0 else Types.EMPTY_BYTES
            else:
                gv = batch[i]
                rec_id = bytes(gv.name) if len(bytes(gv.name)) > 0 else (b"genome_%d" % (i + 1))
                tot_bp, ivs = int(gv.length_bp), gv.intervals
                n_g = len(ivs)
                prots = gv.seqs if len(gv.seqs) == n_g else Seqs.empty()
                g_ids = (
                    prots.ids
                    if len(prots) == n_g
                    else (
                        np.array([b"%b_g%d" % (rec_id, j + 1) for j in range(n_g)], dtype="S")
                        if n_g
                        else Types.EMPTY_BYTES
                    )
                )
            tracks.append(
                self._track_dict(
                    rec_id,
                    rec_id,
                    b"",
                    rec_id,
                    b"",
                    b"genome",
                    total_bp=tot_bp,
                    gene_ids=g_ids,
                    gene_clusters=np.full(n_g, b"", dtype="|S1") if n_g else Types.EMPTY_BYTES,
                    gene_products=np.full(n_g, b"", dtype="|S1") if n_g else Types.EMPTY_BYTES,
                    gene_identities=np.zeros(n_g, dtype=np.float32),
                    gene_coverages=np.full(n_g, 100.0, dtype=np.float32),
                    gene_depths=np.zeros(n_g, dtype=np.float32),
                    gene_flags=np.full(n_g, int(TrackGeneFlags.encode(state=TrackGeneState.NORMAL)), dtype=np.uint16),
                    plot_intervals=ivs,
                    piece_ids=np.full(n_g, rec_id, dtype=f"|S{max(len(rec_id), 1)}") if n_g else Types.EMPTY_BYTES,
                    proteins=prots,
                )
            )
        return tracks

    def _compute_synteny_edges(
        self,
        n_tracks: int,
        track_dbs: Types.BytesArray,
        track_offsets: Types.Int32Array,
        track_lengths: Types.Int32Array,
        gene_flags: Types.UInt16Array,
        all_prots: Seqs[Any],
    ) -> SyntenyEdges:
        if n_tracks < 2 or len(all_prots) == 0:
            return SyntenyEdges.empty()
        states = TrackGeneFlags.STATE.extract_array(gene_flags)
        valid = (states != np.uint16(int(TrackGeneState.MISSING))) & (all_prots.lengths >= 10)

        q_tracks: list[int] = []
        t_tracks: list[int] = []
        q_genes: list[int] = []
        t_genes: list[int] = []
        idents: list[float] = []
        covs: list[float] = []
        scores: list[int] = []

        for ti in range(n_tracks):
            db_i = bytes(track_dbs[ti])
            s_i, e_i = int(track_offsets[ti]), int(track_offsets[ti]) + int(track_lengths[ti])
            idx_i = np.flatnonzero(valid[s_i:e_i]).astype(np.int32) + s_i
            if len(idx_i) == 0:
                continue
            for tj in range(ti + 1, n_tracks):
                db_j = bytes(track_dbs[tj])
                if db_i and db_j and db_i != db_j:
                    continue
                s_j, e_j = int(track_offsets[tj]), int(track_offsets[tj]) + int(track_lengths[tj])
                idx_j = np.flatnonzero(valid[s_j:e_j]).astype(np.int32) + s_j
                if len(idx_j) == 0:
                    continue
                q_arr = np.repeat(idx_i, len(idx_j))
                t_arr = np.tile(idx_j, len(idx_i))
                alns = self.aligner(all_prots, all_prots, query_indices=q_arr, target_indices=t_arr, emit_cigar=True)
                best_per_q: dict[int, tuple[int, float, float, int]] = {}
                for k in range(len(alns)):
                    qg = int(alns.query_indices[k])
                    tg = int(alns.target_indices[k])
                    cols = int(alns.matches[k]) + int(alns.mismatches[k]) + int(alns.gaps[k])
                    if cols <= 0:
                        continue
                    q_len = max(int(all_prots.lengths[qg]), 1)
                    t_len = max(int(all_prots.lengths[tg]), 1)
                    pident = float(alns.matches[k]) * 100.0 / float(max(cols, min(q_len, t_len)))
                    pcov = float(int(alns.matches[k]) + int(alns.mismatches[k])) * 100.0 / float(max(q_len, t_len))
                    sc = int(alns.scores[k])
                    if pident >= self.min_identity and pcov >= self.min_coverage:
                        prev = best_per_q.get(qg)
                        if prev is None or sc > prev[3]:
                            best_per_q[qg] = (tg, pident, pcov, sc)
                for qg, (tg, pid, cov, sc) in best_per_q.items():
                    q_tracks.append(ti)
                    t_tracks.append(tj)
                    q_genes.append(qg)
                    t_genes.append(tg)
                    idents.append(pid)
                    covs.append(cov)
                    scores.append(sc)

        if not q_tracks:
            return SyntenyEdges.empty()
        return SyntenyEdges(
            query_tracks=np.array(q_tracks, dtype=np.uint32),
            target_tracks=np.array(t_tracks, dtype=np.uint32),
            query_genes=np.array(q_genes, dtype=np.uint32),
            target_genes=np.array(t_genes, dtype=np.uint32),
            identities=np.array(idents, dtype=np.float32),
            coverages=np.array(covs, dtype=np.float32),
            scores=np.array(scores, dtype=np.int32),
        )

    @staticmethod
    def _align_track_offsets(
        n_tracks: int,
        track_dbs: Types.BytesArray,
        track_offsets: Types.Int32Array,
        track_lengths: Types.Int32Array,
        plot_intervals: Intervals,
        edges: SyntenyEdges,
    ) -> Types.Int32Array:
        offsets_bp = np.zeros(n_tracks, dtype=np.float64)
        if n_tracks <= 1 or len(plot_intervals) == 0:
            return offsets_bp.astype(np.int32)

        by_db: dict[bytes, list[int]] = {}
        for ti in range(n_tracks):
            by_db.setdefault(bytes(track_dbs[ti]), []).append(ti)

        for grp in by_db.values():
            if len(grp) <= 1:
                continue
            for pos in range(1, len(grp)):
                ti = grp[pos]
                for prev_pos in range(pos - 1, -1, -1):
                    tp = grp[prev_pos]
                    m = (edges.query_tracks == np.uint32(tp)) & (edges.target_tracks == np.uint32(ti))
                    if bool(np.any(m)):
                        q_s = plot_intervals.starts[edges.query_genes[m]]
                        t_s = plot_intervals.starts[edges.target_genes[m]]
                        offsets_bp[ti] = float(np.median((q_s + offsets_bp[tp]) - t_s))
                        break
            mins: list[float] = []
            for ti in grp:
                o, ln = int(track_offsets[ti]), int(track_lengths[ti])
                if ln > 0:
                    mins.append(float(np.min(plot_intervals.starts[o : o + ln])) + offsets_bp[ti])
            if mins:
                shift = min(mins)
                for ti in grp:
                    offsets_bp[ti] -= shift
        return np.round(offsets_bp).astype(np.int32)

    @staticmethod
    def _dedup_name(name: bytes, seen: dict[bytes, int]) -> bytes:
        count = seen.get(name, 0)
        seen[name] = count + 1
        return name if count == 0 else (b"%b#%d" % (name, count + 1))

    @staticmethod
    def _load_source(src: Any) -> Any:
        if isinstance(src, (Assemblies, LocusCalls, Genomes, AnnotatedSeqs, LocusComparisons)):
            return src
        p = Path(src)
        fmt = BioFormat.from_path(p)
        if fmt is BioFormat.GFA:
            return BioIO.read(p, Assemblies, fmt=BioFormat.GFA)
        if fmt is BioFormat.BACZ:
            return BioIO.read(p)
        return BioIO.read(p, AnnotatedSeqs)

    def compare_sources(self, sources: Sequence[Any], dbs: Databases) -> LocusComparisons:
        r"""Build a unified [`LocusComparisons`][kaptor.viz.compare.LocusComparisons] from mixed inputs and `refs`."""
        tracks: list[dict[str, Any]] = []
        seen_refs: set[tuple[bytes, bytes]] = set()

        for raw_src in sources:
            obj = self._load_source(raw_src)
            if isinstance(obj, Assemblies):
                for i in range(len(obj)):
                    tr = self._annotate_assembly_record(obj[i : i + 1], dbs)
                    tracks.append(tr)
                    if self.auto_ref and tr["db_keyword"] and tr["locus"]:
                        key = (tr["db_keyword"], tr["locus"])
                        if key not in seen_refs and (res := self._resolve_db_locus(dbs, *key)) is not None:
                            tracks.append(self._build_reference_track(dbs, *res))
                            seen_refs.add(key)
            elif isinstance(obj, LocusCalls):
                for tr in self._build_call_tracks(obj, dbs):
                    tracks.append(tr)
                    if self.auto_ref and tr["db_keyword"] and tr["locus"]:
                        key = (tr["db_keyword"], tr["locus"])
                        if key not in seen_refs and (res := self._resolve_db_locus(dbs, *key)) is not None:
                            tracks.append(self._build_reference_track(dbs, *res))
                            seen_refs.add(key)
            elif isinstance(obj, (Genomes, AnnotatedSeqs)):
                tracks.extend(self._build_genome_tracks(obj))
            else:
                raise TypeError(
                    f"Unsupported input type for LocusComparator: {type(obj).__name__}; "
                    "expected Assemblies, LocusCalls, Genomes, or AnnotatedSeqs."
                )

        for spec in self.refs:
            kw_s, sep, loc_s = spec.partition(":")
            if not sep or not kw_s or not loc_s:
                raise ValueError(f"Reference selector must use '<db>:<locus>' format, got {spec!r}.")
            key = (kw_s.encode("utf-8"), loc_s.encode("utf-8"))
            if key in seen_refs:
                continue
            resolved = self._resolve_db_locus(dbs, *key)
            if resolved is None:
                raise KeyError(f"Reference locus {spec!r} not found in Databases.")
            tracks.append(self._build_reference_track(dbs, *resolved))
            seen_refs.add(key)

        if not tracks:
            return LocusComparisons.empty()

        seen_names: dict[bytes, int] = {}
        names_arr = np.array([self._dedup_name(t["name"], seen_names) for t in tracks], dtype="S")
        samples_arr = np.array([t["sample"] for t in tracks], dtype="S")
        dbs_arr = np.array([t["db_keyword"] for t in tracks], dtype="S")
        loci_arr = np.array([t["locus"] for t in tracks], dtype="S")
        types_arr = np.array([t["type_name"] for t in tracks], dtype="S")
        kinds_arr = np.array([t["kind"] for t in tracks], dtype="S")
        orient_arr = np.array([int(t["orientation"]) for t in tracks], dtype=np.int8)
        tot_bp_arr = np.array([int(t["total_bp"]) for t in tracks], dtype=np.int32)
        n_pieces_arr = np.array([int(t["n_pieces"]) for t in tracks], dtype=np.uint16)

        g_lens = np.array([len(t["gene_ids"]) for t in tracks], dtype=np.int32)
        g_offs = RaggedBatch.lengths_to_offsets(g_lens)
        tot_g = int(g_lens.sum())

        if tot_g > 0:
            gene_ids = np.concatenate([t["gene_ids"] for t in tracks if len(t["gene_ids"]) > 0])
            gene_clusters = np.concatenate([t["gene_clusters"] for t in tracks if len(t["gene_clusters"]) > 0])
            gene_products = np.concatenate([t["gene_products"] for t in tracks if len(t["gene_products"]) > 0])
            gene_identities = np.concatenate([t["gene_identities"] for t in tracks if len(t["gene_identities"]) > 0])
            gene_coverages = np.concatenate([t["gene_coverages"] for t in tracks if len(t["gene_coverages"]) > 0])
            gene_depths = np.concatenate([t["gene_depths"] for t in tracks if len(t["gene_depths"]) > 0])
            gene_flags = np.concatenate([t["gene_flags"] for t in tracks if len(t["gene_flags"]) > 0])
            plot_intervals = Intervals.concat([t["plot_intervals"] for t in tracks if len(t["plot_intervals"]) > 0])
            piece_ids = np.concatenate([t["piece_ids"] for t in tracks if len(t["piece_ids"]) > 0])
            all_prots = Seqs.concat([t["proteins"] for t in tracks if len(t["proteins"]) > 0])
        else:
            gene_ids = Types.EMPTY_BYTES
            gene_clusters = Types.EMPTY_BYTES
            gene_products = Types.EMPTY_BYTES
            gene_identities = Types.EMPTY_F32
            gene_coverages = Types.EMPTY_F32
            gene_depths = Types.EMPTY_F32
            gene_flags = Types.EMPTY_U16
            plot_intervals = Intervals.empty()
            piece_ids = Types.EMPTY_BYTES
            all_prots = Seqs.empty()

        edges = self._compute_synteny_edges(len(tracks), dbs_arr, g_offs, g_lens, gene_flags, all_prots)
        homology_ids = self._union_find_families(tot_g, edges)
        track_offsets_bp = self._align_track_offsets(len(tracks), dbs_arr, g_offs, g_lens, plot_intervals, edges)

        g_indptr = np.empty(len(tracks) + 1, dtype=np.int32)
        g_indptr[0] = 0
        np.cumsum(g_lens, out=g_indptr[1:])
        genomes = (
            Genomes.from_linear_inputs(
                plot_intervals,
                None,
                genome_offsets=g_indptr,
                contig_lengths=np.maximum(tot_bp_arr, 1),
                names=names_arr,
                seqs=all_prots,
            )
            if tot_g > 0
            else Genomes.empty()
        )

        return LocusComparisons(
            names=names_arr,
            samples=samples_arr,
            db_keywords=dbs_arr,
            loci=loci_arr,
            types=types_arr,
            kinds=kinds_arr,
            track_offsets_bp=track_offsets_bp,
            track_orientations=orient_arr,
            total_bps=tot_bp_arr,
            n_pieces=n_pieces_arr,
            gene_ids=gene_ids,
            gene_clusters=gene_clusters,
            gene_products=gene_products,
            gene_identities=gene_identities,
            gene_coverages=gene_coverages,
            gene_depths=gene_depths,
            gene_flags=gene_flags,
            homology_ids=homology_ids,
            plot_intervals=plot_intervals,
            piece_ids=piece_ids,
            offsets=g_offs,
            lengths=g_lens,
            genomes=genomes,
            edges=edges,
        )

    def __call__(
        self,
        inputs: Assemblies | LocusCalls | Genomes | AnnotatedSeqs,
        dbs: Databases,
        /,
    ) -> LocusComparisons:
        r"""Annotate `inputs`, resolve matched/explicit reference loci in `dbs`, and compute synteny."""
        return self.compare_sources([inputs], dbs)
