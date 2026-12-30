r"""Tab-separated (TSV) writers and multi-file exporter for kaptor `.bacz` results.

Each kaptor result container has a matching `TsvWriter` subclass:

- [`LocusCallsTsvWriter`][kaptor.tsv.LocusCallsTsvWriter]: tidy per-locus call table (`calls`) for
  [`LocusCalls`][kaptor.typing.LocusCalls], with `[0, 1]` ratios, closed gene-state counts, and
  pipe-joined `TypingProblem` flags.
- [`ScreenHitsTsvWriter`][kaptor.tsv.ScreenHitsTsvWriter]: candidate-locus screening table (`hits`)
  for [`ScreenHits`][kaptor.screen.ScreenHits].
- [`AssembliesTsvWriter`][kaptor.tsv.AssembliesTsvWriter]: locus assembly tables (`loci`,
  `unitigs`, or `links`) for `baclib` `Assemblies`.
- [`LocusComparisonsTsvWriter`][kaptor.tsv.LocusComparisonsTsvWriter]: locus synteny comparison
  tables (`tracks`, `genes`, or `edges`) for [`LocusComparisons`][kaptor.viz.compare.LocusComparisons].
- [`DatabasesTsvWriter`][kaptor.tsv.DatabasesTsvWriter]: reference database tables (`databases` or
  `loci`) for [`Databases`][kaptor.db.models.Databases].
- [`KaptorTsv`][kaptor.tsv.KaptorTsv]: auto-detects `.bacz` types, combines one or more matching
  `.bacz` files (or piped `stdin`) under one header, and writes plain, compressed, or `stdout`
  TSV output.

Examples:
    Serialize locus calls directly to TSV bytes with a selected column subset:

    ```python
    from kaptor.tsv import LocusCallsTsvWriter
    from kaptor.typing import LocusCall

    calls = LocusCall(
        b"SGH10", b"kpsc_k", b"KL1", type_name=b"K1", depth=42.5, percent_coverage=100.0, percent_identity=99.8
    ).to_batch()
    raw = LocusCallsTsvWriter.to_bytes(calls, columns=["sample", "db", "locus", "type", "typeable"])
    assert raw.decode().splitlines() == ["sample\tdb\tlocus\ttype\ttypeable", "SGH10\tkpsc_k\tKL1\tK1\ttrue"]
    ```
"""

import time
from collections.abc import Buffer, Generator, Mapping, Sequence
from contextlib import contextmanager
from io import BufferedIOBase, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Never, final

import numpy as np
from baclib.io.bacz import BaczReader
from baclib.io.tsv import TsvWriter
from baclib.seq.assembly import Assemblies, Assembly, ContigEdge, ContigNode
from baclib.struct import Batch, View
from baclib.types import Types

from kaptor.assemble import LocusAssembler
from kaptor.db.models import Database, Databases
from kaptor.events import StepEvent
from kaptor.pipeline import ReadIngestor
from kaptor.screen import ScreenHit, ScreenHits
from kaptor.typing import GeneState, LocusCall, LocusCalls, TypingProblem
from kaptor.viz.compare import LocusComparison, LocusComparisons, TrackGeneFlags, TrackGeneState


class _MultiTableTsvWriter[T: View[Any], B: Batch[Any]](TsvWriter[T, B]):
    r"""Shared multi-table [`TsvWriter`][baclib.io.tsv.TsvWriter] base validating `table` against `TABLES`."""

    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {}
    DEFAULT_TABLE: ClassVar[str] = ""

    __slots__ = ("_table",)

    def __init__(
        self,
        handle: IO[bytes] | BufferedIOBase | RawIOBase,
        *,
        table: str | None = None,
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
    ) -> None:
        eff_table = self.DEFAULT_TABLE if table is None else table
        if eff_table not in self.TABLES:
            valid = ", ".join(self.TABLES)
            raise ValueError(f"Unsupported table {eff_table!r} for {type(self).__name__}; choose from {valid}.")
        self._table: str = eff_table
        super().__init__(
            handle,
            columns=columns,
            header=header,
            sep=sep,
            na_rep=na_rep,
            float_precision=float_precision,
        )

    @property
    def table(self) -> str:
        r"""Active table view name."""
        return self._table

    def _default_columns(self, batch: Any = None) -> tuple[str, ...]:
        return self.TABLES[self._table]


class LocusCallsTsvWriter(TsvWriter[LocusCall, LocusCalls]):
    r"""TSV writer for [`LocusCalls`][kaptor.typing.LocusCalls] tidy per-locus call rows.

    Emits strictly scalar locus-level metrics with all bounded ratios (`scheme_proportion`,
    `sample_proportion`, `completeness`, `coverage`, `identity`) normalized to [0.0, 1.0],
    closed `GeneState` counts (`genes_found + partial_genes + missing_genes == genes_total`),
    and pipe-joined [`TypingProblem`][kaptor.typing.TypingProblem] flags (`NONE` when clean).

    Attributes:
        COLUMNS: Default ordered schema for the `calls` table.
    """

    COLUMNS: ClassVar[tuple[str, ...]] = (
        "sample",
        "db",
        "db_version",
        "taxon",
        "locus",
        "type",
        "typeable",
        "depth",
        "scheme_proportion",
        "sample_proportion",
        "rate",
        "assigned_reads",
        "exclusive_reads",
        "completeness",
        "coverage",
        "identity",
        "genes_found",
        "genes_total",
        "partial_genes",
        "missing_genes",
        "novel_genes",
        "truncated_genes",
        "n_pieces",
        "n_breakpoints",
        "flags",
    )

    @staticmethod
    def _count_gene_state(batch: LocusCalls, target: GeneState) -> Types.UInt16Array:
        n = len(batch)
        if n == 0:
            return Types.EMPTY_U16
        s, e = batch.active_bounds
        if e <= s:
            return np.zeros(n, dtype=np.uint16)
        seg = batch.segment_ids
        mask = batch.gene_calls.states[s:e] == np.uint8(int(target))
        return np.bincount(seg[mask], minlength=n).astype(np.uint16)

    def _extract_columns(self, batch: LocusCalls, names: tuple[str, ...]) -> Mapping[str, Any]:
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "sample":
                    out[name] = batch.samples
                case "db":
                    out[name] = batch.db_keywords
                case "db_version":
                    out[name] = batch.db_versions
                case "taxon":
                    out[name] = batch.db_taxa
                case "locus":
                    out[name] = batch.loci
                case "type":
                    out[name] = batch.types
                case "typeable":
                    out[name] = batch.typeable
                case "depth":
                    out[name] = batch.depths
                case "scheme_proportion":
                    out[name] = batch.scheme_proportions
                case "sample_proportion":
                    out[name] = batch.sample_proportions
                case "rate":
                    out[name] = batch.rates
                case "assigned_reads":
                    out[name] = batch.assigned_reads
                case "exclusive_reads":
                    out[name] = batch.exclusive_reads
                case "completeness":
                    out[name] = batch.completeness
                case "coverage":
                    out[name] = batch.percent_coverages.astype(np.float64) / 100.0
                case "identity":
                    out[name] = batch.percent_identities.astype(np.float64) / 100.0
                case "genes_found":
                    out[name] = batch.expected_genes_found
                case "genes_total":
                    out[name] = batch.expected_genes_total
                case "partial_genes":
                    out[name] = self._count_gene_state(batch, GeneState.PARTIAL)
                case "missing_genes":
                    out[name] = self._count_gene_state(batch, GeneState.MISSING)
                case "novel_genes":
                    out[name] = self._count_gene_state(batch, GeneState.NOVEL)
                case "truncated_genes":
                    out[name] = self._count_gene_state(batch, GeneState.TRUNCATED)
                case "n_pieces":
                    out[name] = batch.n_pieces
                case "n_breakpoints":
                    out[name] = batch.n_breakpoints
                case "flags":
                    out[name] = self.format_flags(batch.problems, TypingProblem)
        return out


class ScreenHitsTsvWriter(TsvWriter[ScreenHit, ScreenHits]):
    r"""TSV writer for [`ScreenHits`][kaptor.screen.ScreenHits] shortlisted candidate-locus rows.

    Attributes:
        COLUMNS: Default ordered schema for the `hits` table.
    """

    COLUMNS: ClassVar[tuple[str, ...]] = (
        "sample",
        "db",
        "taxon",
        "locus",
        "type",
        "proportion",
        "rate",
        "assigned_reads",
        "unique_reads",
        "exclusive_reads",
    )

    def _extract_columns(self, batch: ScreenHits, names: tuple[str, ...]) -> Mapping[str, Any]:
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "sample":
                    out[name] = batch.samples
                case "db":
                    out[name] = batch.db_keywords
                case "taxon":
                    out[name] = batch.db_taxa
                case "locus":
                    out[name] = batch.loci
                case "type":
                    out[name] = batch.types
                case "proportion":
                    out[name] = batch.proportions
                case "rate":
                    out[name] = batch.rates
                case "assigned_reads":
                    out[name] = batch.assigned_reads
                case "unique_reads":
                    out[name] = batch.unique_reads
                case "exclusive_reads":
                    out[name] = batch.exclusive_reads
        return out


class AssembliesTsvWriter(_MultiTableTsvWriter[Assembly, Assemblies]):
    r"""TSV writer for standard `baclib` `Assemblies` (`loci`, `unitigs`, and `links` tables)."""

    DEFAULT_TABLE: ClassVar[str] = "loci"
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "loci": (
            "sample",
            "db",
            "locus",
            "n_unitigs",
            "n_links",
            "n_walks",
            "total_bp",
            "mean_depth",
            "gc",
            "is_circular",
        ),
        "unitigs": (
            "sample",
            "db",
            "locus",
            "unitig",
            "length_bp",
            "depth",
            "kmer_count",
            "gc",
            "is_circular",
            "is_tip",
            "is_branch",
        ),
        "links": (
            "sample",
            "db",
            "locus",
            "source_unitig",
            "source_strand",
            "target_unitig",
            "target_strand",
            "cigar",
        ),
    }

    @staticmethod
    def _split_names(batch: Assemblies) -> tuple[Types.BytesArray, Types.BytesArray, Types.BytesArray]:
        n = len(batch)
        if n == 0:
            return Types.EMPTY_BYTES, Types.EMPTY_BYTES, Types.EMPTY_BYTES
        parsed = [LocusAssembler.parse_name(bytes(x)) for x in batch.names.tolist()]
        return (
            np.array([p[0] for p in parsed], dtype="S"),
            np.array([p[1] for p in parsed], dtype="S"),
            np.array([p[2] for p in parsed], dtype="S"),
        )

    def _extract_columns(self, batch: Assemblies, names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "unitigs":
            return self._extract_unitigs(batch, names)
        if self._table == "links":
            return self._extract_links(batch, names)
        return self._extract_loci(batch, names)

    @classmethod
    def _extract_loci(cls, batch: Assemblies, names: tuple[str, ...]) -> dict[str, Any]:
        n = len(batch)
        samples, dbs, loci = cls._split_names(batch)
        n0 = int(batch.node_offsets[0]) if (n > 0 and len(batch.node_offsets) > 0) else 0
        n1 = int(batch.node_offsets[-1]) if (n > 0 and len(batch.node_offsets) > 0) else 0
        u_lens = batch.contig_lengths[n0:n1] if n1 > n0 else Types.EMPTY_I32
        u_depths = batch.depths[n0:n1] if n1 > n0 else Types.EMPTY_F32
        u_gc = batch.gc_contents() if n1 > n0 else Types.EMPTY_F32
        circ_u = batch.is_circular_nodes if n1 > n0 else Types.EMPTY_BOOL
        tip_u = (
            ContigNode.IS_TIP.extract_array(batch.active_node_types) != np.uint32(0) if n1 > n0 else Types.EMPTY_BOOL
        )
        n_links = (
            (batch.edge_indptr[batch.node_offsets[1:]] - batch.edge_indptr[batch.node_offsets[:-1]]).astype(np.int32)
            if (n > 0 and len(batch.edge_indptr) > n1)
            else np.zeros(n, dtype=np.int32)
        )
        n_walks = (
            (batch.path_offsets[1:] - batch.path_offsets[:-1]).astype(np.int32)
            if (n > 0 and len(batch.path_offsets) == n + 1)
            else np.zeros(n, dtype=np.int32)
        )
        total_bp = np.zeros(n, dtype=np.int64)
        mean_depth = np.zeros(n, dtype=np.float32)
        gc_out = np.zeros(n, dtype=np.float32)
        is_circ = np.zeros(n, dtype=np.bool_)
        for i in range(n):
            s, e = int(batch.node_offsets[i]) - n0, int(batch.node_offsets[i + 1]) - n0
            if e <= s:
                continue
            ls = u_lens[s:e].astype(np.float64)
            tot = float(np.sum(ls))
            total_bp[i] = int(tot)
            if tot > 0.0:
                mean_depth[i] = np.float32(np.sum(u_depths[s:e].astype(np.float64) * ls) / tot)
                gc_out[i] = np.float32(np.sum(u_gc[s:e].astype(np.float64) * ls) / tot)
            cnt = e - s
            is_circ[i] = bool(circ_u[s]) if cnt == 1 else (not bool(np.any(tip_u[s:e])) and int(n_links[i]) >= cnt)
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "sample":
                    out[name] = samples
                case "db":
                    out[name] = dbs
                case "locus":
                    out[name] = loci
                case "n_unitigs":
                    out[name] = batch.node_lengths
                case "n_links":
                    out[name] = n_links
                case "n_walks":
                    out[name] = n_walks
                case "total_bp":
                    out[name] = total_bp
                case "mean_depth":
                    out[name] = mean_depth
                case "gc":
                    out[name] = gc_out
                case "is_circular":
                    out[name] = is_circ
        return out

    @classmethod
    def _extract_unitigs(cls, batch: Assemblies, names: tuple[str, ...]) -> dict[str, Any]:
        n = len(batch)
        samples, dbs, loci = cls._split_names(batch)
        n0 = int(batch.node_offsets[0]) if (n > 0 and len(batch.node_offsets) > 0) else 0
        n1 = int(batch.node_offsets[-1]) if (n > 0 and len(batch.node_offsets) > 0) else 0
        has_nodes = n > 0 and n1 > n0
        repeats = batch.node_lengths.astype(np.intp) if has_nodes else np.zeros(0, dtype=np.intp)
        nt = batch.active_node_types if has_nodes else Types.EMPTY_U32
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "sample":
                    out[name] = np.repeat(samples, repeats) if has_nodes else Types.EMPTY_BYTES
                case "db":
                    out[name] = np.repeat(dbs, repeats) if has_nodes else Types.EMPTY_BYTES
                case "locus":
                    out[name] = np.repeat(loci, repeats) if has_nodes else Types.EMPTY_BYTES
                case "unitig":
                    out[name] = batch.active_contigs.ids if has_nodes else Types.EMPTY_BYTES
                case "length_bp":
                    out[name] = batch.contig_lengths[n0:n1] if has_nodes else Types.EMPTY_I32
                case "depth":
                    out[name] = batch.depths[n0:n1] if has_nodes else Types.EMPTY_F32
                case "kmer_count":
                    out[name] = batch.kmer_counts[n0:n1] if has_nodes else Types.EMPTY_U32
                case "gc":
                    out[name] = batch.gc_contents() if has_nodes else Types.EMPTY_F32
                case "is_circular":
                    out[name] = batch.is_circular_nodes if has_nodes else Types.EMPTY_BOOL
                case "is_tip":
                    out[name] = ContigNode.IS_TIP.extract_array(nt) != np.uint32(0) if has_nodes else Types.EMPTY_BOOL
                case "is_branch":
                    out[name] = (
                        ContigNode.IS_BRANCH.extract_array(nt) != np.uint32(0) if has_nodes else Types.EMPTY_BOOL
                    )
        return out

    @classmethod
    def _extract_links(cls, batch: Assemblies, names: tuple[str, ...]) -> dict[str, Any]:
        n = len(batch)
        samples, dbs, loci = cls._split_names(batch)
        n0 = int(batch.node_offsets[0]) if (n > 0 and len(batch.node_offsets) > 0) else 0
        n1 = int(batch.node_offsets[-1]) if (n > 0 and len(batch.node_offsets) > 0) else 0
        e0 = int(batch.edge_indptr[n0]) if (n1 > n0 and len(batch.edge_indptr) > n0) else 0
        e1 = int(batch.edge_indptr[n1]) if (n1 > n0 and len(batch.edge_indptr) > n1) else 0
        total_v = n1 - n0
        n_e = e1 - e0
        if n_e <= 0 or total_v <= 0:
            return {name: Types.EMPTY_BYTES for name in names}
        e_counts = (batch.edge_indptr[batch.node_offsets[1:]] - batch.edge_indptr[batch.node_offsets[:-1]]).astype(
            np.intp
        )
        ip = batch.edge_indptr[n0 : n1 + 1] - np.uint32(e0)
        src_l = np.repeat(np.arange(total_v, dtype=np.int32), np.diff(ip).astype(np.intp))
        tgt_l = (batch.edge_targets[e0:e1] - np.uint32(n0)).astype(np.int32, copy=False)
        u_ids = batch.active_contigs.ids
        et = batch.edge_types[e0:e1]
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "sample":
                    out[name] = np.repeat(samples, e_counts)
                case "db":
                    out[name] = np.repeat(dbs, e_counts)
                case "locus":
                    out[name] = np.repeat(loci, e_counts)
                case "source_unitig":
                    out[name] = u_ids[src_l]
                case "source_strand":
                    out[name] = np.where(ContigEdge.SRC_REV.extract_array(et) != np.uint64(0), b"-", b"+")
                case "target_unitig":
                    out[name] = u_ids[tgt_l]
                case "target_strand":
                    out[name] = np.where(ContigEdge.TGT_REV.extract_array(et) != np.uint64(0), b"-", b"+")
                case "cigar":
                    out[name] = batch.edge_cigars[e0:e1].to_bytes_list()
        return out


class LocusComparisonsTsvWriter(_MultiTableTsvWriter[LocusComparison, LocusComparisons]):
    r"""TSV writer for [`LocusComparisons`][kaptor.viz.compare.LocusComparisons] (`tracks`, `genes`, `edges`)."""

    DEFAULT_TABLE: ClassVar[str] = "tracks"
    _STATE_LABELS: ClassVar[Types.BytesArray] = np.array(
        [st.name.lower().encode("ascii") for st in TrackGeneState], dtype="S"
    )
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "tracks": (
            "name",
            "sample",
            "db",
            "locus",
            "type",
            "kind",
            "orientation",
            "offset_bp",
            "total_bp",
            "n_pieces",
            "n_genes",
        ),
        "genes": (
            "track",
            "sample",
            "db",
            "locus",
            "piece",
            "gene_id",
            "cluster",
            "product",
            "start",
            "end",
            "strand",
            "state",
            "is_reference",
            "identity",
            "coverage",
            "depth",
            "homology_id",
        ),
        "edges": (
            "query_track",
            "target_track",
            "query_gene",
            "target_gene",
            "identity",
            "coverage",
            "score",
        ),
    }

    def _extract_columns(self, batch: LocusComparisons, names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "genes":
            return self._extract_genes(batch, names)
        if self._table == "edges":
            return self._extract_edges(batch, names)
        return self._extract_tracks(batch, names)

    @staticmethod
    def _extract_tracks(batch: LocusComparisons, names: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "name":
                    out[name] = batch.names
                case "sample":
                    out[name] = batch.samples
                case "db":
                    out[name] = batch.db_keywords
                case "locus":
                    out[name] = batch.loci
                case "type":
                    out[name] = batch.types
                case "kind":
                    out[name] = batch.kinds
                case "orientation":
                    out[name] = np.where(batch.track_orientations >= 0, b"+", b"-")
                case "offset_bp":
                    out[name] = batch.track_offsets_bp
                case "total_bp":
                    out[name] = batch.total_bps
                case "n_pieces":
                    out[name] = batch.n_pieces
                case "n_genes":
                    out[name] = batch.lengths
        return out

    @classmethod
    def _extract_genes(cls, batch: LocusComparisons, names: tuple[str, ...]) -> dict[str, Any]:
        s, e = batch.active_bounds
        has_g = len(batch) > 0 and e > s
        seg = batch.segment_ids if has_g else Types.EMPTY_I32
        flags = batch.gene_flags[s:e] if has_g else Types.EMPTY_U16
        states = TrackGeneFlags.STATE.extract_array(flags) if has_g else Types.EMPTY_U16
        ivs = batch.plot_intervals[s:e] if has_g else batch.plot_intervals[:0]
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "track":
                    out[name] = batch.names[seg] if has_g else Types.EMPTY_BYTES
                case "sample":
                    out[name] = batch.samples[seg] if has_g else Types.EMPTY_BYTES
                case "db":
                    out[name] = batch.db_keywords[seg] if has_g else Types.EMPTY_BYTES
                case "locus":
                    out[name] = batch.loci[seg] if has_g else Types.EMPTY_BYTES
                case "piece":
                    out[name] = batch.piece_ids[s:e] if has_g else Types.EMPTY_BYTES
                case "gene_id":
                    out[name] = batch.gene_ids[s:e] if has_g else Types.EMPTY_BYTES
                case "cluster":
                    out[name] = batch.gene_clusters[s:e] if has_g else Types.EMPTY_BYTES
                case "product":
                    out[name] = batch.gene_products[s:e] if has_g else Types.EMPTY_BYTES
                case "start":
                    out[name] = ivs.starts if has_g else Types.EMPTY_I32
                case "end":
                    out[name] = ivs.ends if has_g else Types.EMPTY_I32
                case "strand":
                    out[name] = np.where(ivs.strands >= 0, b"+", b"-") if has_g else Types.EMPTY_BYTES
                case "state":
                    out[name] = cls._STATE_LABELS[states] if has_g else Types.EMPTY_BYTES
                case "is_reference":
                    out[name] = (
                        TrackGeneFlags.IS_REFERENCE.extract_array(flags) != np.uint16(0) if has_g else Types.EMPTY_BOOL
                    )
                case "identity":
                    out[name] = batch.gene_identities[s:e].astype(np.float64) / 100.0 if has_g else Types.EMPTY_F64
                case "coverage":
                    out[name] = batch.gene_coverages[s:e].astype(np.float64) / 100.0 if has_g else Types.EMPTY_F64
                case "depth":
                    out[name] = batch.gene_depths[s:e] if has_g else Types.EMPTY_F32
                case "homology_id":
                    out[name] = batch.homology_ids[s:e] if has_g else Types.EMPTY_I32
        return out

    @staticmethod
    def _extract_edges(batch: LocusComparisons, names: tuple[str, ...]) -> dict[str, Any]:
        ed = batch.edges
        has_e = len(ed) > 0 and len(batch) > 0
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "query_track":
                    out[name] = batch.names[ed.query_tracks] if has_e else Types.EMPTY_BYTES
                case "target_track":
                    out[name] = batch.names[ed.target_tracks] if has_e else Types.EMPTY_BYTES
                case "query_gene":
                    out[name] = batch.gene_ids[ed.query_genes] if has_e else Types.EMPTY_BYTES
                case "target_gene":
                    out[name] = batch.gene_ids[ed.target_genes] if has_e else Types.EMPTY_BYTES
                case "identity":
                    out[name] = ed.identities.astype(np.float64) / 100.0 if has_e else Types.EMPTY_F64
                case "coverage":
                    out[name] = ed.coverages.astype(np.float64) / 100.0 if has_e else Types.EMPTY_F64
                case "score":
                    out[name] = ed.scores if has_e else Types.EMPTY_I32
        return out


class DatabasesTsvWriter(_MultiTableTsvWriter[Database, Databases]):
    r"""TSV writer for reference [`Databases`][kaptor.db.models.Databases] archives (`databases` and `loci` tables).

    Normalizes `id_threshold` to [0.0, 1.0] and names the primary database key column `db` so
    `databases` and `loci` join directly with [`LocusCallsTsvWriter`][kaptor.tsv.LocusCallsTsvWriter].
    """

    DEFAULT_TABLE: ClassVar[str] = "databases"
    TABLES: ClassVar[dict[str, tuple[str, ...]]] = {
        "databases": (
            "db",
            "version",
            "taxon",
            "antigen",
            "pathway",
            "id_threshold",
            "n_loci",
            "name",
            "organism",
            "genbank",
            "owner",
            "repo",
            "branch",
            "doi",
            "contact",
        ),
        "loci": ("db", "locus", "type", "length_bp", "n_genes", "n_seeds", "gc"),
    }

    def _extract_columns(self, batch: Databases, names: tuple[str, ...]) -> Mapping[str, Any]:
        if self._table == "loci":
            return self._extract_loci(batch, names)
        return self._extract_databases(batch, names)

    @staticmethod
    def _extract_databases(batch: Databases, names: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "db":
                    out[name] = batch.keywords
                case "version":
                    out[name] = batch.versions
                case "taxon":
                    out[name] = batch.taxa
                case "antigen":
                    out[name] = batch.antigens
                case "pathway":
                    out[name] = batch.pathways
                case "id_threshold":
                    out[name] = batch.id_thresholds.astype(np.float64) / 100.0
                case "n_loci":
                    out[name] = batch.lengths
                case "name":
                    out[name] = batch.names
                case "organism":
                    out[name] = batch.organisms
                case "genbank":
                    out[name] = batch.genbanks
                case "owner":
                    out[name] = batch.owners
                case "repo":
                    out[name] = batch.repos
                case "branch":
                    out[name] = batch.branches
                case "doi":
                    out[name] = batch.dois
                case "contact":
                    out[name] = batch.contacts
        return out

    @staticmethod
    def _extract_loci(batch: Databases, names: tuple[str, ...]) -> dict[str, Any]:
        act = batch.active_loci
        m = len(act)
        if m == 0:
            empty_map: dict[str, Any] = {
                "db": Types.EMPTY_BYTES,
                "locus": Types.EMPTY_BYTES,
                "type": Types.EMPTY_BYTES,
                "length_bp": Types.EMPTY_I32,
                "n_genes": Types.EMPTY_I32,
                "n_seeds": Types.EMPTY_I32,
                "gc": Types.EMPTY_F32,
            }
            return {name: empty_map[name] for name in names}
        out: dict[str, Any] = {}
        for name in names:
            match name:
                case "db":
                    out[name] = batch.keywords[batch.locus_db_indices]
                case "locus":
                    out[name] = act.seqs.ids
                case "type":
                    out[name] = act.serotypes
                case "length_bp":
                    out[name] = act.seqs.lengths
                case "n_genes":
                    out[name] = act.lengths
                case "n_seeds":
                    out[name] = act.seeds.lengths
                case "gc":
                    out[name] = act.seqs.gc_contents()
        return out


@final
class KaptorTsv:
    r"""Static auto-dispatching TSV exporter for one or more kaptor `.bacz` archives or `Batch` objects."""

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        r"""Prevent instantiation of static exporter namespace."""
        raise TypeError("KaptorTsv is a static namespace and cannot be instantiated.")

    @staticmethod
    def parse_columns(columns: Sequence[str] | None) -> tuple[str, ...] | None:
        r"""Split repeatable or comma-separated column names into a validated tuple."""
        if columns is None:
            return None
        parsed: list[str] = []
        for entry in columns:
            for part in entry.split(","):
                name = part.strip()
                if not name:
                    raise ValueError(f"Empty column name in column list: {columns!r}.")
                parsed.append(name)
        if not parsed:
            raise ValueError("At least one column name is required when columns is specified.")
        return tuple(parsed)

    @staticmethod
    def writer_for(batch_cls: type[Any]) -> tuple[type[TsvWriter[Any, Any]], tuple[str, ...], str]:
        r"""Resolve `(writer_cls, valid_tables, default_table)` for a kaptor or baclib `Batch` subclass."""
        if issubclass(batch_cls, LocusCalls):
            return LocusCallsTsvWriter, ("calls",), "calls"
        if issubclass(batch_cls, ScreenHits):
            return ScreenHitsTsvWriter, ("hits",), "hits"
        if issubclass(batch_cls, LocusComparisons):
            return LocusComparisonsTsvWriter, ("tracks", "genes", "edges"), "tracks"
        if issubclass(batch_cls, Assemblies):
            return AssembliesTsvWriter, ("loci", "unitigs", "links"), "loci"
        if issubclass(batch_cls, Databases):
            return DatabasesTsvWriter, ("databases", "loci"), "databases"
        if issubclass(batch_cls, Batch):
            return TsvWriter, ("default",), "default"
        raise TypeError(f"Unsupported archive batch type for TSV export: {batch_cls.__name__}.")

    @staticmethod
    def _source_label(source: Any) -> str:
        if isinstance(source, Batch):
            return type(source).__name__
        if ReadIngestor.is_stdin(source):
            return "stdin"
        if isinstance(source, (bytes, bytearray, memoryview)):
            return "<buffer>"
        if isinstance(source, (str, Path)):
            return str(Path(source))
        return "<stream>"

    @staticmethod
    @contextmanager
    def _open_bacz_reader(source: Any) -> Generator[BaczReader]:
        with ReadIngestor.open_bacz_reader(source) as rdr:
            yield rdr

    @classmethod
    def _normalize_sources(
        cls,
        sources: str | Path | Buffer | Batch[Any] | Sequence[str | Path | Buffer | Batch[Any]],
    ) -> list[Any]:
        if isinstance(sources, (str, Path, bytes, bytearray, memoryview, Batch)) or not isinstance(sources, Sequence):
            items: list[Any] = [sources]
        else:
            items = list(sources)
            if not items:
                items = [Path("-")]
        ReadIngestor.validate_single_stdin(items)
        return items

    @classmethod
    def _preflight_batch_types(cls, items: Sequence[Any]) -> type[Batch[Any]] | None:
        expected: type[Batch[Any]] | None = None
        first_label = ""
        for item in items:
            if isinstance(item, Batch):
                cur_cls: type[Batch[Any]] = type(item)
            elif isinstance(item, (bytes, bytearray, memoryview)) or (
                isinstance(item, (str, Path)) and not ReadIngestor.is_stdin(item)
            ):
                with cls._open_bacz_reader(item) as rdr:
                    cur_cls = rdr.batch_type
            else:
                continue
            label = cls._source_label(item)
            if expected is None:
                expected = cur_cls
                first_label = label
            elif cur_cls is not expected:
                raise ValueError(
                    f"Mixed .bacz archive types in TSV export: expected {expected.__name__} "
                    f"(from {first_label}), got {cur_cls.__name__} (from {label})."
                )
        return expected

    @staticmethod
    def _resolve_columns_for_summary(
        writer_cls: type[TsvWriter[Any, Any]],
        table: str,
        parsed_cols: tuple[str, ...] | None,
        sample_batch: Batch[Any] | None = None,
    ) -> list[str]:
        if parsed_cols is not None:
            return list(parsed_cols)
        tables = getattr(writer_cls, "TABLES", None)
        if isinstance(tables, Mapping) and table in tables:
            return list(tables[table])
        if writer_cls.COLUMNS:
            return list(writer_cls.COLUMNS)
        if sample_batch is not None:
            return list(TsvWriter._discover_batch_columns(sample_batch))
        return []

    @classmethod
    def export(
        cls,
        sources: str | Path | Buffer | Batch[Any] | Sequence[str | Path | Buffer | Batch[Any]],
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase = "-",
        *,
        table: str | None = None,
        columns: Sequence[str] | None = None,
        header: bool = True,
        sep: bytes | str = b"\t",
        na_rep: bytes | str = b"NA",
        float_precision: int = 6,
        compression: str | None = None,
    ) -> dict[str, Any]:
        r"""Export one or more homogeneous `.bacz` archives or `Batch` objects to TSV or stdout (`-`).

        Streams Row Groups out of core across all inputs under a single header row while failing
        fast if multiple inputs contain incompatible `.bacz` batch types.
        """
        t0, wait0 = time.perf_counter(), ReadIngestor.stdin_wait_s()
        items = cls._normalize_sources(sources)
        input_labels = [cls._source_label(item) for item in items]
        parsed_cols = cls.parse_columns(columns)
        eff_dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase = "-" if ReadIngestor.is_stdout(dest) else dest
        expected_cls = cls._preflight_batch_types(items)

        first_batch_cls: type[Batch[Any]] | None = None
        first_label = ""
        writer_cls: type[TsvWriter[Any, Any]] | None = None
        eff_table = ""
        writer: TsvWriter[Any, Any] | None = None
        n_bytes = 0
        wrote_header_batch = False
        sample: Batch[Any] | None = None

        def _ensure_writer(batch_cls: type[Batch[Any]], label: str) -> TsvWriter[Any, Any]:
            nonlocal first_batch_cls, first_label, writer_cls, eff_table, writer
            if first_batch_cls is None:
                if expected_cls is not None and batch_cls is not expected_cls:
                    raise ValueError(
                        f"Mixed .bacz archive types in TSV export: expected {expected_cls.__name__}, "
                        f"got {batch_cls.__name__} (from {label})."
                    )
                first_batch_cls = batch_cls
                first_label = label
                w_cls, valid_tables, default_table = cls.writer_for(batch_cls)
                eff_t = default_table if table is None else table
                if eff_t not in valid_tables:
                    valid = ", ".join(valid_tables)
                    raise ValueError(f"Unsupported table {eff_t!r} for {batch_cls.__name__}; choose from {valid}.")
                writer_cls = w_cls
                eff_table = eff_t
                writer_kwargs: dict[str, Any] = {
                    "columns": parsed_cols,
                    "header": header,
                    "sep": sep,
                    "na_rep": na_rep,
                    "float_precision": float_precision,
                }
                if len(valid_tables) > 1:
                    writer_kwargs["table"] = eff_t
                if isinstance(eff_dest, (str, Path)) and str(eff_dest) != "-":
                    Path(eff_dest).parent.mkdir(parents=True, exist_ok=True)
                writer = w_cls.from_file(eff_dest, compression=compression, **writer_kwargs)
            elif batch_cls is not first_batch_cls:
                raise ValueError(
                    f"Mixed .bacz archive types in TSV export: expected {first_batch_cls.__name__} "
                    f"(from {first_label}), got {batch_cls.__name__} (from {label})."
                )
            assert writer is not None
            return writer

        progress_scope = (
            StepEvent.progress("export", total=len(items), unit="files", streaming_stdin=ReadIngestor.has_stdin(items))
            if len(items) > 1
            else StepEvent._NOOP
        )
        try:
            with progress_scope as bar:
                for item, label in zip(items, input_labels, strict=True):
                    if isinstance(item, Batch):
                        w = _ensure_writer(type(item), label)
                        if writer_cls is TsvWriter and parsed_cols is None and sample is None:
                            sample = item[:1] if len(item) > 0 else item
                        n_bytes += w.write(item)
                        wrote_header_batch = True
                        if bar.enabled:
                            bar.update(advance=1)
                        continue
                    with cls._open_bacz_reader(item) as rdr:
                        w = _ensure_writer(rdr.batch_type, label)
                        need_sample = writer_cls is TsvWriter and parsed_cols is None and sample is None
                        wrote_cur = False
                        for chunk in rdr.iter_batches(batch_size=None):
                            if need_sample and sample is None:
                                sample = chunk[:1] if len(chunk) > 0 else chunk
                            wrote_cur = True
                            wrote_header_batch = True
                            n_bytes += w.write(chunk)
                        if not wrote_cur and not wrote_header_batch:
                            empty_batch = rdr.load(limit=0)
                            if need_sample:
                                sample = empty_batch
                            n_bytes += w.write(empty_batch)
                            wrote_header_batch = True
                    if bar.enabled:
                        bar.update(advance=1)
        finally:
            if writer is not None:
                writer.close()

        assert first_batch_cls is not None and writer_cls is not None
        resolved_cols = cls._resolve_columns_for_summary(writer_cls, eff_table, parsed_cols, sample)
        return {
            "inputs": input_labels,
            "n_inputs": len(input_labels),
            "batch_type": first_batch_cls.__name__,
            "table": eff_table,
            "output": str(eff_dest) if isinstance(eff_dest, (str, Path)) else "<stream>",
            "columns": resolved_cols,
            "bytes_written": int(n_bytes),
            "elapsed_s": ReadIngestor.active_elapsed_s(t0, wait0=wait0),
        }
