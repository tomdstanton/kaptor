r"""Stage-3 targeted compacted [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) locus assembly ([`LocusAssemblies`][kaptor.assemble.LocusAssemblies] and [`LocusAssembler`][kaptor.assemble.LocusAssembler]).

Consumes Stage-2 [`LocusCalls`][kaptor.typing.LocusCalls] carrying posterior-recruited
template+mate `Reads` per called locus, dispatches short-read base-space cDBG construction via
`Assembler` or homopolymer-compressed long-read seed-space mDBG construction via
`SeederAssembler`, populates `SafeWalker` omnitig walks via `Assemblies.with_walks`, and emits a
`.bacz`-streamable, `KeyedBase`-indexed, and [GFA](https://gfa-spec.github.io/GFA-spec/)-compatible
`LocusAssemblies` graph batch with optional linear contig spelling and polishing.
"""

from collections.abc import Iterator, Sequence
from dataclasses import field
from typing import Any, ClassVar, Literal, Self, cast, overload

import numpy as np
from baclib.graph.walks import GraphWalker, NonBranchingWalker, SafeWalker
from baclib.pipeline import Pipeline
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, Assembly, SeederAssembler, WalkSpeller
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import SyncmerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads import Reads
from baclib.seq.variants import Polisher
from baclib.struct import Column
from baclib.types import Types

from kaptor.typing import LocusCalls


class LocusAssembly(Assembly):
    r"""Zero-copy cursor over one assembled locus cDBG/mDBG graph inside [`LocusAssemblies`][kaptor.assemble.LocusAssemblies]."""

    __slots__ = ()

    sample: Column[bytes] = Column("samples", bytes)
    db_keyword: Column[bytes] = Column("db_keywords", bytes)
    locus: Column[bytes] = Column("loci", bytes)
    type_name: Column[bytes] = Column("types", bytes)


class LocusAssemblies(Assemblies):
    r"""`.bacz`-streamable, `KeyedBase`-indexed, and [GFA](https://gfa-spec.github.io/GFA-spec/)-compatible `Assemblies` batch for called loci.

    Subclasses `Assemblies` with per-locus metadata (`names`, `samples`, `db_keywords`, `loci`,
    `types`), preserving unitig sequences, `kmer_counts`, `depths`, overlap
    [CIGAR](https://en.wikipedia.org/wiki/Sequence_alignment#Representations) strings, and resolved
    walk `paths`.
    """

    _view_type: ClassVar[type[Any] | None] = LocusAssembly

    samples: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    db_keywords: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    loci: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    types: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)

    @overload
    def __getitem__(self, item: int | np.integer[Any] | bytes | np.bytes_) -> LocusAssembly: ...
    @overload
    def __getitem__(self, item: slice | np.ndarray[Any, Any] | Sequence[Any]) -> Self: ...
    @overload
    def __getitem__(
        self, item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any]
    ) -> LocusAssembly | Self: ...

    def __getitem__(
        self, item: int | np.integer[Any] | bytes | np.bytes_ | slice | np.ndarray[Any, Any] | Sequence[Any]
    ) -> LocusAssembly | Self:
        return cast("LocusAssembly | Self", super().__getitem__(item))

    def __iter__(self) -> Iterator[LocusAssembly]:
        return cast("Iterator[LocusAssembly]", super().__iter__())

    def spelled_contigs(
        self,
        *,
        walker: GraphWalker | None = None,
        reads: Reads | None = None,
        polisher_rounds: int = 0,
    ) -> Seqs[Any]:
        r"""Spell linear contigs across every locus graph using `WalkSpeller` and optional `Polisher`."""
        if len(self) == 0 or self.total_nodes == 0:
            return Seqs.empty()
        speller = WalkSpeller(walker=SafeWalker() if walker is None else walker)
        parts: list[Seqs[Any]] = []
        for i in range(len(self)):
            sub = self[i : i + 1]
            tigs = speller(sub)
            if len(tigs) == 0:
                continue
            prefix = b"%b_%b_%b" % (bytes(self.samples[i]), bytes(self.db_keywords[i]), bytes(self.loci[i]))
            new_ids = np.array([b"%b_ctg%02d" % (prefix, j + 1) for j in range(len(tigs))], dtype="S")
            parts.append(Seqs(ids=new_ids, seqs=tigs.seqs, offsets=tigs.offsets, lengths=tigs.lengths))
        if not parts:
            return Seqs.empty()
        out = parts[0] if len(parts) == 1 else Seqs.concat(parts)
        if reads is not None and len(reads) > 0 and polisher_rounds > 0:
            out = Polisher(rounds=polisher_rounds)(reads, out)
        return out


class LocusAssembler(Pipeline[LocusCalls, LocusAssemblies]):
    r"""Targeted bidirected [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) locus assembly stage.

    Builds per-locus short-read base-space cDBG graphs (`Assembler`) or homopolymer-compressed
    long-read seed-space mDBG graphs (`SeederAssembler`) with depth-adaptive solid thresholds,
    tip clipping, minor-depth bubble popping, and safe omnitig walks.

    Attributes:
        assembler: Configured `Assembler` for short-read base-space cDBG assembly.
        mdbg: Configured `SeederAssembler` for homopolymer-compressed long-read seed-space mDBG assembly.
        mode: Assembly dispatch regime selecting between `assembler` and `mdbg`.
        walker: `GraphWalker` passed to `Assemblies.with_walks`.

    References:
        - Ekim, B., Berger, B., & Chikhi, R. (2021). Minimizer-space de Bruijn graphs:
          whole-genome assembly of long reads in minutes on a personal computer. *Cell Systems*,
          12(10), 958-968.
        - Benoit, G., et al. (2024). Genome-scale metagenome assembly of long reads with
          metaMDBG. *Nature Biotechnology*, 42, 1378-1383.

    Examples:
        Assemble recruited reads from saved Stage-2 `LocusCalls` and spell linear contigs:

        ```python
        from baclib.io.auto import BioIO
        from kaptor.assemble import LocusAssembler
        from kaptor.typing import LocusCalls

        calls = BioIO.read("calls.bacz", LocusCalls)
        assemblies = LocusAssembler()(calls)
        contigs = assemblies.spelled_contigs()
        ```
    """

    type Mode = Literal["auto", "short", "long"]

    streamable: ClassVar[bool] = False
    _SHORT_DEPTH_FRAC: ClassVar[float] = 0.08
    _LONG_DEPTH_FRAC: ClassVar[float] = 0.02
    _MAX_SAFE_WALK_NODES: ClassVar[int] = 2048

    assembler: Assembler = field(
        default_factory=lambda: Assembler(k=31, min_count=2, min_base_qual=10, max_tip_len=62, max_bubble_len=124)
    )
    mdbg: SeederAssembler = field(
        default_factory=lambda: SeederAssembler(
            k=5,
            seeder=SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, s=4, canonical=True),
            min_count=2,
            min_depth=2.0,
            max_tip_len=1500,
            max_bubble_len=1500,
        )
    )
    mode: LocusAssembler.Mode = "auto"
    walker: GraphWalker = field(default_factory=SafeWalker)

    @staticmethod
    def _pack_bytes(items: list[bytes]) -> Types.BytesArray:
        if not items:
            return Types.EMPTY_BYTES
        arr = np.array(items, dtype="S")
        return arr.astype("|S1") if arr.dtype.itemsize == 0 else arr

    def _run_short_cdbg(self, reads: Reads, *, locus_depth: float = 0.0) -> Assemblies:
        if len(reads) < 2:
            return Assemblies.empty()
        med_len = int(np.median(reads.lengths))
        if med_len <= 11:
            return Assemblies.empty()
        eff_asm = self.assembler
        eff_mc = max(int(eff_asm.min_count), int(round(self._SHORT_DEPTH_FRAC * locus_depth)))
        eff_md = (
            max(float(eff_asm.min_depth), float(eff_mc)) if eff_mc > eff_asm.min_count else float(eff_asm.min_depth)
        )
        updates: dict[str, Any] = {}
        if eff_mc != eff_asm.min_count or eff_md != eff_asm.min_depth:
            updates["min_count"] = eff_mc
            updates["min_depth"] = eff_md
        if med_len - 1 < eff_asm.k:
            eff_k = med_len - 1
            if eff_asm.canonical and eff_k % 2 == 0:
                eff_k -= 1
            if eff_k < 11:
                return Assemblies.empty()
            updates["k"] = eff_k
            updates["max_tip_len"] = 2 * eff_k if eff_asm.max_tip_len > 0 else 0
            updates["max_bubble_len"] = 4 * eff_k if eff_asm.max_bubble_len > 0 else 0
        if updates:
            eff_asm = eff_asm.replace(**updates)
        return eff_asm(reads)

    def _run_long_mdbg(self, reads: Reads, *, locus_depth: float = 0.0) -> Assemblies:
        if len(reads) < 2:
            return Assemblies.empty()
        eff_mc = max(int(self.mdbg.min_count), int(round(self._LONG_DEPTH_FRAC * locus_depth)))
        eff_md = max(float(self.mdbg.min_depth), float(eff_mc))
        eff_mdbg = (
            self.mdbg.replace(min_count=eff_mc, min_depth=eff_md)
            if (eff_mc != self.mdbg.min_count or eff_md != self.mdbg.min_depth)
            else self.mdbg
        )
        return eff_mdbg(reads)

    def _assemble_reads(self, recruited: Reads, *, locus_depth: float = 0.0) -> Assemblies:
        if len(recruited) < 2:
            return Assemblies.empty()
        long_mask = recruited.is_long_mask
        has_long = bool(long_mask.any())
        all_long = bool(long_mask.all())
        if self.mode == "long" or (self.mode == "auto" and all_long):
            sub = recruited[long_mask] if (self.mode == "long" and has_long) else recruited
            return self._run_long_mdbg(sub, locus_depth=locus_depth)
        short_sub = recruited[~long_mask] if has_long else recruited
        if len(short_sub) >= 2:
            asm = self._run_short_cdbg(short_sub, locus_depth=locus_depth)
            if asm.total_nodes > 0:
                return asm
        if self.mode == "auto" and has_long:
            return self._run_long_mdbg(recruited[long_mask], locus_depth=locus_depth)
        return Assemblies.empty()

    def __call__(self, calls: LocusCalls, /) -> LocusAssemblies:
        r"""Assemble recruited template+mate `Reads` for every call in `calls` into [`LocusAssemblies`][kaptor.assemble.LocusAssemblies]."""
        if len(calls) == 0:
            return LocusAssemblies.empty()

        asm_parts: list[Assemblies] = []
        names_list: list[bytes] = []
        samples_list: list[bytes] = []
        db_kw_list: list[bytes] = []
        loci_list: list[bytes] = []
        types_list: list[bytes] = []

        for i in range(len(calls)):
            recruited = calls.reads_for_call(i)
            asm_i = self._assemble_reads(recruited, locus_depth=float(calls.depths[i]))
            if len(asm_i) == 0 or asm_i.total_nodes == 0:
                continue

            sample_b = bytes(calls.samples[i])
            kw_b = bytes(calls.db_keywords[i])
            loc_b = bytes(calls.loci[i])
            type_b = bytes(calls.types[i])
            prefix = b"%b_%b_%b" % (sample_b, kw_b, loc_b)
            n_u = len(asm_i.contigs)
            unitig_ids = np.array([b"%b_u%d" % (prefix, j) for j in range(n_u)], dtype="S")
            renamed = Seqs(
                ids=unitig_ids,
                seqs=asm_i.contigs.seqs,
                offsets=asm_i.contigs.offsets,
                lengths=asm_i.contigs.lengths,
            )
            eff_walker = self.walker if asm_i.total_nodes <= self._MAX_SAFE_WALK_NODES else NonBranchingWalker()
            asm_i = asm_i.replace(contigs=renamed).with_walks(eff_walker, node_cover=True)

            asm_parts.append(asm_i)
            names_list.append(prefix)
            samples_list.append(sample_b)
            db_kw_list.append(kw_b)
            loci_list.append(loc_b)
            types_list.append(type_b)

        if not asm_parts:
            return LocusAssemblies.empty()
        merged = asm_parts[0] if len(asm_parts) == 1 else Assemblies.concat(asm_parts)
        return LocusAssemblies(
            names=self._pack_bytes(names_list),
            samples=self._pack_bytes(samples_list),
            db_keywords=self._pack_bytes(db_kw_list),
            loci=self._pack_bytes(loci_list),
            types=self._pack_bytes(types_list),
            node_offsets=merged.node_offsets,
            node_types=merged.node_types,
            edge_indptr=merged.edge_indptr,
            edge_targets=merged.edge_targets,
            edge_types=merged.edge_types,
            contigs=merged.contigs,
            contig_lengths=merged.contig_lengths,
            kmer_counts=merged.kmer_counts,
            depths=merged.depths,
            color_ids=merged.color_ids,
            edge_cigars=merged.edge_cigars,
            paths=merged.paths,
            path_offsets=merged.path_offsets,
            color_sets=merged.color_sets,
        )
