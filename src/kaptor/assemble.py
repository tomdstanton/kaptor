r"""Targeted assembly of matched locus reads ([`LocusAssembler`][kaptor.assemble.LocusAssembler]).

Consumes [`LocusCalls`][kaptor.typing.LocusCalls] carrying the reads matched to each detected locus,
assembles each locus with short-read (`Assembler`), long-read (`SeederAssembler`), or long-first
hybrid assembly with `Polisher` unitig polishing, collapses allelic bubbles/boundary forks in Rust,
and emits standard [baclib](https://github.com/tomdstanton/baclib) `Assemblies` (writable to `.bacz`
or [GFA](https://gfa-spec.github.io/GFA-spec/) and spellable into linear contigs via `WalkSpeller`).
"""

from dataclasses import field
from typing import Any, ClassVar, Literal

import numpy as np
from baclib.graph.walks import GraphWalker, NonBranchingWalker, SafeWalker
from baclib.pipeline import Tool
from baclib.seq.align.cigar import Cigars
from baclib.seq.align.mapper import MapIndexer
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, Assemblies, SeederAssembler
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder, SyncmerSeeder
from baclib.seq.models import Seqs
from baclib.seq.reads.models import Reads
from baclib.seq.variants import Polisher

from kaptor.typing import LocusCalls


class LocusAssembler(Tool[LocusCalls, Assemblies]):
    r"""Targeted locus assembler operating on the reads matched to each called locus.

    Builds per-locus assembly graphs using short-read (`Assembler`), long-read (`SeederAssembler`),
    or long-first hybrid assembly (`SeederAssembler` + short-read `Polisher` unitig polishing),
    collapses allelic bubbles and competing boundary forks via `baclib`'s Rust cleaner, prunes
    disconnected tiny islands, and extracts continuous walks into standard `Assemblies`.

    Attributes:
        assembler: Short-read `Assembler` configuration.
        mdbg: Long-read `SeederAssembler` configuration.
        mode: Assembly mode (`"auto"`, `"short"`, or `"long"`).
        polisher_rounds: Polishing rounds applied to hybrid (short-on-long) and standalone long-read
            unitigs (`0` disables polishing; redundant short-on-short cDBG polishing is skipped).
        collapse_bubbles: Collapse balanced allelic bubbles and boundary forks to the higher-depth arm.
        min_contig_bp: Minimum length (bp) retained for disconnected degree-0 islands when a
            `>= 1,000 bp` contig exists (`0` disables island pruning).
        walker: `GraphWalker` used to extract continuous paths from each locus graph.

    References:
        - Ekim, B., Berger, B., & Chikhi, R. (2021). Minimizer-space de Bruijn graphs:
          whole-genome assembly of long reads in minutes on a personal computer. *Cell Systems*,
          12(10), 958-968.
        - Benoit, G., et al. (2024). Genome-scale metagenome assembly of long reads with
          metaMDBG. *Nature Biotechnology*, 42, 1378-1383.
    """

    type Mode = Literal["auto", "short", "long"]

    streamable: ClassVar[bool] = False
    _SHORT_DEPTH_FRAC: ClassVar[float] = 0.08
    _LONG_DEPTH_FRAC: ClassVar[float] = 0.02
    _MAX_SAFE_WALK_NODES: ClassVar[int] = 2048
    _ANCHOR_ISLAND_BP: ClassVar[int] = 1000

    assembler: Assembler = field(
        default_factory=lambda: Assembler(
            k=31,
            min_count=2,
            min_base_qual=10,
            max_tip_len=1000,
            max_bubble_len=1500,
            max_bubble_depth_ratio=1.0,
        )
    )
    mdbg: SeederAssembler = field(
        default_factory=lambda: SeederAssembler(
            k=5,
            seeder=SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, s=4, canonical=True),
            min_count=2,
            min_depth=2.0,
            max_tip_len=1500,
            max_bubble_len=1500,
            max_bubble_depth_ratio=1.0,
        )
    )
    mode: LocusAssembler.Mode = "auto"
    polisher_rounds: int = 2
    collapse_bubbles: bool = True
    min_contig_bp: int = 200
    walker: GraphWalker = field(default_factory=SafeWalker)

    @staticmethod
    def format_name(sample: bytes, db_keyword: bytes, locus: bytes) -> bytes:
        r"""Encode `(sample, db_keyword, locus)` as canonical `Assemblies.names` key `<sample>:<db>:<locus>`."""
        return b"%b:%b:%b" % (bytes(sample), bytes(db_keyword), bytes(locus))

    @staticmethod
    def parse_name(name: bytes) -> tuple[bytes, bytes, bytes]:
        r"""Parse canonical `<sample>:<db>:<locus>` assembly record name into `(sample, db_keyword, locus)`."""
        raw = bytes(name)
        rest, sep1, locus = raw.rpartition(b":")
        if not sep1:
            return raw, b"", raw
        sample, sep2, db_keyword = rest.rpartition(b":")
        if not sep2:
            return rest, b"", locus
        return sample, db_keyword, locus

    @staticmethod
    def _replace_graph_contigs(asm: Assemblies, new_contigs: Seqs[Any]) -> Assemblies:
        new_lens = new_contigs.lengths.astype(np.int32, copy=False)
        s0, s1 = int(asm.node_offsets[0]), int(asm.node_offsets[-1])
        e0, e1 = int(asm.edge_indptr[s0]), int(asm.edge_indptr[s1])
        if e1 <= e0 or len(asm.edge_cigars) == 0:
            return asm.replace(contigs=new_contigs, contig_lengths=new_lens)
        n_v = s1 - s0
        ip = asm.edge_indptr[s0 : s1 + 1] - np.uint32(e0)
        tg = (asm.edge_targets[e0:e1] - np.uint32(s0)).astype(np.int32, copy=False)
        e_src = np.repeat(np.arange(n_v, dtype=np.int32), np.diff(ip).astype(np.intp))
        raw_ovs = asm.edge_cigars[e0:e1].alignment_lengths.astype(np.int32, copy=False)
        max_ov = np.maximum(0, np.minimum(new_lens[e_src] - 1, new_lens[tg] - 1))
        clamped = np.minimum(raw_ovs, max_ov)
        if np.array_equal(clamped, raw_ovs):
            return asm.replace(contigs=new_contigs, contig_lengths=new_lens)
        return asm.replace(
            contigs=new_contigs,
            contig_lengths=new_lens,
            edge_cigars=Cigars.from_exact_matches(clamped),
        )

    def _polish_assembly(self, asm: Assemblies, reads: Reads, *, rounds: int, is_long: bool) -> Assemblies:
        if rounds <= 0 or len(reads) == 0 or len(asm) == 0 or asm.total_nodes == 0:
            return asm
        if is_long:
            polisher = Polisher(
                indexer=MapIndexer(
                    seeder=MinimizerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, w=7, canonical=True)
                ),
                rounds=int(rounds),
                error_model="auto",
            )
        else:
            polisher = Polisher(rounds=int(rounds), error_model="auto")
        polished = polisher(reads, asm.active_contigs)
        return self._replace_graph_contigs(asm, polished)

    def _prune_small_islands(self, asm: Assemblies) -> Assemblies:
        if self.min_contig_bp <= 0 or len(asm) == 0 or asm.total_nodes < 2:
            return asm
        n0, n1 = int(asm.node_offsets[0]), int(asm.node_offsets[-1])
        n_v = n1 - n0
        lens = asm.contig_lengths[n0:n1]
        if int(lens.max()) < self._ANCHOR_ISLAND_BP:
            return asm
        e0, e1 = int(asm.edge_indptr[n0]), int(asm.edge_indptr[n1])
        out_deg = np.diff(asm.edge_indptr[n0 : n1 + 1]).astype(np.int32, copy=False)
        if e1 > e0:
            tg = (asm.edge_targets[e0:e1] - np.uint32(n0)).astype(np.int32, copy=False)
            in_deg = np.bincount(tg, minlength=n_v).astype(np.int32, copy=False)
        else:
            in_deg = np.zeros(n_v, dtype=np.int32)
        drop = (out_deg == 0) & (in_deg == 0) & (~asm.is_circular_nodes) & (lens < int(self.min_contig_bp))
        n_drop = int(np.count_nonzero(drop))
        if n_drop == 0 or n_drop >= n_v:
            return asm
        return asm.subgraphs([np.flatnonzero(~drop).astype(np.int32)])

    def _run_short_cdbg(self, reads: Reads, *, locus_depth: float = 0.0) -> Assemblies:
        if len(reads) < 2:
            return Assemblies.empty()
        med_len = int(np.median(reads.lengths))
        if med_len <= 11:
            return Assemblies.empty()
        eff_asm = self.assembler
        eff_k = int(eff_asm.k)
        eff_mc = max(int(eff_asm.min_count), int(round(self._SHORT_DEPTH_FRAC * locus_depth)))
        eff_md = (
            max(float(eff_asm.min_depth), float(eff_mc)) if eff_mc > eff_asm.min_count else float(eff_asm.min_depth)
        )
        updates: dict[str, Any] = {}
        if eff_mc != eff_asm.min_count or eff_md != eff_asm.min_depth:
            updates["min_count"] = eff_mc
            updates["min_depth"] = eff_md
        if med_len - 1 < eff_k:
            eff_k = med_len - 1
            if eff_asm.canonical and eff_k % 2 == 0:
                eff_k -= 1
            if eff_k < 11:
                return Assemblies.empty()
            updates["k"] = eff_k
            updates["max_tip_len"] = min(int(eff_asm.max_tip_len), 2 * eff_k) if eff_asm.max_tip_len > 0 else 0
            updates["max_bubble_len"] = min(int(eff_asm.max_bubble_len), 4 * eff_k) if eff_asm.max_bubble_len > 0 else 0
        if not self.collapse_bubbles:
            updates["max_bubble_depth_ratio"] = min(float(eff_asm.max_bubble_depth_ratio), 0.5)
            updates["max_tip_len"] = min(int(updates.get("max_tip_len", eff_asm.max_tip_len)), 2 * eff_k)
            updates["max_bubble_len"] = min(int(updates.get("max_bubble_len", eff_asm.max_bubble_len)), 4 * eff_k)
        if updates:
            eff_asm = eff_asm.replace(**updates)
        return eff_asm(reads)

    def _run_long_mdbg(self, reads: Reads, *, locus_depth: float = 0.0) -> Assemblies:
        if len(reads) < 2:
            return Assemblies.empty()
        eff_mc = max(int(self.mdbg.min_count), int(round(self._LONG_DEPTH_FRAC * locus_depth)))
        eff_md = max(float(self.mdbg.min_depth), float(eff_mc))
        updates: dict[str, Any] = {}
        if eff_mc != self.mdbg.min_count or eff_md != self.mdbg.min_depth:
            updates["min_count"] = eff_mc
            updates["min_depth"] = eff_md
        if not self.collapse_bubbles and float(self.mdbg.max_bubble_depth_ratio) > 0.5:
            updates["max_bubble_depth_ratio"] = 0.5
        eff_mdbg = self.mdbg.replace(**updates) if updates else self.mdbg
        return eff_mdbg(reads)

    def _assemble_reads(self, recruited: Reads, *, locus_depth: float = 0.0) -> Assemblies:
        if len(recruited) < 2:
            return Assemblies.empty()
        long_mask = recruited.is_long_mask
        has_long = bool(long_mask.any())
        has_short = bool((~long_mask).any())
        tot_bp = max(int(recruited.lengths.sum()), 1)
        long_depth = locus_depth * float(recruited.lengths[long_mask].sum()) / tot_bp if has_long else 0.0
        short_depth = locus_depth * float(recruited.lengths[~long_mask].sum()) / tot_bp if has_short else 0.0

        if self.mode == "long" or (self.mode == "auto" and has_long and not has_short):
            sub = recruited[long_mask] if has_long else recruited
            asm = self._run_long_mdbg(sub, locus_depth=long_depth if has_long else locus_depth)
            if asm.total_nodes > 0 and self.polisher_rounds > 0:
                asm = self._polish_assembly(asm, sub, rounds=1, is_long=True)
            return self._prune_small_islands(asm)

        if self.mode == "auto" and has_long and has_short:
            long_sub = recruited[long_mask]
            short_sub = recruited[~long_mask]
            asm = self._run_long_mdbg(long_sub, locus_depth=long_depth)
            if asm.total_nodes > 0:
                if self.polisher_rounds > 0:
                    asm = self._polish_assembly(asm, short_sub, rounds=int(self.polisher_rounds), is_long=False)
                return self._prune_small_islands(asm)
            if len(short_sub) >= 2:
                return self._prune_small_islands(self._run_short_cdbg(short_sub, locus_depth=short_depth))
            return Assemblies.empty()

        short_sub = recruited[~long_mask] if has_long else recruited
        if len(short_sub) >= 2:
            return self._prune_small_islands(self._run_short_cdbg(short_sub, locus_depth=short_depth))
        return Assemblies.empty()

    def __call__(self, calls: LocusCalls, /) -> Assemblies:
        r"""Assemble recruited template+mate `Reads` for every call in `calls` into `Assemblies`."""
        if len(calls) == 0:
            return Assemblies.empty()

        asm_parts: list[Assemblies] = []
        for i in range(len(calls)):
            recruited = calls.reads_for_call(i)
            asm_i = self._assemble_reads(recruited, locus_depth=float(calls.depths[i]))
            if len(asm_i) == 0 or asm_i.total_nodes == 0:
                continue

            rec_name = self.format_name(bytes(calls.samples[i]), bytes(calls.db_keywords[i]), bytes(calls.loci[i]))
            n_u = len(asm_i.contigs)
            unitig_ids = np.array([b"%b_u%d" % (rec_name, j) for j in range(n_u)], dtype="S")
            renamed = Seqs(
                ids=unitig_ids,
                seqs=asm_i.contigs.seqs,
                offsets=asm_i.contigs.offsets,
                lengths=asm_i.contigs.lengths,
            )
            eff_walker = self.walker if asm_i.total_nodes <= self._MAX_SAFE_WALK_NODES else NonBranchingWalker()
            asm_i = asm_i.replace(
                names=np.array([rec_name], dtype="S"),
                contigs=renamed,
            ).with_walks(eff_walker, node_cover=True)
            asm_parts.append(asm_i)

        if not asm_parts:
            return Assemblies.empty()
        return asm_parts[0] if len(asm_parts) == 1 else Assemblies.concat(asm_parts)
