r"""In-process Kaptive truth corpus builder (`clio benchmarks.truth:TruthCorpusBuilder`)."""

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, ClassVar, Never, final

import numpy as np
from baclib.client.ncbi import AssemblyLevel, AssemblyReports, NcbiDatasetsClient
from baclib.hashing import SplitMix64
from baclib.interval import Strand
from baclib.io.auto import BioIO
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import Reads
from baclib.seq.reads.simulate import ReadSimulator
from clio.arg import Arg

from benchmarks.sim import (
    AssemblyQcFilter,
    BloomReadSiever,
    DiversityPicker,
    GenomeTruths,
    SerotypeCallFlags,
    SerotypeResult,
    SerotypeResults,
    TruthGroups,
)
from kaptor.db.manager import DatabaseManager
from kaptor.db.models import Databases


@dataclass(slots=True)
class KaptiveBatchTyper:
    r"""In-process Kaptive assembly typer with per-database `.bacz` result caching."""

    cache_dir: Path
    threads: int = 0
    _serotypers: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _caches: dict[str, SerotypeResults] = field(default_factory=dict, init=False, repr=False)

    def _get_serotyper(self, kwd: str) -> Any:
        if (cached := self._serotypers.get(kwd)) is not None:
            return cached
        try:
            from kaptive.db.manager import DatabaseManager as KaptiveDatabaseManager
            from kaptive.serotyping import Serotyper
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "`kaptive` is required to build ground-truth corpora; run `uv sync --group sim`."
            ) from exc
        db = KaptiveDatabaseManager.get(kwd)
        engine = Serotyper(db=db, threads=self.threads)
        self._serotypers[kwd] = engine
        return engine

    def _cache_path(self, kwd: str) -> Path:
        return self.cache_dir / f"{kwd}.bacz"

    def _get_cache(self, kwd: str) -> SerotypeResults:
        if (cached := self._caches.get(kwd)) is not None:
            return cached
        path = self._cache_path(kwd)
        loaded = BioIO.read(path, SerotypeResults) if path.is_file() else SerotypeResults.empty()
        self._caches[kwd] = loaded
        return loaded

    @staticmethod
    def _to_genome_assembly(acc: bytes, ann: AnnotatedSeqs) -> Any:
        try:
            from kaptive.core.collections import offsets_from_lengths
            from kaptive.core.genome import GenomeAssembly
            from kaptive.core.seq import Sequences
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "`kaptive` is required to build ground-truth corpora; run `uv sync --group sim`."
            ) from exc
        s, e = ann.seqs.active_bounds
        lens = np.ascontiguousarray(ann.seqs.lengths, dtype=np.int32)
        seq_buf = np.ascontiguousarray(ann.seqs.seqs[s:e], dtype=np.uint8)
        k_seqs = Sequences(
            ids=np.ascontiguousarray(ann.seqs.ids),
            seqs=seq_buf,
            offsets=offsets_from_lengths(lens),
            lengths=lens,
        )
        return GenomeAssembly(id=acc, contigs=k_seqs)

    def type_one(self, acc: bytes, ann: AnnotatedSeqs, db_keyword: bytes) -> SerotypeResults:
        r"""Type `ann` against `db_keyword` using cached `.bacz` results or in-process `Serotyper`."""
        kwd = db_keyword.decode("utf-8")
        cache = self._get_cache(kwd)
        if len(cache) > 0:
            hits = np.flatnonzero(cache.genomes == acc)
            if len(hits) > 0:
                return cache[hits[:1]]

        asm = self._to_genome_assembly(acc, ann)
        res = self._get_serotyper(kwd)(asm)
        if res is None:
            row = SerotypeResult(genome=acc, db_keyword=db_keyword).to_batch()
        else:
            n_pieces = len(res.locus_pieces)
            if n_pieces >= 1:
                ctg_idx = int(res.locus_pieces.ctg_indices[0])
                contig = bytes(ann.seqs.ids[ctg_idx]) if 0 <= ctg_idx < len(ann.seqs.ids) else b""
                start = int(res.locus_pieces.starts[0])
                end = int(res.locus_pieces.ends[0])
                strand = Strand.FORWARD if int(res.locus_pieces.strands[0]) >= 0 else Strand.REVERSE
            else:
                contig, start, end, strand = b"", 0, 0, Strand.UNSTRANDED
            flag = SerotypeCallFlags.encode(
                typeable=bool(res.typeable),
                problems=int(res.problems),
                n_pieces=n_pieces,
            )
            row = SerotypeResult(
                genome=acc,
                db_keyword=db_keyword,
                locus=bytes(res.best_locus_name),
                type_name=bytes(res.phenotype),
                contig=contig,
                start=start,
                end=end,
                strand=strand,
                identity=float(res.percent_identity),
                coverage=float(res.percent_coverage),
                score=float(res.best_locus_score),
                flag=flag,
            ).to_batch()

        updated = SerotypeResults.concat([cache, row]) if len(cache) > 0 else row
        self._caches[kwd] = updated
        path = self._cache_path(kwd)
        path.parent.mkdir(parents=True, exist_ok=True)
        BioIO.write(path, updated, fmt="bacz")
        return row

    def type_genome(self, acc: bytes, ann: AnnotatedSeqs, db_keywords: Sequence[bytes]) -> SerotypeResults:
        r"""Type `ann` across all `db_keywords` and return their concatenated `SerotypeResults`."""
        parts = [self.type_one(acc, ann, db_b) for db_b in db_keywords]
        return SerotypeResults.concat(parts) if parts else SerotypeResults.empty()


@final
class TruthCorpusBuilder:
    r"""End-to-end deterministic circular genome selector and Bloom-sieved read corpus builder."""

    name: ClassVar[str] = "truth"
    DEFAULT_CACHE_DIR: ClassVar[Path] = Path("tests/data/benchmarks/truth")
    DEFAULT_OUT_PATH: ClassVar[Path] = Path("tests/data/sim/truth.bacz")

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        raise TypeError("TruthCorpusBuilder is a static namespace and cannot be instantiated.")

    @classmethod
    def _ensure_kaptor_dbs(cls) -> Databases:
        if not DatabaseManager.default_path().is_file():
            DatabaseManager.add_specs("all")
        return DatabaseManager.resolve()

    @classmethod
    def _load_or_fetch_reports(cls, client: NcbiDatasetsClient, taxid: int, cache_dir: Path) -> AssemblyReports:
        rep_path = cache_dir / "reports" / f"{taxid}.bacz"
        if rep_path.is_file():
            return BioIO.read(rep_path, AssemblyReports)
        reps = client.search_by_taxon(
            taxid,
            assembly_level=AssemblyLevel.COMPLETE_GENOME,
            exclude_atypical=True,
        )
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        BioIO.write(rep_path, reps, fmt="bacz")
        return reps

    @classmethod
    def _load_or_fetch_annotated(cls, client: NcbiDatasetsClient, acc: str, cache_dir: Path) -> AnnotatedSeqs:
        ann_path = cache_dir / "genomes" / f"{acc}.bacz"
        if ann_path.is_file():
            return BioIO.read(ann_path, AnnotatedSeqs)
        ann = client.fetch_annotated_seqs([acc], allow_missing=True)
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        BioIO.write(ann_path, ann, fmt="bacz")
        return ann

    @classmethod
    def build(
        cls,
        *,
        out: Annotated[Path, Arg(short="-o", help="Output `GenomeTruths` `.bacz` path.")] = DEFAULT_OUT_PATH,
        cache_dir: Annotated[Path, Arg(help="Local cache directory for NCBI/Kaptive `.bacz` files.")] = (
            DEFAULT_CACHE_DIR
        ),
        seed: Annotated[int, Arg(help="Deterministic PRNG seed.")] = 42,
        n_per_group: Annotated[int, Arg(help="Circular genomes selected per `TruthGroup`.")] = 2,
        batch_size: Annotated[int, Arg(help="Candidate assemblies evaluated per batch.")] = 6,
        max_candidates: Annotated[int, Arg(help="Maximum shuffled candidates examined per group.")] = 80,
        illumina_depth: Annotated[float, Arg(help="Target whole-genome Illumina PE fold-depth.")] = 40.0,
        ont_depth: Annotated[float, Arg(help="Target whole-genome ONT fold-depth.")] = 30.0,
    ) -> dict[str, Any]:
        r"""Select `n_per_group` circular genomes per `TruthGroup`, simulate & sieve reads, and write `out`."""
        dbs = cls._ensure_kaptor_dbs()
        qc = AssemblyQcFilter()
        siever = BloomReadSiever()
        typer = KaptiveBatchTyper(cache_dir=cache_dir / "kaptive")
        groups = TruthGroups.default()

        selected: list[tuple[bytes, bytes, int, AnnotatedSeqs, SerotypeResults]] = []

        with NcbiDatasetsClient() as client:
            for g in groups:
                grp_b = bytes(g.key)
                taxid = int(g.taxid)
                req_dbs = tuple(bytes(x) for x in g.db_keywords.tolist())
                picker = DiversityPicker(required_dbs=req_dbs, n_pick=n_per_group)

                reps = cls._load_or_fetch_reports(client, taxid, cache_dir)
                qc_reps = qc(reps)
                if len(qc_reps) < n_per_group:
                    raise RuntimeError(
                        f"Group {grp_b.decode()} (taxid {taxid}) has only {len(qc_reps)} QC-passing assemblies."
                    )

                rng = np.random.default_rng(int(SplitMix64.seed_u64((int(seed) ^ taxid) & 0xFFFFFFFFFFFFFFFF)))
                order = rng.permutation(len(qc_reps))[:max_candidates]

                ann_by_acc: dict[bytes, AnnotatedSeqs] = {}
                typed_parts: list[SerotypeResults] = []
                picked = SerotypeResults.empty()

                for start in range(0, len(order), max(1, batch_size)):
                    for row_i in order[start : start + batch_size].tolist():
                        acc_b = bytes(qc_reps.accessions[row_i])
                        acc_s = acc_b.decode("ascii")
                        ann = cls._load_or_fetch_annotated(client, acc_s, cache_dir)
                        if len(ann) == 0 or not bool(ann.circular.all()):
                            continue
                        ann_by_acc[acc_b] = ann
                        typed_parts.append(typer.type_genome(acc_b, ann, req_dbs))

                    if typed_parts:
                        picked = picker(SerotypeResults.concat(typed_parts))
                        n_found = len(picked) // len(req_dbs)
                        n_pairs = len(
                            {
                                (bytes(d), bytes(loc))
                                for d, loc in zip(picked.db_keywords.tolist(), picked.loci.tolist(), strict=True)
                            }
                        )
                        if n_found >= n_per_group and n_pairs >= n_per_group * len(req_dbs):
                            break

                n_found = len(picked) // len(req_dbs) if len(picked) > 0 else 0
                if n_found < n_per_group:
                    raise RuntimeError(
                        f"Group {grp_b.decode()} (taxid {taxid}) yielded only {n_found}/{n_per_group} "
                        f"clean circular genomes after checking {len(order)} candidates."
                    )

                for i in range(n_per_group):
                    g_calls = picked[i * len(req_dbs) : (i + 1) * len(req_dbs)]
                    acc_b = bytes(g_calls.genomes[0])
                    selected.append((grp_b, acc_b, taxid, ann_by_acc[acc_b], g_calls))

        grp_list: list[bytes] = []
        acc_list: list[bytes] = []
        taxid_list: list[int] = []
        rep_counts: list[int] = []
        tot_lens: list[int] = []
        seed_list: list[int] = []
        call_batches: list[SerotypeResults] = []
        call_lens: list[int] = []
        ill_batches: list[Reads] = []
        ill_lens: list[int] = []
        ont_batches: list[Reads] = []
        ont_lens: list[int] = []

        for idx, (grp_b, acc_b, taxid, ann, g_calls) in enumerate(selected):
            g_seed = int(SplitMix64.seed_u64((int(seed) ^ ((idx + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF))
            ill_raw = ReadSimulator(
                error_model=ErrorModel.ILLUMINA,
                coverage=illumina_depth,
                seed=g_seed,
            )(ann)
            ont_raw = ReadSimulator(
                error_model=ErrorModel.ONT,
                coverage=ont_depth,
                seed=(g_seed ^ 0x5555555555555555) & 0xFFFFFFFFFFFFFFFF,
            )(ann)
            ill_sieved = siever(ill_raw, dbs)
            ont_sieved = siever(ont_raw, dbs)

            grp_list.append(grp_b)
            acc_list.append(acc_b)
            taxid_list.append(taxid)
            rep_counts.append(len(ann))
            tot_lens.append(int(ann.seqs.lengths.sum()))
            seed_list.append(g_seed)
            call_batches.append(g_calls)
            call_lens.append(len(g_calls))
            ill_batches.append(ill_sieved)
            ill_lens.append(len(ill_sieved))
            ont_batches.append(ont_sieved)
            ont_lens.append(len(ont_sieved))

        n_sel = len(selected)
        c_lens_arr = np.array(call_lens, dtype=np.int32)
        ill_lens_arr = np.array(ill_lens, dtype=np.int32)
        ont_lens_arr = np.array(ont_lens, dtype=np.int32)

        truth = GenomeTruths(
            groups=np.array(grp_list, dtype="S"),
            accessions=np.array(acc_list, dtype="S"),
            taxids=np.array(taxid_list, dtype=np.int32),
            n_replicons=np.array(rep_counts, dtype=np.uint16),
            total_lengths=np.array(tot_lens, dtype=np.int64),
            read_slots=np.arange(n_sel, dtype=np.uint32),
            illumina_depths=np.full(n_sel, float(illumina_depth), dtype=np.float32),
            ont_depths=np.full(n_sel, float(ont_depth), dtype=np.float32),
            seeds=np.array(seed_list, dtype=np.uint64),
            calls=SerotypeResults.concat(call_batches) if call_batches else SerotypeResults.empty(),
            offsets=GenomeTruths.lengths_to_offsets(c_lens_arr),
            lengths=c_lens_arr,
            illumina_reads=Reads.concat(ill_batches) if ill_batches else Reads.empty(),
            illumina_offsets=GenomeTruths.lengths_to_offsets(ill_lens_arr),
            illumina_lengths=ill_lens_arr,
            ont_reads=Reads.concat(ont_batches) if ont_batches else Reads.empty(),
            ont_offsets=GenomeTruths.lengths_to_offsets(ont_lens_arr),
            ont_lengths=ont_lens_arr,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        BioIO.write(out, truth, fmt="bacz")
        summary = cls._summarize(out)
        cls._print_summary(summary)
        return summary

    @classmethod
    def _summarize(cls, path: Path) -> dict[str, Any]:
        r"""Load `path` (`GenomeTruths`) and format a structured summary dictionary."""
        truth = BioIO.read(path, GenomeTruths)
        rows: list[dict[str, Any]] = []
        for g in truth:
            calls_fmt = [
                f"{bytes(c.db_keyword).decode()}:{bytes(c.locus).decode()} ({bytes(c.type_name).decode()})"
                for c in g.calls
            ]
            rows.append(
                {
                    "group": bytes(g.group).decode(),
                    "accession": bytes(g.accession).decode(),
                    "taxid": int(g.taxid),
                    "n_replicons": int(g.n_replicons),
                    "total_length": int(g.total_length),
                    "calls": calls_fmt,
                    "illumina_reads": len(g.illumina_reads),
                    "illumina_pairs": g.illumina_reads.n_pairs,
                    "ont_reads": len(g.ont_reads),
                }
            )
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "n_genomes": len(truth),
            "genomes": rows,
        }

    @classmethod
    def _print_summary(cls, summary: dict[str, Any]) -> None:
        r"""Render a concise terminal table to stderr for a `_summarize()` dictionary."""
        mb = summary["bytes"] / (1024 * 1024)
        print(f"{summary['path']} ({summary['n_genomes']} genomes, {mb:.2f} MiB)", file=sys.stderr)
        for row in summary["genomes"]:
            calls_s = ", ".join(row["calls"])
            print(
                f"  {row['group']:<9} {row['accession']:<16} taxid={row['taxid']:<4} "
                f"rep={row['n_replicons']:<2} bp={row['total_length']:>9,} "
                f"ill={row['illumina_pairs']:>5,}p ont={row['ont_reads']:>4,}  [{calls_s}]",
                file=sys.stderr,
            )

    @classmethod
    def inspect(
        cls,
        path: Annotated[Path, Arg(positional=True, help="Path to `truth.bacz` archive.")] = DEFAULT_OUT_PATH,
    ) -> dict[str, Any]:
        r"""Inspect ground-truth accessions, locus calls, and read counts in `path`."""
        summary = cls._summarize(path)
        cls._print_summary(summary)
        return summary
