r"""End-to-end 3-stage `.bacz` read-typing and assembly pipeline ([`StageEvent`][kaptor.pipeline.StageEvent], [`ReadIngestor`][kaptor.pipeline.ReadIngestor], [`KaptorPipeline`][kaptor.pipeline.KaptorPipeline]).

Coordinates [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter)-sieved read ingestion across
single-end, paired-end (`R1 R2`), auto-detected interleaved [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format),
[FASTA](https://en.wikipedia.org/wiki/FASTA_format), [GFA](https://gfa-spec.github.io/GFA-spec/),
standalone or hybrid `--long`, `stdin`, and upstream `.bacz` stage archives (`Reads`,
[`ScreenHits`][kaptor.screen.ScreenHits], [`LocusCalls`][kaptor.typing.LocusCalls],
[`LocusAssemblies`][kaptor.assemble.LocusAssemblies]) so every CLI stage operates one stream in,
one stream out.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from baclib.hashing import BloomFilter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader
from baclib.io.base import BioFormat, _BaseIO
from baclib.io.fastq import FastqReader
from baclib.pipeline import Pipeline
from baclib.seq.hashing import NtHash2
from baclib.seq.reads import ReadInfo, Reads, ReadTrimmer

from kaptor.assemble import LocusAssembler, LocusAssemblies
from kaptor.db import Databases
from kaptor.screen import ReadScreener, ScreenHits
from kaptor.typing import LocusCalls, LocusTyper


@dataclass(frozen=True, slots=True)
class StageEvent:
    r"""Immutable stage-completion telemetry event emitted during pipeline execution."""

    stage: str
    elapsed_s: float
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReadIngestor:
    r"""Single-sample read ingestion, long-read stamping, [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving, and short-read trimming.

    Supports single-end, auto-interleaved paired-end, dual-file paired (`R1 R2`), standalone or
    hybrid `--long`, `.bacz` archives, and single-peek non-seekable `stdin` streams. Local FASTQ
    files below the direct-read size ceiling load via native [Rust](https://www.rust-lang.org/)
    decompression (`BioIO.read`), while larger multi-gigabyte files and pipes stream in 64 MiB
    chunks for multi-core [Rayon](https://github.com/rayon-rs/rayon) sieving. `ReadInfo.IS_LONG` is
    stamped unconditionally on `--long` inputs and across unpaired chunks containing reads at least
    `AUTO_LONG_MIN_BP` bases long; `ReadTrimmer` runs strictly on short reads.
    """

    type InterleavedMode = bool | Literal["auto"]

    STDIN_SENTINELS: ClassVar[frozenset[str]] = frozenset({"-", "stdin", "/dev/stdin"})
    STDOUT_SENTINELS: ClassVar[frozenset[str]] = frozenset({"-", "stdout", "/dev/stdout"})
    READ_SUFFIXES: ClassVar[tuple[str, ...]] = (".fastq", ".fq", ".fasta", ".fna", ".fa", ".fas", ".gfa", ".bacz")
    MATE_TAGS: ClassVar[tuple[str, ...]] = ("_R1_001", "_R1", "_1", ".R1", ".1")
    AUTO_LONG_MIN_BP: ClassVar[int] = 1_000
    PEEK_BYTES: ClassVar[int] = 65_536
    FASTQ_CHUNK_BYTES: ClassVar[int] = 64 * 1024 * 1024
    DIRECT_GZIP_MAX_BYTES: ClassVar[int] = 500 * 1024 * 1024
    DIRECT_PLAIN_MAX_BYTES: ClassVar[int] = 3_800_000_000

    trimmer: ReadTrimmer | None = ReadTrimmer(min_length=31)
    batch_size: int = 65_536
    interleaved: ReadIngestor.InterleavedMode = "auto"
    bloom_fpr: float = 0.0001
    min_bloom_hits: int = 3
    long_min_bloom_hits: int = 8

    @classmethod
    def is_stdin(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches a sentinel in `STDIN_SENTINELS`."""
        return isinstance(value, (str, Path)) and str(value) in cls.STDIN_SENTINELS

    @classmethod
    def is_local_path(cls, source: Any) -> bool:
        r"""Return `True` if `source` is a local filesystem path rather than stdin or an open stream."""
        return isinstance(source, (str, Path)) and not cls.is_stdin(source)

    @classmethod
    def is_stdout(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches a sentinel in `STDOUT_SENTINELS`."""
        return isinstance(value, (str, Path)) and str(value) in cls.STDOUT_SENTINELS

    @classmethod
    def _count_stdin_refs(cls, value: Any) -> int:
        if value is None or isinstance(value, (bytes, bytearray, memoryview)):
            return 0
        if isinstance(value, (str, Path)):
            return 1 if cls.is_stdin(value) else 0
        if isinstance(value, Sequence):
            return sum(cls._count_stdin_refs(item) for item in value)
        return 0

    @classmethod
    def validate_single_stdin(cls, *sources: Any) -> None:
        r"""Ensure at most one input argument references standard input in a single invocation."""
        if sum(cls._count_stdin_refs(src) for src in sources) > 1:
            raise ValueError("Standard input ('-') can only be read once per command.")

    @classmethod
    def normalize_inputs(cls, inputs: Any, *, long_reads: Any = None) -> list[Any]:
        r"""Validate and normalize positional `inputs` (0 when `--long` alone, 1 single/interleaved, or 2 paired)."""
        cls.validate_single_stdin(inputs, long_reads)
        if isinstance(inputs, (str, Path, bytes, bytearray, memoryview)) or not isinstance(inputs, Sequence):
            return [inputs]
        items = list(inputs)
        if not items:
            return [] if long_reads is not None else [Path("-")]
        if len(items) > 2:
            raise ValueError(
                f"Expected 1 read/archive input or 2 paired FASTQ files (`R1 R2`), got {len(items)}. "
                "Use `--long` to combine an extra long-read file with paired short reads."
            )
        return items

    @classmethod
    def infer_sample_name(cls, source: Any, *, fallback: Any = None) -> bytes:
        r"""Derive a clean UTF-8 sample identifier from `source` (or `fallback` when `source` is empty)."""
        eff: Any = source
        if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
            eff = source[0] if len(source) > 0 else fallback
        elif source is None:
            eff = fallback
        if not isinstance(eff, (str, Path)) or cls.is_stdin(eff):
            return b"stdin"
        stem, _ = _BaseIO.strip_compression(Path(eff).name)
        lower = stem.lower()
        for ext in cls.READ_SUFFIXES:
            if lower.endswith(ext):
                stem = stem[: -len(ext)]
                break
        for mate_tag in cls.MATE_TAGS:
            if stem.endswith(mate_tag) and len(stem) > len(mate_tag):
                stem = stem[: -len(mate_tag)]
                break
        return (stem or "sample").encode("utf-8")

    @classmethod
    def stamp_long_reads(cls, reads: Reads, *, force: bool = False) -> Reads:
        r"""Set `ReadInfo.IS_LONG` on forced `--long` records or unpaired chunks reaching `AUTO_LONG_MIN_BP`."""
        if len(reads) == 0:
            return reads
        should_stamp = force or (reads.n_pairs == 0 and bool(np.any(reads.lengths >= cls.AUTO_LONG_MIN_BP)))
        if not should_stamp or bool(reads.is_long_mask.all()):
            return reads
        long_bit = np.uint32(ReadInfo.IS_LONG.encode(1))
        return reads.replace(infos=reads.infos | long_bit)

    def trim_reads(self, reads: Reads) -> Reads:
        r"""Apply short-read `ReadTrimmer` strictly to non-long reads (`~reads.is_long_mask`)."""
        if self.trimmer is None or len(reads) == 0:
            return reads
        long_mask = reads.is_long_mask
        if bool(long_mask.all()):
            return reads
        if not bool(long_mask.any()):
            return self.trimmer(reads)
        short_clean = self.trimmer(reads[~long_mask])
        long_kept = reads[long_mask]
        return long_kept if len(short_clean) == 0 else Reads.concat([short_clean, long_kept])

    def _prepare_chunk(self, chunk: Reads, *, force_long: bool, trim: bool) -> Reads:
        stamped = self.stamp_long_reads(chunk, force=force_long)
        return self.trim_reads(stamped) if trim else stamped

    @classmethod
    def _peek_is_long_fastq(cls, peek: bytes, *, force_long: bool = False) -> bool:
        r"""Return `True` when a FASTQ header peek contains unpaired or forced reads reaching `AUTO_LONG_MIN_BP`."""
        if not peek:
            return False
        try:
            _, seqs, _, _ = FastqReader._scan_records(peek, eof=False, limit=16)
        except ValueError:
            seqs = []
        if seqs:
            has_long = max(len(s) for s in seqs) >= cls.AUTO_LONG_MIN_BP
            return has_long and (force_long or not FastqReader._detect_interleaved_bytes(peek, eof=False))
        if len(peek) >= 4096:
            nl0 = peek.find(10)
            if nl0 != -1:
                nl1 = peek.find(10, nl0 + 1)
                first_seq_len = (nl1 if nl1 != -1 else len(peek)) - (nl0 + 1)
                return first_seq_len >= cls.AUTO_LONG_MIN_BP
        return False

    @staticmethod
    def _fastq_bloom_kwargs(bloom: BloomFilter | None, seed_k: int, *, min_hits: int) -> dict[str, Any]:
        if bloom is None:
            return {}
        return {
            "bloom": bloom,
            "hasher": NtHash2.DNA,
            "k": seed_k,
            "canonical": True,
            "min_hits": min_hits,
            "pair_mode": "any",
        }

    @classmethod
    def _peek_local_path(cls, path: Path) -> tuple[BioFormat, bytes]:
        with BioIO.open_stream(path) as stream:
            peek = stream.peek(cls.PEEK_BYTES)
        fmt = BioIO.sniff_bytes(peek, fallback=BioFormat.from_path(path))
        return fmt, peek

    @classmethod
    def _can_direct_read_fastq(cls, path: Path) -> bool:
        try:
            size = path.stat().st_size
        except OSError:
            return False
        _, comp = _BaseIO.strip_compression(path.name)
        return size < (cls.DIRECT_GZIP_MAX_BYTES if comp else cls.DIRECT_PLAIN_MAX_BYTES)

    def _sieve_local_path(
        self,
        path: Path,
        *,
        fmt: BioFormat,
        peek: bytes,
        bloom: BloomFilter | None,
        seed_k: int,
        is_long: bool | None = None,
        interleaved: InterleavedMode | None = None,
        trim: bool = True,
    ) -> Reads:
        force_long = bool(is_long)
        if fmt is BioFormat.FASTQ:
            eff_inter = self.interleaved if interleaved is None else interleaved
            eff_min_hits = (
                self.long_min_bloom_hits
                if self._peek_is_long_fastq(peek, force_long=force_long)
                else self.min_bloom_hits
            )
            fastq_kw: dict[str, Any] = {
                "interleaved": eff_inter,
                "is_long": is_long,
                **self._fastq_bloom_kwargs(bloom, seed_k, min_hits=eff_min_hits),
            }
            if self._can_direct_read_fastq(path):
                loaded = BioIO.read(path, Reads, fmt=BioFormat.FASTQ, **fastq_kw)
                return self._prepare_chunk(loaded, force_long=force_long, trim=trim)
            chunks: list[Reads] = []
            for chunk in BioIO.iter_batches(
                path,
                Reads,
                fmt=BioFormat.FASTQ,
                batch_size=self.batch_size,
                chunk_size=self.FASTQ_CHUNK_BYTES,
                **fastq_kw,
            ):
                clean = self._prepare_chunk(chunk, force_long=force_long, trim=trim)
                if len(clean) > 0:
                    chunks.append(clean)
            if not chunks:
                return Reads.empty()
            return chunks[0] if len(chunks) == 1 else Reads.concat(chunks)
        if fmt is BioFormat.BACZ:
            with BaczReader.from_file(path) as rdr:
                raw = rdr.load()
            if not isinstance(raw, Reads):
                raise TypeError(f"Expected Reads `.bacz` input, got {type(raw).__name__}.")
            return self._prepare_chunk(raw, force_long=force_long, trim=trim)
        loaded = BioIO.read(path, Reads, fmt=fmt, is_long=is_long)
        return self._prepare_chunk(loaded, force_long=force_long, trim=trim)

    def sieve_from_stream(
        self,
        stream: Any,
        *,
        source: Any,
        bloom: BloomFilter | None,
        seed_k: int,
        is_long: bool | None = None,
        interleaved: InterleavedMode | None = None,
        trim: bool = True,
    ) -> Reads:
        r"""Read and optionally Bloom-sieve `Reads` from an already-opened decompressed `PeekableReader`."""
        chunks: list[Reads] = []
        peek = stream.peek(self.PEEK_BYTES)
        fallback = (
            BioFormat.from_path(source) if isinstance(source, (str, Path)) and not self.is_stdin(source) else None
        )
        fmt = BioIO.sniff_bytes(peek, fallback=fallback)
        force_long = bool(is_long)
        if fmt is BioFormat.FASTQ:
            eff_inter = self.interleaved if interleaved is None else interleaved
            eff_min_hits = (
                self.long_min_bloom_hits
                if self._peek_is_long_fastq(peek, force_long=force_long)
                else self.min_bloom_hits
            )
            fastq_kw: dict[str, Any] = {
                "interleaved": eff_inter,
                "is_long": is_long,
                **self._fastq_bloom_kwargs(bloom, seed_k, min_hits=eff_min_hits),
            }
            for chunk in BioIO.iter_batches(
                stream,
                Reads,
                fmt=BioFormat.FASTQ,
                batch_size=self.batch_size,
                chunk_size=self.FASTQ_CHUNK_BYTES,
                **fastq_kw,
            ):
                clean = self._prepare_chunk(chunk, force_long=force_long, trim=trim)
                if len(clean) > 0:
                    chunks.append(clean)
        elif fmt is BioFormat.BACZ:
            with BaczReader(stream) as rdr:
                loaded = rdr.load()
                if not isinstance(loaded, Reads):
                    raise TypeError(f"Expected Reads `.bacz` input, got {type(loaded).__name__}.")
                clean = self._prepare_chunk(loaded, force_long=force_long, trim=trim)
                if len(clean) > 0:
                    chunks.append(clean)
        else:
            for chunk in BioIO.iter_batches(stream, Reads, fmt=fmt, batch_size=self.batch_size, is_long=is_long):
                clean = self._prepare_chunk(chunk, force_long=force_long, trim=trim)
                if len(clean) > 0:
                    chunks.append(clean)
        if not chunks:
            return Reads.empty()
        return chunks[0] if len(chunks) == 1 else Reads.concat(chunks)

    def sieve_inputs(
        self,
        items: list[Any],
        *,
        long_reads: Any = None,
        bloom: BloomFilter | None = None,
        seed_k: int = 31,
    ) -> Reads:
        r"""Ingest 0/1/2 primary inputs plus optional `--long` into one unified `Reads` batch."""
        parts: list[Reads] = []
        if len(items) == 2:
            pair_kw = self._fastq_bloom_kwargs(bloom, seed_k, min_hits=self.min_bloom_hits)
            if (
                self.is_local_path(items[0])
                and self.is_local_path(items[1])
                and self._can_direct_read_fastq(Path(items[0]))
                and self._can_direct_read_fastq(Path(items[1]))
            ):
                loaded = BioIO.read(Path(items[0]), Reads, r2=Path(items[1]), **pair_kw)
                clean = self._prepare_chunk(loaded, force_long=False, trim=True)
                if len(clean) > 0:
                    parts.append(clean)
            else:
                for chunk in BioIO.iter_batches(
                    items[0],
                    Reads,
                    r2=items[1],
                    batch_size=self.batch_size,
                    chunk_size=self.FASTQ_CHUNK_BYTES,
                    **pair_kw,
                ):
                    clean = self._prepare_chunk(chunk, force_long=False, trim=True)
                    if len(clean) > 0:
                        parts.append(clean)
        elif len(items) == 1:
            if self.is_local_path(items[0]):
                p0 = Path(items[0])
                fmt0, peek0 = self._peek_local_path(p0)
                primary = self._sieve_local_path(
                    p0,
                    fmt=fmt0,
                    peek=peek0,
                    bloom=bloom,
                    seed_k=seed_k,
                    is_long=None,
                    trim=True,
                )
            else:
                with BioIO.open_stream(items[0]) as stream:
                    primary = self.sieve_from_stream(
                        stream,
                        source=items[0],
                        bloom=bloom,
                        seed_k=seed_k,
                        is_long=None,
                        trim=True,
                    )
            if len(primary) > 0:
                parts.append(primary)

        if long_reads is not None:
            if self.is_local_path(long_reads):
                pl = Path(long_reads)
                fmtl, peekl = self._peek_local_path(pl)
                lr = self._sieve_local_path(
                    pl,
                    fmt=fmtl,
                    peek=peekl,
                    bloom=bloom,
                    seed_k=seed_k,
                    is_long=True,
                    interleaved=False,
                    trim=False,
                )
            else:
                with BioIO.open_stream(long_reads) as stream:
                    lr = self.sieve_from_stream(
                        stream,
                        source=long_reads,
                        bloom=bloom,
                        seed_k=seed_k,
                        is_long=True,
                        interleaved=False,
                        trim=False,
                    )
            if len(lr) > 0:
                parts.append(lr)

        if not parts:
            return Reads.empty()
        return parts[0] if len(parts) == 1 else Reads.concat(parts)

    def ingest_single_or_bacz(
        self,
        source: Any,
        *,
        get_bloom_and_k: Callable[[], tuple[BloomFilter | None, int]],
    ) -> tuple[Any | None, Reads | None]:
        r"""Peek once on `source` (safe for non-seekable `stdin`): return `(bacz_obj, None)` or `(None, sieved_reads)`."""
        if self.is_local_path(source):
            path = Path(source)
            fmt, peek = self._peek_local_path(path)
            if fmt is BioFormat.BACZ:
                with BaczReader.from_file(path) as rdr:
                    return rdr.load(), None
            bloom, seed_k = get_bloom_and_k()
            if bloom is None and seed_k <= 0:
                return None, Reads.empty()
            sieved = self._sieve_local_path(
                path,
                fmt=fmt,
                peek=peek,
                bloom=bloom,
                seed_k=seed_k,
                is_long=None,
                trim=True,
            )
            return None, sieved
        with BioIO.open_stream(source) as stream:
            if BaczReader.sniff(stream.peek(self.PEEK_BYTES)):
                with BaczReader(stream) as rdr:
                    return rdr.load(), None
            bloom, seed_k = get_bloom_and_k()
            if bloom is None and seed_k <= 0:
                return None, Reads.empty()
            sieved = self.sieve_from_stream(
                stream,
                source=source,
                bloom=bloom,
                seed_k=seed_k,
                is_long=None,
                trim=True,
            )
            return None, sieved


class KaptorPipeline(Pipeline[Reads, LocusCalls]):
    r"""Configured 3-stage pipeline (`screen`, `type`, `assemble`) over reads and `.bacz` archives.

    Attributes:
        dbs: Bound [`Databases`][kaptor.db.Databases] panel used when `dbs` is omitted at call time.
        trimmer: Optional `ReadTrimmer` applied strictly to short reads before screening and typing.
        screener: Stage-1 [`ReadScreener`][kaptor.screen.ReadScreener] shortlisting candidate loci.
        typer: Stage-2 [`LocusTyper`][kaptor.typing.LocusTyper] running competitive deconvolution and QC.
        assembler: Stage-3 [`LocusAssembler`][kaptor.assemble.LocusAssembler] building per-locus graphs.

    Examples:
        Run typing and targeted locus assembly from paired-end FASTQ files:

        ```python
        from kaptor.db import DatabaseManager
        from kaptor.pipeline import KaptorPipeline

        pipe = KaptorPipeline(dbs=DatabaseManager.resolve())
        calls = pipe.run_type(["sample_R1.fastq.gz", "sample_R2.fastq.gz"])
        assemblies = pipe.assembler(calls)
        ```
    """

    type InterleavedMode = ReadIngestor.InterleavedMode

    streamable: ClassVar[bool] = False

    dbs: Databases = field(default_factory=Databases.empty)
    trimmer: ReadTrimmer | None = ReadTrimmer(min_length=31)
    screener: ReadScreener = ReadScreener()
    typer: LocusTyper = LocusTyper()
    assembler: LocusAssembler = field(default_factory=LocusAssembler)

    @classmethod
    def infer_sample_name(cls, source: Any, *, fallback: Any = None) -> bytes:
        r"""Derive a clean UTF-8 sample identifier via [`ReadIngestor.infer_sample_name`][kaptor.pipeline.ReadIngestor.infer_sample_name]."""
        return ReadIngestor.infer_sample_name(source, fallback=fallback)

    def _ingestor(
        self,
        *,
        batch_size: int = 65_536,
        interleaved: InterleavedMode = "auto",
        bloom_fpr: float = 0.0001,
    ) -> ReadIngestor:
        return ReadIngestor(
            trimmer=self.trimmer,
            batch_size=batch_size,
            interleaved=interleaved,
            bloom_fpr=bloom_fpr,
        )

    @staticmethod
    def _emit_stage(
        on_stage: Callable[[StageEvent], None] | None,
        stage: str,
        t0: float,
        **metrics: Any,
    ) -> None:
        if on_stage is not None:
            on_stage(StageEvent(stage=stage, elapsed_s=time.perf_counter() - t0, metrics=metrics))

    @staticmethod
    def _sieve_metrics(sieved: Reads) -> dict[str, int]:
        return {
            "reads": len(sieved),
            "pairs": sieved.n_pairs,
            "long_reads": int(np.count_nonzero(sieved.is_long_mask)),
        }

    @staticmethod
    def _asm_metrics(asm: LocusAssemblies) -> dict[str, int]:
        return {
            "loci": len(asm),
            "unitigs": asm.total_nodes,
            "edges": asm.total_edges,
            "walks": len(asm.paths),
        }

    def __call__(
        self,
        reads: Reads,
        *,
        dbs: Databases | None = None,
        sample: bytes | str = b"sample",
    ) -> LocusCalls:
        r"""Stamp long reads, trim short reads, and type an in-memory `Reads` batch."""
        eff_dbs = self.dbs if dbs is None else dbs
        if len(eff_dbs.active_loci) == 0 or len(reads) == 0:
            return LocusCalls.empty()
        ing = self._ingestor()
        prepared = ing.trim_reads(ing.stamp_long_reads(reads))
        return self.typer(prepared, eff_dbs, sample=sample)

    def run_screen(
        self,
        inputs: Any,
        *,
        long_reads: Any = None,
        dbs: Databases | None = None,
        sample: bytes | str | None = None,
        batch_size: int = 65_536,
        interleaved: InterleavedMode = "auto",
        bloom_fpr: float = 0.0001,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> ScreenHits:
        r"""Run Stage-1 Bloom sieving and uncapped equivalence-class screening into [`ScreenHits`][kaptor.screen.ScreenHits]."""
        eff_dbs = self.dbs if dbs is None else dbs
        ing = self._ingestor(batch_size=batch_size, interleaved=interleaved, bloom_fpr=bloom_fpr)
        items = ing.normalize_inputs(inputs, long_reads=long_reads)
        eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample

        if len(items) == 1 and long_reads is None:
            t_sieve = time.perf_counter()
            loaded, sieved = ing.ingest_single_or_bacz(
                items[0],
                get_bloom_and_k=lambda: (
                    (eff_dbs.bloom_filter(fpr=bloom_fpr), eff_dbs.seed_k) if len(eff_dbs.active_loci) > 0 else (None, 0)
                ),
            )
            if isinstance(loaded, ScreenHits):
                self._emit_stage(on_stage, "screen", t_sieve, candidates=len(loaded), reads=len(loaded.reads))
                return loaded
            if isinstance(loaded, Reads):
                if len(eff_dbs.active_loci) == 0:
                    return ScreenHits.empty()
                prepared = ing.trim_reads(ing.stamp_long_reads(loaded))
                hits = self.screener(prepared, eff_dbs, sample=eff_sample)
                self._emit_stage(on_stage, "screen", t_sieve, candidates=len(hits), reads=len(hits.reads))
                return hits
            if loaded is not None:
                raise TypeError(f"`screen` expects reads or `ScreenHits`, got `{type(loaded).__name__}` `.bacz`.")
            assert sieved is not None
            self._emit_stage(on_stage, "sieve", t_sieve, **self._sieve_metrics(sieved))
            t_scr = time.perf_counter()
            hits = self.screener(sieved, eff_dbs, sample=eff_sample)
            self._emit_stage(on_stage, "screen", t_scr, candidates=len(hits), mapped=hits.n_mapped)
            return hits

        if len(eff_dbs.active_loci) == 0:
            return ScreenHits.empty()
        t_sieve = time.perf_counter()
        sieved = ing.sieve_inputs(
            items,
            long_reads=long_reads,
            bloom=eff_dbs.bloom_filter(fpr=bloom_fpr),
            seed_k=eff_dbs.seed_k,
        )
        self._emit_stage(on_stage, "sieve", t_sieve, **self._sieve_metrics(sieved))
        t_scr = time.perf_counter()
        hits = self.screener(sieved, eff_dbs, sample=eff_sample)
        self._emit_stage(on_stage, "screen", t_scr, candidates=len(hits), mapped=hits.n_mapped)
        return hits

    def run_type(
        self,
        inputs: Any,
        *,
        long_reads: Any = None,
        dbs: Databases | None = None,
        sample: bytes | str | None = None,
        batch_size: int = 65_536,
        interleaved: InterleavedMode = "auto",
        bloom_fpr: float = 0.0001,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> LocusCalls:
        r"""Run Stage-2 locus typing and mixture deconvolution from raw reads, `Reads` `.bacz`, or `ScreenHits` `.bacz`."""
        eff_dbs = self.dbs if dbs is None else dbs
        ing = self._ingestor(batch_size=batch_size, interleaved=interleaved, bloom_fpr=bloom_fpr)
        items = ing.normalize_inputs(inputs, long_reads=long_reads)

        if len(items) == 1 and long_reads is None:
            t0 = time.perf_counter()
            loaded, sieved = ing.ingest_single_or_bacz(
                items[0],
                get_bloom_and_k=lambda: (
                    (eff_dbs.bloom_filter(fpr=bloom_fpr), eff_dbs.seed_k) if len(eff_dbs.active_loci) > 0 else (None, 0)
                ),
            )
            if isinstance(loaded, LocusCalls):
                self._emit_stage(on_stage, "type", t0, calls=len(loaded))
                return loaded
            if isinstance(loaded, ScreenHits):
                calls = self.typer.type_screened(loaded, eff_dbs, sample=sample)
                self._emit_stage(on_stage, "type", t0, calls=len(calls), recruited=len(calls.recruited_reads))
                return calls
            if isinstance(loaded, Reads):
                eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
                prepared = ing.trim_reads(ing.stamp_long_reads(loaded))
                hits = self.screener(prepared, eff_dbs, sample=eff_sample)
                self._emit_stage(on_stage, "screen", t0, candidates=len(hits), reads=len(hits.reads))
                t_ty = time.perf_counter()
                calls = self.typer.type_screened(hits, eff_dbs, sample=eff_sample)
                self._emit_stage(on_stage, "type", t_ty, calls=len(calls), recruited=len(calls.recruited_reads))
                return calls
            if loaded is not None:
                raise TypeError(f"`type` expects reads, `ScreenHits`, or `LocusCalls`, got `{type(loaded).__name__}`.")
            assert sieved is not None
            eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
            self._emit_stage(on_stage, "sieve", t0, **self._sieve_metrics(sieved))
            t_scr = time.perf_counter()
            hits = self.screener(sieved, eff_dbs, sample=eff_sample)
            self._emit_stage(on_stage, "screen", t_scr, candidates=len(hits), mapped=hits.n_mapped)
            t_ty = time.perf_counter()
            calls = self.typer.type_screened(hits, eff_dbs, sample=eff_sample)
            self._emit_stage(on_stage, "type", t_ty, calls=len(calls), recruited=len(calls.recruited_reads))
            return calls

        hits = self.run_screen(
            items,
            long_reads=long_reads,
            dbs=eff_dbs,
            sample=sample,
            batch_size=batch_size,
            interleaved=interleaved,
            bloom_fpr=bloom_fpr,
            on_stage=on_stage,
        )
        t_ty = time.perf_counter()
        calls = self.typer.type_screened(hits, eff_dbs, sample=sample)
        self._emit_stage(on_stage, "type", t_ty, calls=len(calls), recruited=len(calls.recruited_reads))
        return calls

    def run_assemble(
        self,
        inputs: Any,
        *,
        long_reads: Any = None,
        dbs: Databases | None = None,
        db_resolver: Callable[[], Databases] | None = None,
        sample: bytes | str | None = None,
        batch_size: int = 65_536,
        interleaved: InterleavedMode = "auto",
        bloom_fpr: float = 0.0001,
        on_stage: Callable[[StageEvent], None] | None = None,
    ) -> LocusAssemblies:
        r"""Run Stage-3 targeted cDBG locus assembly from `LocusCalls` `.bacz`, `ScreenHits` `.bacz`, or raw reads."""
        ing = self._ingestor(batch_size=batch_size, interleaved=interleaved, bloom_fpr=bloom_fpr)
        items = ing.normalize_inputs(inputs, long_reads=long_reads)
        cached_dbs: list[Databases] = []

        def _get_dbs() -> Databases:
            if cached_dbs:
                return cached_dbs[0]
            resolved = (
                dbs
                if dbs is not None
                else (self.dbs if len(self.dbs) > 0 else (db_resolver() if db_resolver is not None else self.dbs))
            )
            cached_dbs.append(resolved)
            return resolved

        if len(items) == 1 and long_reads is None:
            t0 = time.perf_counter()
            loaded, sieved = ing.ingest_single_or_bacz(
                items[0],
                get_bloom_and_k=lambda: (
                    (d.bloom_filter(fpr=bloom_fpr), d.seed_k) if len((d := _get_dbs()).active_loci) > 0 else (None, 0)
                ),
            )
            if isinstance(loaded, LocusAssemblies):
                self._emit_stage(on_stage, "assemble", t0, **self._asm_metrics(loaded))
                return loaded
            if isinstance(loaded, LocusCalls):
                asm = self.assembler(loaded)
                self._emit_stage(on_stage, "assemble", t0, **self._asm_metrics(asm))
                return asm
            if isinstance(loaded, ScreenHits):
                calls = self.typer.type_screened(loaded, _get_dbs(), sample=sample)
                self._emit_stage(on_stage, "type", t0, calls=len(calls), recruited=len(calls.recruited_reads))
                t_a = time.perf_counter()
                asm = self.assembler(calls)
                self._emit_stage(on_stage, "assemble", t_a, **self._asm_metrics(asm))
                return asm
            if isinstance(loaded, Reads):
                eff_dbs = _get_dbs()
                eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
                prepared = ing.trim_reads(ing.stamp_long_reads(loaded))
                hits = self.screener(prepared, eff_dbs, sample=eff_sample)
                calls = self.typer.type_screened(hits, eff_dbs, sample=eff_sample)
                asm = self.assembler(calls)
                self._emit_stage(on_stage, "assemble", t0, **self._asm_metrics(asm))
                return asm
            assert sieved is not None
            eff_dbs = _get_dbs()
            eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
            hits = self.screener(sieved, eff_dbs, sample=eff_sample)
            calls = self.typer.type_screened(hits, eff_dbs, sample=eff_sample)
            asm = self.assembler(calls)
            self._emit_stage(on_stage, "assemble", t0, **self._asm_metrics(asm))
            return asm

        calls = self.run_type(
            items,
            long_reads=long_reads,
            dbs=_get_dbs(),
            sample=sample,
            batch_size=batch_size,
            interleaved=interleaved,
            bloom_fpr=bloom_fpr,
            on_stage=on_stage,
        )
        t_a = time.perf_counter()
        asm = self.assembler(calls)
        self._emit_stage(on_stage, "assemble", t_a, **self._asm_metrics(asm))
        return asm
