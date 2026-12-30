r"""Composable read screening, locus typing, targeted assembly, and synteny comparison pipeline ([`StepEvent`][kaptor.events.StepEvent], [`ReadIngestor`][kaptor.pipeline.ReadIngestor], [`KaptorPipeline`][kaptor.pipeline.KaptorPipeline]).

Coordinates read loading and filtering across single-end, paired-end (`R1 R2`), interleaved
[FASTQ](https://en.wikipedia.org/wiki/FASTQ_format), [FASTA](https://en.wikipedia.org/wiki/FASTA_format),
[GFA](https://gfa-spec.github.io/GFA-spec/), standalone or hybrid `--long`, `stdin`, and saved
`.bacz` result files (`Reads`, [`ScreenHits`][kaptor.screen.ScreenHits],
[`LocusCalls`][kaptor.typing.LocusCalls], `Assemblies`, and
[`LocusComparisons`][kaptor.viz.compare.LocusComparisons]).
"""

import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import field
from io import BufferedIOBase, RawIOBase
from pathlib import Path
from typing import IO, Any, ClassVar, Literal, cast, final

import numpy as np
from baclib.hashing import BloomFilter
from baclib.io.auto import BioIO
from baclib.io.bacz import BaczReader
from baclib.io.base import BioFormat, PeekableReader
from baclib.io.fastq import FastqReader
from baclib.pipeline import Pipeline
from baclib.seq.assembly import Assemblies
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.reads.error import ErrorModel
from baclib.seq.reads.models import ReadChemistry, ReadInfo, Reads
from baclib.seq.reads.qc import ReadTrimmer
from baclib.struct import Batch, Struct

from kaptor.assemble import LocusAssembler
from kaptor.db.models import Databases
from kaptor.events import StepEvent
from kaptor.screen import ReadScreener, ScreenHits
from kaptor.typing import LocusCalls, LocusTyper
from kaptor.viz.compare import LocusComparator, LocusComparisons


@final
class _TimedStdinReader(BufferedIOBase):
    r"""Non-closing `stdin` wrapper recording upstream pipe wait seconds in `StepEvent`."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> bytes:
        t0 = time.perf_counter()
        chunk = self._raw.read(-1 if size is None else size)
        StepEvent.record_stdin_wait(time.perf_counter() - t0)
        return chunk if isinstance(chunk, bytes) else bytes(chunk)

    def read1(self, size: int = -1) -> bytes:
        return self.read(65_536 if size < 0 else size)


class ReadIngestor(Struct):
    r"""Read loading, pre-filtering, platform tagging, and short-read quality trimming for one sample.

    Handles single-end, auto-detected interleaved paired-end, two-file paired (`R1 R2`), long-read
    (`--long`), saved `.bacz` archives, and piped `stdin` streams. Off-target reads are filtered out
    while streaming, long reads are tagged automatically when reads reach `AUTO_LONG_MIN_BP`, and
    short-read quality trimming runs only on non-long reads.
    """

    type InterleavedMode = bool | Literal["auto"]

    STDIN_SENTINELS: ClassVar[frozenset[str]] = BioIO.STDIN_SENTINELS
    STDOUT_SENTINELS: ClassVar[frozenset[str]] = BioIO.STDOUT_SENTINELS
    READ_SUFFIXES: ClassVar[tuple[str, ...]] = (".fastq", ".fq", ".fasta", ".fna", ".fa", ".fas", ".gfa", ".bacz")
    MATE_TAGS: ClassVar[tuple[str, ...]] = ("_R1_001", "_R1", "_1", ".R1", ".1")
    AUTO_LONG_MIN_BP: ClassVar[int] = 1_000
    PEEK_BYTES: ClassVar[int] = 65_536
    FASTQ_CHUNK_BYTES: ClassVar[int] = 64 * 1024 * 1024
    DIRECT_GZIP_MAX_BYTES: ClassVar[int] = 500 * 1024 * 1024
    DIRECT_PLAIN_MAX_BYTES: ClassVar[int] = 3_800_000_000
    _SHORT_BLOOM_DIVERGENCE: ClassVar[float] = 0.06
    _LONG_BLOOM_DIVERGENCE: ClassVar[float] = 0.07

    trimmer: ReadTrimmer | None = ReadTrimmer(min_length=31)
    batch_size: int = 65_536
    interleaved: ReadIngestor.InterleavedMode = "auto"
    bloom_fpr: float = 0.0001
    min_bloom_hits: int | None = None
    long_min_bloom_hits: int | None = None

    @classmethod
    def is_stdin(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches `STDIN_SENTINELS`."""
        return BioIO.is_stdin(value)

    @classmethod
    def is_local_path(cls, source: Any) -> bool:
        r"""Return `True` if `source` is a local filesystem path rather than stdin or an open stream."""
        return isinstance(source, (str, Path)) and not cls.is_stdin(source)

    @classmethod
    def is_stdout(cls, value: Any) -> bool:
        r"""Return `True` if `value` matches `STDOUT_SENTINELS`."""
        return BioIO.is_stdout(value)

    @classmethod
    def _count_stream_refs(cls, value: Any, sentinels: frozenset[str]) -> int:
        if (
            value is None
            or isinstance(value, (bytes, bytearray, memoryview))
            or hasattr(value, "read")
            or hasattr(value, "write")
        ):
            return 0
        if isinstance(value, (str, Path)):
            return 1 if str(value) in sentinels else 0
        if isinstance(value, Iterable):
            return sum(cls._count_stream_refs(item, sentinels) for item in value)
        return 0

    @classmethod
    def has_stdin(cls, *sources: Any) -> bool:
        r"""Return `True` if any argument (or nested iterable element) references standard input."""
        return cls._count_stream_refs(sources, cls.STDIN_SENTINELS) > 0

    @classmethod
    def has_stdout(cls, *targets: Any) -> bool:
        r"""Return `True` if any argument (or nested iterable element) references standard output."""
        return cls._count_stream_refs(targets, cls.STDOUT_SENTINELS) > 0

    @classmethod
    def validate_single_stdin(cls, *sources: Any) -> None:
        r"""Ensure at most one input argument references standard input in a single invocation."""
        if cls._count_stream_refs(sources, cls.STDIN_SENTINELS) > 1:
            raise ValueError("Standard input ('-') can only be read once per command.")

    @classmethod
    def reset_stdin_wait(cls) -> None:
        r"""Reset accumulated `stdin` upstream pipe wait time for the current command."""
        StepEvent.reset_stdin_wait()

    @classmethod
    def stdin_wait_s(cls) -> float:
        r"""Return cumulative upstream `stdin` read-wait seconds recorded in the current context."""
        return StepEvent.stdin_wait_s()

    @classmethod
    def active_elapsed_s(cls, t0: float, *, wait0: float = 0.0) -> float:
        r"""Return elapsed seconds since `t0` excluding time blocked reading upstream `stdin`."""
        return StepEvent.active_elapsed_s(t0, wait0=wait0)

    @classmethod
    def open_stdin(cls) -> PeekableReader:
        r"""Open `sys.stdin.buffer` as a non-closing magic-decompressed `PeekableReader` tracking wait time."""
        raw_in: Any = getattr(sys.stdin, "buffer", sys.stdin)
        return BioIO.open_stream(PeekableReader(_TimedStdinReader(raw_in), close_raw=False))

    @classmethod
    def open_stream(cls, source: Any) -> PeekableReader:
        r"""Open `source` as a magic-decompressed `PeekableReader`, timing `stdin` and preserving caller streams."""
        if cls.is_stdin(source):
            return cls.open_stdin()
        if not isinstance(source, (str, Path, bytes, bytearray, memoryview, PeekableReader)):
            return BioIO.open_stream(PeekableReader(source, close_raw=False))
        return BioIO.open_stream(source)

    @classmethod
    def open_bacz_reader(cls, source: Any) -> BaczReader:
        r"""Open a forward-streaming `.bacz` v2 `BaczReader` from a path, stdin, stream, or buffer."""
        if isinstance(source, PeekableReader):
            if not BaczReader.sniff(source.peek(8)):
                source.close()
                raise ValueError("Expected a binary .bacz archive stream, got non-BACZ content.")
            return BaczReader(source)
        if cls.is_stdin(source):
            return cls.open_bacz_reader(cls.open_stdin())
        if isinstance(source, (bytes, bytearray, memoryview)):
            rdr = BaczReader.from_bytes(source)
            head = rdr._handle.peek(8) if isinstance(rdr._handle, PeekableReader) else bytes(memoryview(source)[:8])
            if not BaczReader.sniff(head):
                rdr.close()
                raise ValueError("Expected a binary .bacz archive, got non-BACZ content.")
            return rdr
        if isinstance(source, (str, Path)):
            in_path = Path(source)
            if not in_path.is_file():
                raise FileNotFoundError(f"Archive does not exist: {in_path}")
            return BaczReader.from_file(in_path)
        stream = cls.open_stream(source)
        if not BaczReader.sniff(stream.peek(8)):
            stream.close()
            raise ValueError("Expected a binary .bacz archive stream, got non-BACZ content.")
        return BaczReader(stream)

    @classmethod
    def save_bacz(
        cls,
        batch: Batch[Any],
        dest: str | Path | IO[bytes] | BufferedIOBase | RawIOBase,
    ) -> int:
        r"""Write `batch` atomically to a `.bacz` file or directly to stdout / a binary stream."""
        if cls.is_stdout(dest) or hasattr(dest, "write"):
            target: Any = "-" if cls.is_stdout(dest) else dest
            return BioIO.write(target, batch, fmt="bacz")
        out = Path(cast(str | Path, dest))
        out.parent.mkdir(parents=True, exist_ok=True)
        return BioIO.write(out, batch, fmt="bacz")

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
        stem, _ = BioIO.strip_compression(Path(eff).name)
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
    def stamp_sample(cls, reads: Reads, sample: bytes | str) -> Reads:
        r"""Tag `reads` with a single canonical `sample` run name so downstream `Tool`s read `Reads.run_names[0]`."""
        sample_b = sample.encode("utf-8") if isinstance(sample, str) else bytes(sample)
        run_names = Reads.coerce_run_names(sample_b)
        if len(reads) == 0:
            return reads.replace(run_names=run_names)
        clear_run = np.uint32(~ReadInfo.RUN_ID.mask & 0xFFFFFFFF)
        infos = (reads.infos & clear_run).astype(np.uint32, copy=False)
        return reads.replace(infos=infos, run_names=run_names)

    @classmethod
    def stamp_screen_sample(cls, hits: ScreenHits, sample: bytes | str) -> ScreenHits:
        r"""Override the recorded sample label on both `hits.samples` and embedded `hits.reads`."""
        sample_b = sample.encode("utf-8") if isinstance(sample, str) else bytes(sample)
        stamped_reads = cls.stamp_sample(hits.reads, sample_b)
        if len(hits) == 0:
            return hits.replace(reads=stamped_reads)
        return hits.replace(
            samples=np.full(len(hits), sample_b, dtype=f"|S{max(len(sample_b), 1)}"), reads=stamped_reads
        )

    @classmethod
    def stamp_long_reads(cls, reads: Reads, *, force: bool = False) -> Reads:
        r"""Stamp `ReadInfo.IS_LONG` and infer `UNKNOWN` `ReadInfo.CHEMISTRY` (`PACBIO_HIFI` / `ONT_DUPLEX` / `ONT` / `ILLUMINA`)."""
        if len(reads) == 0:
            return reads
        infos = reads.infos
        long_bit = np.uint32(ReadInfo.IS_LONG.pack(1))
        should_long = force or (
            not bool(reads.is_long_mask.any())
            and reads.n_pairs == 0
            and bool(np.any(reads.lengths >= cls.AUTO_LONG_MIN_BP))
        )
        changed = False
        if should_long and not bool(reads.is_long_mask.all()):
            infos = infos | long_bit
            changed = True
        unk_mask = ReadInfo.CHEMISTRY.extract_array(infos) == np.uint32(ReadChemistry.UNKNOWN)
        if bool(np.any(unk_mask)):
            is_long_arr = (infos & long_bit) != np.uint32(0)
            unk_long = unk_mask & is_long_arr
            long_chem = ReadChemistry.ONT
            if bool(np.any(unk_long)):
                sub = reads[unk_long][:2_000]
                if len(sub.quals) > 0 and not bool(np.all(sub.quals == sub.quals[0])):
                    med_err = float(np.median(sub.expected_errors() / np.maximum(sub.lengths.astype(np.float32), 1.0)))
                    long_chem = (
                        ReadChemistry.PACBIO_HIFI
                        if med_err <= 0.002
                        else (ReadChemistry.ONT_DUPLEX if med_err <= 0.006 else ReadChemistry.ONT)
                    )
            clear_c = np.uint32(~ReadInfo.CHEMISTRY.mask & 0xFFFFFFFF)
            chem_bits = np.where(
                is_long_arr,
                np.uint32(ReadInfo.CHEMISTRY.pack(int(long_chem))),
                np.uint32(ReadInfo.CHEMISTRY.pack(int(ReadChemistry.ILLUMINA))),
            )
            stamped = (infos & clear_c) | chem_bits
            infos = (
                stamped if bool(np.all(unk_mask)) else np.where(unk_mask, stamped, infos).astype(np.uint32, copy=False)
            )
            changed = True
        return reads.replace(infos=infos) if changed else reads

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

    def _effective_bloom_hits(self, seeder: MinimizerSeeder | None, *, is_long: bool) -> int:
        if is_long and self.long_min_bloom_hits is not None:
            return int(self.long_min_bloom_hits)
        if not is_long and self.min_bloom_hits is not None:
            return int(self.min_bloom_hits)
        if seeder is None:
            return 6 if is_long else 2
        if is_long:
            ont_div = ErrorModel.ONT.replace(sub_rate=ErrorModel.ONT.sub_rate + self._LONG_BLOOM_DIVERGENCE)
            return ont_div.min_seed_hits(self.AUTO_LONG_MIN_BP, seeder, recall=0.99)
        ill_div = ErrorModel.ILLUMINA.replace(sub_rate=ErrorModel.ILLUMINA.sub_rate + self._SHORT_BLOOM_DIVERGENCE)
        return max(2, ill_div.min_seed_hits(150, seeder, recall=0.99))

    @staticmethod
    def _fastq_bloom_kwargs(
        bloom: BloomFilter | None,
        seeder: MinimizerSeeder | None,
        *,
        min_hits: int,
    ) -> dict[str, Any]:
        if bloom is None:
            return {}
        if seeder is not None:
            return {
                "bloom": bloom,
                "seeder": seeder,
                "min_hits": min_hits,
                "pair_mode": "any",
            }
        return {
            "bloom": bloom,
            "hasher": NtHash2.DNA,
            "k": 21,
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
        _, comp = BioIO.strip_compression(path.name)
        return size < (cls.DIRECT_GZIP_MAX_BYTES if comp else cls.DIRECT_PLAIN_MAX_BYTES)

    def _sieve_local_path(
        self,
        path: Path,
        *,
        fmt: BioFormat,
        peek: bytes,
        bloom: BloomFilter | None,
        seeder: MinimizerSeeder | None,
        is_long: bool | None = None,
        interleaved: InterleavedMode | None = None,
        trim: bool = True,
    ) -> Reads:
        force_long = bool(is_long)
        if fmt is BioFormat.FASTQ:
            eff_inter = self.interleaved if interleaved is None else interleaved
            eff_long = self._peek_is_long_fastq(peek, force_long=force_long)
            eff_min_hits = self._effective_bloom_hits(seeder, is_long=eff_long)
            fastq_kw: dict[str, Any] = {
                "interleaved": eff_inter,
                "is_long": is_long,
                **self._fastq_bloom_kwargs(bloom, seeder, min_hits=eff_min_hits),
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
        seeder: MinimizerSeeder | None,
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
            eff_long = self._peek_is_long_fastq(peek, force_long=force_long)
            eff_min_hits = self._effective_bloom_hits(seeder, is_long=eff_long)
            fastq_kw: dict[str, Any] = {
                "interleaved": eff_inter,
                "is_long": is_long,
                **self._fastq_bloom_kwargs(bloom, seeder, min_hits=eff_min_hits),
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
        seeder: MinimizerSeeder | None = None,
    ) -> Reads:
        r"""Ingest 0/1/2 primary inputs plus optional `--long` into one unified `Reads` batch."""
        parts: list[Reads] = []
        if len(items) == 2:
            pair_kw = self._fastq_bloom_kwargs(
                bloom, seeder, min_hits=self._effective_bloom_hits(seeder, is_long=False)
            )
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
                opened_stdin: list[PeekableReader] = []
                src0: Any = self.open_stdin() if self.is_stdin(items[0]) else items[0]
                if isinstance(src0, PeekableReader):
                    opened_stdin.append(src0)
                src1: Any = self.open_stdin() if self.is_stdin(items[1]) else items[1]
                if isinstance(src1, PeekableReader):
                    opened_stdin.append(src1)
                try:
                    for chunk in BioIO.iter_batches(
                        src0,
                        Reads,
                        r2=src1,
                        batch_size=self.batch_size,
                        chunk_size=self.FASTQ_CHUNK_BYTES,
                        **pair_kw,
                    ):
                        clean = self._prepare_chunk(chunk, force_long=False, trim=True)
                        if len(clean) > 0:
                            parts.append(clean)
                finally:
                    for st in opened_stdin:
                        st.close()
        elif len(items) == 1:
            if self.is_local_path(items[0]):
                p0 = Path(items[0])
                fmt0, peek0 = self._peek_local_path(p0)
                primary = self._sieve_local_path(
                    p0,
                    fmt=fmt0,
                    peek=peek0,
                    bloom=bloom,
                    seeder=seeder,
                    is_long=None,
                    trim=True,
                )
            else:
                with self.open_stream(items[0]) as stream:
                    primary = self.sieve_from_stream(
                        stream,
                        source=items[0],
                        bloom=bloom,
                        seeder=seeder,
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
                    seeder=seeder,
                    is_long=True,
                    interleaved=False,
                    trim=False,
                )
            else:
                with self.open_stream(long_reads) as stream:
                    lr = self.sieve_from_stream(
                        stream,
                        source=long_reads,
                        bloom=bloom,
                        seeder=seeder,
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
        get_bloom_and_seeder: Callable[[], tuple[BloomFilter | None, MinimizerSeeder | None]],
    ) -> tuple[Any | None, Reads | None]:
        r"""Peek once on `source` (safe for non-seekable `stdin`): return `(bacz_obj, None)` or `(None, sieved_reads)`."""
        if self.is_local_path(source):
            path = Path(source)
            fmt, peek = self._peek_local_path(path)
            if fmt is BioFormat.BACZ:
                with BaczReader.from_file(path) as rdr:
                    return rdr.load(), None
            bloom, seeder = get_bloom_and_seeder()
            if bloom is None and seeder is None:
                return None, Reads.empty()
            sieved = self._sieve_local_path(
                path,
                fmt=fmt,
                peek=peek,
                bloom=bloom,
                seeder=seeder,
                is_long=None,
                trim=True,
            )
            return None, sieved
        with self.open_stream(source) as stream:
            if BaczReader.sniff(stream.peek(self.PEEK_BYTES)):
                with BaczReader(stream) as rdr:
                    return rdr.load(), None
            bloom, seeder = get_bloom_and_seeder()
            if bloom is None and seeder is None:
                return None, Reads.empty()
            sieved = self.sieve_from_stream(
                stream,
                source=source,
                bloom=bloom,
                seeder=seeder,
                is_long=None,
                trim=True,
            )
            return None, sieved


class KaptorPipeline(Pipeline[Reads, LocusCalls]):
    r"""Composable read screening, locus typing, targeted assembly, and locus comparison pipeline.

    Attributes:
        dbs: Reference [`Databases`][kaptor.db.models.Databases] searched when `dbs` is not passed per call.
        trimmer: Optional `ReadTrimmer` applied to short reads before screening and typing.
        screener: [`ReadScreener`][kaptor.screen.ReadScreener] that shortlists candidate loci.
        typer: [`LocusTyper`][kaptor.typing.LocusTyper] that types loci and estimates strain proportions.
        assembler: [`LocusAssembler`][kaptor.assemble.LocusAssembler] that assembles matched locus reads.
        comparator: [`LocusComparator`][kaptor.viz.compare.LocusComparator] that annotates loci and computes synteny.

    Examples:
        Compose screening, typing, and targeted locus assembly with `baclib`'s `|` operator:

        ```python
        from kaptor.db.manager import DatabaseManager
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
    comparator: LocusComparator = field(default_factory=LocusComparator)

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
    def _sieve_metrics(sieved: Reads) -> dict[str, int]:
        return {
            "reads": len(sieved),
            "pairs": sieved.n_pairs,
            "long_reads": int(np.count_nonzero(sieved.is_long_mask)),
        }

    @staticmethod
    def _asm_metrics(asm: Assemblies) -> dict[str, int]:
        return {
            "loci": len(asm),
            "unitigs": asm.total_nodes,
            "edges": asm.total_edges,
            "walks": len(asm.paths),
        }

    def compose(self, dbs: Databases | None = None) -> Pipeline[Any, Assemblies]:
        r"""Return a `baclib` `Pipeline` composing `screener | typer | assembler` bound to `dbs`."""
        eff_dbs = self.dbs if dbs is None else dbs
        return self.screener.bind_targets(eff_dbs) | self.typer.bind_targets(eff_dbs) | self.assembler

    def __call__(
        self,
        reads: Reads,
        *,
        dbs: Databases | None = None,
        sample: bytes | str | None = None,
    ) -> LocusCalls:
        r"""Stamp long reads, trim short reads, and type an in-memory `Reads` batch."""
        eff_dbs = self.dbs if dbs is None else dbs
        if len(eff_dbs.active_loci) == 0 or len(reads) == 0:
            return LocusCalls.empty()
        ing = self._ingestor()
        prepared = ing.trim_reads(ing.stamp_long_reads(reads))
        if sample is not None:
            prepared = ing.stamp_sample(prepared, sample)
        return self.typer.bind_targets(eff_dbs)(prepared)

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
    ) -> ScreenHits:
        r"""Pre-filter reads and shortlist candidate loci into [`ScreenHits`][kaptor.screen.ScreenHits]."""
        eff_dbs = self.dbs if dbs is None else dbs
        ing = self._ingestor(batch_size=batch_size, interleaved=interleaved, bloom_fpr=bloom_fpr)
        items = ing.normalize_inputs(inputs, long_reads=long_reads)
        eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample

        if len(items) == 1 and long_reads is None:
            t_sieve, w0 = time.perf_counter(), ReadIngestor.stdin_wait_s()
            loaded, sieved = ing.ingest_single_or_bacz(
                items[0],
                get_bloom_and_seeder=lambda: (
                    (eff_dbs.bloom_filter(fpr=bloom_fpr), eff_dbs.seeder)
                    if len(eff_dbs.active_loci) > 0
                    else (None, None)
                ),
            )
            if isinstance(loaded, ScreenHits):
                out_hits = loaded if sample is None else ing.stamp_screen_sample(loaded, sample)
                StepEvent.emit("screen", t_sieve, {"candidates": len(out_hits), "reads": len(out_hits.reads)}, wait0=w0)
                return out_hits
            if isinstance(loaded, Reads):
                if len(eff_dbs.active_loci) == 0:
                    return ScreenHits.empty()
                t_scr = time.perf_counter()
                prepared = ing.stamp_sample(ing.trim_reads(ing.stamp_long_reads(loaded)), eff_sample)
                hits = self.screener.bind_targets(eff_dbs)(prepared)
                StepEvent.emit("screen", t_scr, {"candidates": len(hits), "reads": len(hits.reads)})
                return hits
            if loaded is not None:
                raise TypeError(f"`screen` expects reads or `ScreenHits`, got `{type(loaded).__name__}` `.bacz`.")
            assert sieved is not None
            StepEvent.emit("sieve", t_sieve, self._sieve_metrics(sieved), wait0=w0)
            t_scr = time.perf_counter()
            hits = self.screener.bind_targets(eff_dbs)(ing.stamp_sample(sieved, eff_sample))
            StepEvent.emit("screen", t_scr, {"candidates": len(hits), "mapped": hits.n_mapped})
            return hits

        if len(eff_dbs.active_loci) == 0:
            return ScreenHits.empty()
        t_sieve, w0 = time.perf_counter(), ReadIngestor.stdin_wait_s()
        sieved = ing.sieve_inputs(
            items,
            long_reads=long_reads,
            bloom=eff_dbs.bloom_filter(fpr=bloom_fpr),
            seeder=eff_dbs.seeder,
        )
        StepEvent.emit("sieve", t_sieve, self._sieve_metrics(sieved), wait0=w0)
        t_scr = time.perf_counter()
        hits = self.screener.bind_targets(eff_dbs)(ing.stamp_sample(sieved, eff_sample))
        StepEvent.emit("screen", t_scr, {"candidates": len(hits), "mapped": hits.n_mapped})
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
    ) -> LocusCalls:
        r"""Type loci and estimate strain proportions from reads, `Reads` `.bacz`, or `ScreenHits` `.bacz`."""
        eff_dbs = self.dbs if dbs is None else dbs
        ing = self._ingestor(batch_size=batch_size, interleaved=interleaved, bloom_fpr=bloom_fpr)
        items = ing.normalize_inputs(inputs, long_reads=long_reads)
        bound_scr = self.screener.bind_targets(eff_dbs)
        bound_ty = self.typer.bind_targets(eff_dbs)

        if len(items) == 1 and long_reads is None:
            t0, w0 = time.perf_counter(), ReadIngestor.stdin_wait_s()
            loaded, sieved = ing.ingest_single_or_bacz(
                items[0],
                get_bloom_and_seeder=lambda: (
                    (eff_dbs.bloom_filter(fpr=bloom_fpr), eff_dbs.seeder)
                    if len(eff_dbs.active_loci) > 0
                    else (None, None)
                ),
            )
            if isinstance(loaded, LocusCalls):
                StepEvent.emit("type", t0, {"calls": len(loaded)}, wait0=w0)
                return loaded
            if isinstance(loaded, ScreenHits):
                t_ty = time.perf_counter()
                eff_hits = loaded if sample is None else ing.stamp_screen_sample(loaded, sample)
                calls = bound_ty(eff_hits)
                StepEvent.emit("type", t_ty, {"calls": len(calls), "recruited": len(calls.recruited_reads)})
                return calls
            if isinstance(loaded, Reads):
                eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
                t_scr = time.perf_counter()
                prepared = ing.stamp_sample(ing.trim_reads(ing.stamp_long_reads(loaded)), eff_sample)
                hits = bound_scr(prepared)
                StepEvent.emit("screen", t_scr, {"candidates": len(hits), "reads": len(hits.reads)})
                t_ty = time.perf_counter()
                calls = bound_ty(hits)
                StepEvent.emit("type", t_ty, {"calls": len(calls), "recruited": len(calls.recruited_reads)})
                return calls
            if loaded is not None:
                raise TypeError(f"`type` expects reads, `ScreenHits`, or `LocusCalls`, got `{type(loaded).__name__}`.")
            assert sieved is not None
            eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
            StepEvent.emit("sieve", t0, self._sieve_metrics(sieved), wait0=w0)
            t_scr = time.perf_counter()
            hits = bound_scr(ing.stamp_sample(sieved, eff_sample))
            StepEvent.emit("screen", t_scr, {"candidates": len(hits), "mapped": hits.n_mapped})
            t_ty = time.perf_counter()
            calls = bound_ty(hits)
            StepEvent.emit("type", t_ty, {"calls": len(calls), "recruited": len(calls.recruited_reads)})
            return calls

        hits = self.run_screen(
            items,
            long_reads=long_reads,
            dbs=eff_dbs,
            sample=sample,
            batch_size=batch_size,
            interleaved=interleaved,
            bloom_fpr=bloom_fpr,
        )
        t_ty = time.perf_counter()
        calls = bound_ty(hits)
        StepEvent.emit("type", t_ty, {"calls": len(calls), "recruited": len(calls.recruited_reads)})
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
    ) -> Assemblies:
        r"""Assemble matched locus reads from `LocusCalls` `.bacz`, `ScreenHits` `.bacz`, or raw reads."""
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
            t0, w0 = time.perf_counter(), ReadIngestor.stdin_wait_s()
            loaded, sieved = ing.ingest_single_or_bacz(
                items[0],
                get_bloom_and_seeder=lambda: (
                    (d.bloom_filter(fpr=bloom_fpr), d.seeder)
                    if len((d := _get_dbs()).active_loci) > 0
                    else (None, None)
                ),
            )
            if isinstance(loaded, Assemblies):
                StepEvent.emit("assemble", t0, self._asm_metrics(loaded), wait0=w0)
                return loaded
            if isinstance(loaded, LocusCalls):
                t_a = time.perf_counter()
                asm = self.assembler(loaded)
                StepEvent.emit("assemble", t_a, self._asm_metrics(asm))
                return asm
            if isinstance(loaded, ScreenHits):
                t_ty = time.perf_counter()
                eff_hits = loaded if sample is None else ing.stamp_screen_sample(loaded, sample)
                calls = self.typer.bind_targets(_get_dbs())(eff_hits)
                StepEvent.emit("type", t_ty, {"calls": len(calls), "recruited": len(calls.recruited_reads)})
                t_a = time.perf_counter()
                asm = self.assembler(calls)
                StepEvent.emit("assemble", t_a, self._asm_metrics(asm))
                return asm
            if isinstance(loaded, Reads):
                eff_dbs = _get_dbs()
                eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
                t_scr = time.perf_counter()
                prepared = ing.stamp_sample(ing.trim_reads(ing.stamp_long_reads(loaded)), eff_sample)
                hits = self.screener.bind_targets(eff_dbs)(prepared)
                StepEvent.emit("screen", t_scr, {"candidates": len(hits), "reads": len(hits.reads)})
                t_ty = time.perf_counter()
                calls = self.typer.bind_targets(eff_dbs)(hits)
                StepEvent.emit("type", t_ty, {"calls": len(calls), "recruited": len(calls.recruited_reads)})
                t_a = time.perf_counter()
                asm = self.assembler(calls)
                StepEvent.emit("assemble", t_a, self._asm_metrics(asm))
                return asm
            assert sieved is not None
            eff_dbs = _get_dbs()
            eff_sample = ing.infer_sample_name(items, fallback=long_reads) if sample is None else sample
            StepEvent.emit("sieve", t0, self._sieve_metrics(sieved), wait0=w0)
            t_scr = time.perf_counter()
            hits = self.screener.bind_targets(eff_dbs)(ing.stamp_sample(sieved, eff_sample))
            StepEvent.emit("screen", t_scr, {"candidates": len(hits), "mapped": hits.n_mapped})
            t_ty = time.perf_counter()
            calls = self.typer.bind_targets(eff_dbs)(hits)
            StepEvent.emit("type", t_ty, {"calls": len(calls), "recruited": len(calls.recruited_reads)})
            t_a = time.perf_counter()
            asm = self.assembler(calls)
            StepEvent.emit("assemble", t_a, self._asm_metrics(asm))
            return asm

        calls = self.run_type(
            items,
            long_reads=long_reads,
            dbs=_get_dbs(),
            sample=sample,
            batch_size=batch_size,
            interleaved=interleaved,
            bloom_fpr=bloom_fpr,
        )
        t_a = time.perf_counter()
        asm = self.assembler(calls)
        StepEvent.emit("assemble", t_a, self._asm_metrics(asm))
        return asm

    def run_compare(
        self,
        inputs: Any = (),
        *,
        dbs: Databases | None = None,
        db_resolver: Callable[[], Databases] | None = None,
        refs: Sequence[str] = (),
        auto_ref: bool | None = None,
    ) -> LocusComparisons:
        r"""Annotate assembled loci, calls, or genomes and compute pairwise protein synteny."""
        t0, w0 = time.perf_counter(), ReadIngestor.stdin_wait_s()
        if isinstance(inputs, (str, Path, bytes, bytearray, memoryview, Batch)) or not isinstance(inputs, Sequence):
            raw_items: list[Any] = [inputs]
        else:
            raw_items = list(inputs)
        ReadIngestor.validate_single_stdin(raw_items)

        resolved_sources: list[Any] = []
        for item in raw_items:
            if ReadIngestor.is_stdin(item):
                with ReadIngestor.open_bacz_reader(item) as rdr:
                    resolved_sources.append(rdr.load())
            else:
                resolved_sources.append(item)

        if len(resolved_sources) == 1 and isinstance(resolved_sources[0], LocusComparisons) and not refs:
            existing = resolved_sources[0]
            StepEvent.emit(
                "compare",
                t0,
                {"tracks": len(existing), "genes": len(existing.gene_ids), "edges": len(existing.edges)},
                wait0=w0,
            )
            return existing

        eff_dbs = (
            dbs
            if dbs is not None
            else (self.dbs if len(self.dbs) > 0 else (db_resolver() if db_resolver is not None else Databases.empty()))
        )
        eff_comp = self.comparator
        updates: dict[str, Any] = {}
        if refs:
            updates["refs"] = tuple(refs)
        if auto_ref is not None:
            updates["auto_ref"] = bool(auto_ref)
        if updates:
            eff_comp = eff_comp.replace(**updates)

        res = eff_comp.compare_sources(resolved_sources, eff_dbs)
        StepEvent.emit(
            "compare",
            t0,
            {"tracks": len(res), "genes": len(res.gene_ids), "edges": len(res.edges)},
            wait0=w0,
        )
        return res
