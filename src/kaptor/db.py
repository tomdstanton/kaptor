r"""Single-archive multi-scheme reference databases ([`Databases`][kaptor.db.Databases]) and store management ([`DatabaseManager`][kaptor.db.DatabaseManager]).

Compiles [Kaptive](https://github.com/klebgenomics/Kaptive) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/)
and [TOML](https://toml.io/) reference repositories into [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA)
`RaggedBatch` containers stored in a single [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md)
`.bacz` archive.
"""

import json
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import field
from pathlib import Path
from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.client.base import Client
from baclib.hashing import BloomFilter, KeyedBase
from baclib.interval import Intervals
from baclib.io.genbank import GenBankReader
from baclib.io.store import BatchStore
from baclib.pipeline import Tool
from baclib.seq.alphabet import GeneticCode
from baclib.seq.genome import AnnotatedSeqs
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import ColoredSeeds, MinimizerSeeder, Seed, SeedColorer, Seeds
from baclib.seq.models import FeatureKey, Features, Qualifiers, Seq, Seqs
from baclib.struct import Column, RaggedBatch, View
from baclib.types import Types


class DatabaseError(Exception):
    r"""Exception raised for database metadata, format, network, or loading failures."""


class StaleDatabaseError(DatabaseError):
    r"""Exception raised when a cached `.bacz` database uses an incompatible schema version."""


class Locus(View["Loci"]):
    r"""Zero-copy cursor over one reference locus and its expected CDS annotations in [`Loci`][kaptor.db.Loci]."""

    __slots__ = ()
    _batch: Loci

    seq: Column[Seq] = Column("seqs")
    serotype: Column[bytes] = Column("serotypes", bytes)
    seed: Column[Seed[Any]] = Column("seeds")

    def __init__(
        self,
        seq: Seq,
        serotype: bytes = b"",
        *,
        seed: Seed[Any] | None = None,
        gene_intervals: Intervals | None = None,
        genes: Seqs[Any] | None = None,
        translations: Seqs[Any] | None = None,
        ref_prot_lengths: Types.Float32Array | None = None,
        gene_positions: Types.UInt16Array | None = None,
        gene_clusters: Types.BytesArray | None = None,
        gene_products: Types.BytesArray | None = None,
    ) -> None:
        g_ivs = Intervals.empty() if gene_intervals is None else gene_intervals
        n_g = len(g_ivs)
        sd_batch = Seeds.empty() if seed is None else seed.to_batch()
        if len(sd_batch) == 0:
            sd_batch = Seeds(
                hashes=Types.EMPTY_U64,
                positions=Types.EMPTY_U32,
                strands=Types.EMPTY_I8,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.zeros(1, dtype=np.int32),
            )
        self._bind_batch(
            Loci(
                seqs=seq.to_batch(),
                serotypes=Databases._scalar_bytes(serotype),
                seeds=sd_batch,
                gene_intervals=g_ivs,
                genes=Seqs.empty() if genes is None else genes,
                translations=Seqs.empty() if translations is None else translations,
                ref_prot_lengths=np.ones(n_g, dtype=np.float32) if ref_prot_lengths is None else ref_prot_lengths,
                gene_positions=np.arange(1, n_g + 1, dtype=np.uint16) if gene_positions is None else gene_positions,
                gene_clusters=np.full(n_g, b"", dtype="|S1") if gene_clusters is None else gene_clusters,
                gene_products=np.full(n_g, b"", dtype="|S1") if gene_products is None else gene_products,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.array([n_g], dtype=np.int32),
            ),
            0,
        )

    @property
    def _gene_slice(self) -> slice:
        off = int(self._batch.offsets[self._index])
        return slice(off, off + int(self._batch.lengths[self._index]))

    @property
    def gene_intervals(self) -> Intervals:
        r"""Zero-copy CDS `Intervals` slice for this locus."""
        return self._batch.gene_intervals[self._gene_slice]

    @property
    def genes(self) -> Seqs[Any]:
        r"""Zero-copy CDS nucleotide `Seqs` slice for this locus."""
        return self._batch.genes[self._gene_slice]

    @property
    def translations(self) -> Seqs[Any]:
        r"""Zero-copy CDS protein `Seqs` slice for this locus."""
        return self._batch.translations[self._gene_slice]

    @property
    def ref_prot_lengths(self) -> Types.Float32Array:
        r"""Zero-copy slice of stop-truncated reference protein lengths."""
        return self._batch.ref_prot_lengths[self._gene_slice]

    @property
    def gene_positions(self) -> Types.UInt16Array:
        r"""Zero-copy slice of 1-based expected syntenic gene positions."""
        return self._batch.gene_positions[self._gene_slice]

    @property
    def gene_clusters(self) -> Types.BytesArray:
        r"""Zero-copy slice of CDS `/gene` cluster symbols."""
        return self._batch.gene_clusters[self._gene_slice]

    @property
    def gene_products(self) -> Types.BytesArray:
        r"""Zero-copy slice of CDS `/product` descriptions."""
        return self._batch.gene_products[self._gene_slice]

    def __len__(self) -> int:
        r"""Return the number of expected CDS genes annotated on this locus."""
        return int(self._batch.lengths[self._index])


class Loci(RaggedBatch[Locus]):
    r"""Ragged [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) batch of reference loci, minimizer seeds, and expected CDS annotations."""

    _ragged_fields: ClassVar[tuple[str, ...]] = (
        "gene_intervals",
        "genes",
        "translations",
        "ref_prot_lengths",
        "gene_positions",
        "gene_clusters",
        "gene_products",
    )
    _view_type: ClassVar[type[Any] | None] = Locus

    seqs: Seqs[Any] = field(default_factory=Seqs.empty)
    serotypes: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    seeds: Seeds[Any] = field(default_factory=Seeds.empty)
    gene_intervals: Intervals = field(default_factory=Intervals.empty)
    genes: Seqs[Any] = field(default_factory=Seqs.empty)
    translations: Seqs[Any] = field(default_factory=Seqs.empty)
    ref_prot_lengths: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    gene_positions: Types.UInt16Array = field(default_factory=lambda: Types.EMPTY_U16)
    gene_clusters: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    gene_products: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)

    def to_annotated_seqs(self) -> AnnotatedSeqs:
        r"""Build a contiguous `AnnotatedSeqs` batch of CDS features for `Variants.csq` evaluation."""
        n_loci = len(self)
        if n_loci == 0:
            return AnnotatedSeqs.empty()
        s, e = self.active_bounds
        n_genes = e - s
        if n_genes == 0:
            zeros = np.zeros(n_loci, dtype=np.int32)
            return AnnotatedSeqs(
                seqs=self.seqs,
                circular=np.zeros(n_loci, dtype=np.bool_),
                features=Features.empty(),
                offsets=zeros,
                lengths=zeros.copy(),
            )
        gene_ids = self.genes.ids[s:e]
        clusters = self.gene_clusters[s:e]
        q_keys: list[bytes] = []
        q_vals: list[bytes] = []
        f_lens = np.empty(n_genes, dtype=np.int32)
        for i in range(n_genes):
            gid = bytes(gene_ids[i])
            cls_b = bytes(clusters[i])
            q_keys.append(b"locus_tag")
            q_vals.append(gid)
            if cls_b:
                q_keys.append(b"gene")
                q_vals.append(cls_b)
                f_lens[i] = 2
            else:
                f_lens[i] = 1
        qv_lens = np.fromiter((len(v) for v in q_vals), dtype=np.int32, count=len(q_vals))
        qv_offs = RaggedBatch.lengths_to_offsets(qv_lens)
        joined = b"".join(q_vals)
        quals = Qualifiers(
            keys=np.array(q_keys, dtype="S"),
            values=np.frombuffer(joined, dtype=np.uint8).copy() if joined else Types.EMPTY_U8,
            offsets=qv_offs,
            lengths=qv_lens,
        )
        feats = Features(
            keys=np.full(n_genes, int(FeatureKey.CDS), dtype=np.uint8),
            intervals=self.gene_intervals[s:e],
            qualifiers=quals,
            offsets=RaggedBatch.lengths_to_offsets(f_lens),
            lengths=f_lens,
        )
        return AnnotatedSeqs(
            seqs=self.seqs,
            circular=np.zeros(n_loci, dtype=np.bool_),
            features=feats,
            offsets=RaggedBatch.lengths_to_offsets(self.lengths),
            lengths=self.lengths,
        )


class Database(View["Databases"]):
    r"""Zero-copy cursor over one curated reference database inside [`Databases`][kaptor.db.Databases]."""

    __slots__ = ()
    _batch: Databases

    keyword: Column[bytes] = Column("keywords", bytes)
    name: Column[bytes] = Column("names", bytes)
    genbank: Column[bytes] = Column("genbanks", bytes)
    organism: Column[bytes] = Column("organisms", bytes)
    taxon: Column[int] = Column("taxa", int)
    antigen: Column[bytes] = Column("antigens", bytes)
    pathway: Column[bytes] = Column("pathways", bytes)
    version: Column[bytes] = Column("versions", bytes)
    id_threshold: Column[float] = Column("id_thresholds", float)
    owner: Column[bytes] = Column("owners", bytes)
    repo: Column[bytes] = Column("repos", bytes)
    branch: Column[bytes] = Column("branches", bytes)
    doi: Column[bytes] = Column("dois", bytes)
    contact: Column[bytes] = Column("contacts", bytes)

    def __init__(
        self,
        keyword: bytes,
        name: bytes,
        *,
        loci: Loci | None = None,
        genbank: bytes = b"",
        organism: bytes = b"",
        taxon: int = 0,
        antigen: bytes = b"",
        pathway: bytes = b"",
        version: bytes = b"0.0.0",
        id_threshold: float = 82.5,
        owner: bytes = b"",
        repo: bytes = b"",
        branch: bytes = b"main",
        doi: bytes = b"[]",
        contact: bytes = b"{}",
    ) -> None:
        loc = Loci.empty() if loci is None else loci
        s1 = Databases._scalar_bytes
        self._bind_batch(
            Databases(
                keywords=s1(keyword),
                names=s1(name),
                genbanks=s1(genbank),
                organisms=s1(organism),
                taxa=np.array([int(taxon)], dtype=np.uint32),
                antigens=s1(antigen),
                pathways=s1(pathway),
                versions=s1(version),
                id_thresholds=np.array([float(id_threshold)], dtype=np.float32),
                owners=s1(owner),
                repos=s1(repo),
                branches=s1(branch),
                dois=s1(doi),
                contacts=s1(contact),
                loci=loc,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.array([len(loc)], dtype=np.int32),
            ),
            0,
        )

    @property
    def loci(self) -> Loci:
        r"""Zero-copy [`Loci`][kaptor.db.Loci] slice owned by this database."""
        off = int(self._batch.offsets[self._index])
        return self._batch.loci[off : off + int(self._batch.lengths[self._index])]

    def __len__(self) -> int:
        r"""Return the number of primary loci stored in this database."""
        return int(self._batch.lengths[self._index])


class Databases(RaggedBatch[Database], KeyedBase):
    r"""Keyed `RaggedBatch` packing one or more reference typing schemes into a single `.bacz` archive.

    Persisted via `BatchStore` with one Row Group per database so metadata queries avoid
    decompressing sequences or seeds, while `store[keywords]` or `store.to_batch()` loads selected
    or all schemes for joint multi-database typing.

    References:
        - Wyres, K. L., et al. (2016). Identification of Klebsiella capsule synthesis loci from
          whole genome data. *Microbial Genomics*, 2(12), e000102.
        - Lam, M. M. C., et al. (2022). Kaptive 2.0: updated capsule and lipopolysaccharide locus
          typing for the Klebsiella pneumoniae species complex. *Microbial Genomics*, 8(3), 000800.

    Examples:
        Resolve installed schemes and build a shared Bloom filter for read sieving:

        ```python
        from kaptor.db import DatabaseManager

        dbs = DatabaseManager.resolve(["kpsc_k", "kpsc_o"])
        bloom = dbs.bloom_filter()
        assert len(dbs) == 2 and len(dbs.active_loci) > 0
        ```
    """

    SCHEMA_VERSION: ClassVar[int] = 1
    DEFAULT_K: ClassVar[int] = 21
    DEFAULT_W: ClassVar[int] = 11

    _key_field: ClassVar[str] = "keywords"
    _ragged_fields: ClassVar[tuple[str, ...]] = ("loci",)
    _shared_fields: ClassVar[tuple[str, ...]] = ("schema_meta",)
    _view_type: ClassVar[type[Any] | None] = Database

    keywords: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    names: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    genbanks: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    organisms: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    taxa: Types.UInt32Array = field(default_factory=lambda: Types.EMPTY_U32)
    antigens: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    pathways: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    versions: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    id_thresholds: Types.Float32Array = field(default_factory=lambda: Types.EMPTY_F32)
    owners: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    repos: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    branches: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    dois: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    contacts: Types.BytesArray = field(default_factory=lambda: Types.EMPTY_BYTES)
    loci: Loci = field(default_factory=Loci.empty)
    offsets: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    lengths: Types.Int32Array = field(default_factory=lambda: Types.EMPTY_I32)
    schema_meta: Types.Int32Array = field(
        default_factory=lambda: np.array([1, 21, 11], dtype=np.int32),
    )
    _bloom_cache: BloomFilter | None = field(default=None, init=False, repr=False, compare=False, hash=False)
    _colored_seeds_cache: ColoredSeeds | None = field(default=None, init=False, repr=False, compare=False, hash=False)

    @staticmethod
    def _scalar_bytes(val: bytes | str) -> Types.BytesArray:
        raw = val.encode("utf-8") if isinstance(val, str) else bytes(val)
        return np.array([raw], dtype=f"|S{max(len(raw), 1)}")

    @property
    def schema_version(self) -> int:
        r"""Stored binary schema revision."""
        return int(self.schema_meta[0]) if len(self.schema_meta) >= 1 else 0

    @property
    def seed_k(self) -> int:
        r"""Canonical minimizer $k$-mer length used to build `loci.seeds`."""
        return int(self.schema_meta[1]) if len(self.schema_meta) >= 2 else self.DEFAULT_K

    @property
    def seed_w(self) -> int:
        r"""Canonical minimizer window length used to build `loci.seeds`."""
        return int(self.schema_meta[2]) if len(self.schema_meta) >= 3 else self.DEFAULT_W

    @property
    def seeder(self) -> MinimizerSeeder:
        r"""`MinimizerSeeder` matching `self.loci.seeds`."""
        return MinimizerSeeder(k=self.seed_k, w=self.seed_w, canonical=True, hasher=NtHash2.DNA)

    @property
    def active_loci(self) -> Loci:
        r"""Active [`Loci`][kaptor.db.Loci] slice respecting `self.active_bounds`."""
        if len(self) == 0:
            return Loci.empty()
        s, e = self.active_bounds
        return self.loci if (s == 0 and e == len(self.loci)) else self.loci[s:e]

    @property
    def locus_db_indices(self) -> Types.UInt32Array:
        r"""Database row index owning each active global locus."""
        return self.segment_ids

    @property
    def qualified_locus_names(self) -> Types.BytesArray:
        r"""Active locus names formatted as `<keyword>:<locus_id>` to avoid cross-scheme collisions."""
        act = self.active_loci
        if len(act) == 0:
            return Types.EMPTY_BYTES
        db_idx = self.locus_db_indices
        return np.strings.add(np.strings.add(self.keywords[db_idx], b":"), act.seqs.ids)

    def expected_genes_per_locus(self) -> Types.Int32Array:
        r"""Return expected CDS counts per active locus."""
        return self.active_loci.lengths

    def expected_bp_per_locus(self) -> Types.Int64Array:
        r"""Return total expected CDS base pairs per active locus."""
        act = self.active_loci
        n_loci = len(act)
        if n_loci == 0:
            return Types.EMPTY_I64
        s, e = act.active_bounds
        if e <= s:
            return np.zeros(n_loci, dtype=np.int64)
        gene_lens = act.genes.lengths[s:e].astype(np.int64, copy=False)
        out = np.zeros(n_loci, dtype=np.int64)
        np.add.at(out, act.segment_ids, gene_lens)
        return out

    def bloom_filter(self, *, fpr: float = 0.0001) -> BloomFilter:
        r"""Build and cache a blocked [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) over active locus seeds."""
        if fpr == 0.0001 and (cached := self._bloom_cache) is not None:
            return cached
        act_seeds = self.active_loci.seeds
        s, e = act_seeds.active_bounds
        hashes = act_seeds.hashes[s:e] if e > s else Types.EMPTY_U64
        bf = BloomFilter.from_hashes(hashes, fpr=fpr)
        if fpr == 0.0001:
            object.__setattr__(self, "_bloom_cache", bf)
        return bf

    @property
    def colored_seeds(self) -> ColoredSeeds:
        r"""Lazily interned `ColoredSeeds` over all active loci."""
        if (cached := self._colored_seeds_cache) is not None:
            return cached
        act = self.active_loci
        if len(act) == 0:
            cs = ColoredSeeds.empty()
        else:
            cs = SeedColorer(names=self.qualified_locus_names)(act.seeds)
            object.__setattr__(cs, "_is_canonical", True)
        object.__setattr__(self, "_colored_seeds_cache", cs)
        return cs

    def select(self, selectors: str | bytes | Sequence[str | bytes] | None) -> Databases:
        r"""Filter `self` by database keyword(s), returning `self` when `selectors` is `None` or `"all"`."""
        if selectors is None:
            return self
        if isinstance(selectors, (str, bytes)):
            key_s = selectors.decode("utf-8") if isinstance(selectors, bytes) else selectors
            if key_s == "all":
                return self
            key_b = key_s.encode("utf-8")
            return self[[key_b]]
        items = [s.encode("utf-8") if isinstance(s, str) else bytes(s) for s in selectors]
        if not items or b"all" in items:
            return self
        return self[items]


class DatabaseCompiler(Tool[AnnotatedSeqs, Databases]):
    r"""Compile annotated locus records into a single-database [`Databases`][kaptor.db.Databases] batch.

    Extracts primary [Kaptive](https://github.com/klebgenomics/Kaptive) locus records from
    [`AnnotatedSeqs`][baclib.seq.genome.AnnotatedSeqs], skips `Extra genes:` cassettes, translates
    CDS features under [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
    Table 11, and pre-computes canonical `NtHash2.DNA` minimizer seeds.

    Attributes:
        k: Canonical minimizer [k-mer](https://en.wikipedia.org/wiki/K-mer) length.
        w: Canonical minimizer window length.
    """

    streamable: ClassVar[bool] = False
    _REQUIRED_KEYS: ClassVar[tuple[str, ...]] = tuple(
        "name keyword genbank organism taxon antigen pathway version id_threshold doi owner repo branch contact".split()
    )
    _DEFAULT_META: ClassVar[dict[str, Any]] = dict(
        zip(
            _REQUIRED_KEYS,
            ("Custom locus database", "custom", "", "", 0, "", "", "0.0.0", 80.0, [], "", "", "", []),
            strict=True,
        )
    )
    _LOCUS_RE: ClassVar[re.Pattern[str]] = re.compile(r"locus:\s?(.*)$")
    _TYPE_RE: ClassVar[re.Pattern[str]] = re.compile(r"type:\s?(.*)$")
    _EXTRA_RE: ClassVar[re.Pattern[str]] = re.compile(r"Extra genes:\s?(.*)$")

    k: int = Databases.DEFAULT_K
    w: int = Databases.DEFAULT_W

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}.")
        if self.w < 1:
            raise ValueError(f"w must be >= 1, got {self.w}.")

    @staticmethod
    def _validate_meta(raw_meta: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw_meta, dict):
            raise DatabaseError("Database metadata TOML must decode to a table.")
        for key in DatabaseCompiler._REQUIRED_KEYS:
            if key not in raw_meta:
                raise DatabaseError(f"Database metadata is missing required field: {key!r}")
        try:
            int(raw_meta["taxon"])
            float(raw_meta["id_threshold"])
        except (TypeError, ValueError) as exc:
            raise DatabaseError(f"Invalid numeric metadata value: {exc}") from exc
        return raw_meta

    @classmethod
    def _resolve_meta(cls, meta: Mapping[str, Any] | bytes | str | Path | None) -> dict[str, Any]:
        if meta is None:
            return dict(cls._DEFAULT_META)
        if isinstance(meta, Mapping):
            return cls._validate_meta(dict(meta))
        if isinstance(meta, Path):
            if not meta.is_file():
                raise DatabaseError(f"Missing companion TOML metadata file: {meta}")
            meta = meta.read_bytes()
        if isinstance(meta, (bytes, str)):
            try:
                raw = tomllib.loads(meta.decode("utf-8") if isinstance(meta, bytes) else meta)
            except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                raise DatabaseError(f"Failed to parse database TOML metadata: {exc}") from exc
            return cls._validate_meta(raw)
        raise TypeError(f"Unsupported database metadata input: {type(meta).__name__}")

    def __call__(
        self,
        records: AnnotatedSeqs,
        /,
        *,
        meta: Mapping[str, Any] | bytes | str | Path | None = None,
    ) -> Databases:
        r"""Compile `records` (with optional TOML or mapping `meta`) into a 1-database [`Databases`][kaptor.db.Databases]."""
        raw_meta = self._resolve_meta(meta)
        locus_ids: list[bytes] = []
        locus_seq_bytes: list[bytes] = []
        serotypes: list[bytes] = []
        gene_counts: list[int] = []
        interval_parts: list[Intervals] = []
        gene_ids: list[bytes] = []
        cluster_parts: list[Types.BytesArray] = []
        product_parts: list[Types.BytesArray] = []
        pos_parts: list[Types.UInt16Array] = []

        for rec in records:
            notes = [
                n.decode("utf-8", errors="replace")
                for sf in rec.features.filter_by_key(FeatureKey.SOURCE)
                for n in sf.qualifiers.get_all(b"note")
            ]
            if not notes:
                raise DatabaseError(f'Locus record has no "note" qualifiers: {bytes(rec.seq.id)!r}')
            if any(self._EXTRA_RE.search(note) for note in notes):
                continue

            locus_name = next((m.group(1).strip() for n in notes if (m := self._LOCUS_RE.search(n))), None)
            serotype = next((m.group(1).strip() for n in notes if (m := self._TYPE_RE.search(n))), "")
            if not locus_name:
                raise DatabaseError(f'Locus record has no valid "locus:" note qualifier: {bytes(rec.seq.id)!r}')

            cds = rec.features.filter_by_key(FeatureKey.CDS)
            n_cds = len(cds)
            if n_cds == 0:
                continue

            resolved_type = (
                f"unknown ({locus_name})".encode()
                if (not serotype or serotype.lower() == "unknown")
                else serotype.encode("utf-8")
            )
            clusters = cds.qualifier_values(b"gene", default=b"")
            products = cds.qualifier_values(b"product", default=b"")
            gene_ids.extend(
                (
                    f"{locus_name}_{i + 1:02d}_{cls_b.decode('utf-8')}"
                    if (cls_b := bytes(clusters[i]))
                    else f"{locus_name}_{i + 1:02d}"
                ).encode("utf-8")
                for i in range(n_cds)
            )
            locus_ids.append(locus_name.encode("utf-8"))
            locus_seq_bytes.append(bytes(rec.seq.seq).upper())
            serotypes.append(resolved_type)
            gene_counts.append(n_cds)
            interval_parts.append(cds.intervals)
            cluster_parts.append(clusters)
            product_parts.append(products)
            pos_parts.append(np.arange(1, n_cds + 1, dtype=np.uint16))

        if locus_ids:
            locus_seqs = Seqs.from_parts(locus_ids, locus_seq_bytes, uppercase=True)
            serotypes_arr = np.array(serotypes, dtype="S")
            serotypes_arr = serotypes_arr.astype("|S1") if serotypes_arr.dtype.itemsize == 0 else serotypes_arr
            counts_arr = np.array(gene_counts, dtype=np.int32)
            all_intervals = Intervals.concat(interval_parts)
            locus_indices = np.repeat(np.arange(len(locus_ids), dtype=np.int32), counts_arr)
            all_genes = locus_seqs.extract(
                locus_indices, all_intervals.starts, all_intervals.ends, all_intervals.strands, new_ids=gene_ids
            )
            all_translations = all_genes.translate(code=GeneticCode.BACTERIAL, to_stop=True)
            loci = Loci(
                seqs=locus_seqs,
                serotypes=serotypes_arr,
                seeds=MinimizerSeeder(k=self.k, w=self.w, canonical=True, hasher=NtHash2.DNA)(locus_seqs),
                gene_intervals=all_intervals,
                genes=all_genes,
                translations=all_translations,
                ref_prot_lengths=np.maximum(all_translations.lengths, 1).astype(np.float32),
                gene_positions=np.concatenate(pos_parts),
                gene_clusters=np.concatenate(cluster_parts),
                gene_products=np.concatenate(product_parts),
                offsets=RaggedBatch.lengths_to_offsets(counts_arr),
                lengths=counts_arr,
            )
        else:
            loci = Loci.empty()

        s1 = Databases._scalar_bytes
        return Databases(
            keywords=s1(str(raw_meta["keyword"])),
            names=s1(str(raw_meta["name"])),
            genbanks=s1(str(raw_meta["genbank"])),
            organisms=s1(str(raw_meta["organism"])),
            taxa=np.array([int(raw_meta["taxon"])], dtype=np.uint32),
            antigens=s1(str(raw_meta["antigen"])),
            pathways=s1(str(raw_meta["pathway"])),
            versions=s1(str(raw_meta["version"])),
            id_thresholds=np.array([float(raw_meta["id_threshold"])], dtype=np.float32),
            owners=s1(str(raw_meta["owner"])),
            repos=s1(str(raw_meta["repo"])),
            branches=s1(str(raw_meta["branch"])),
            dois=s1(json.dumps(raw_meta["doi"])),
            contacts=s1(json.dumps(raw_meta["contact"])),
            loci=loci,
            offsets=np.zeros(1, dtype=np.int32),
            lengths=np.array([len(loci)], dtype=np.int32),
            schema_meta=np.array([Databases.SCHEMA_VERSION, self.k, self.w], dtype=np.int32),
        )

    @classmethod
    def from_genbank(
        cls,
        gbk_path: str | Path,
        toml_path: str | Path | None = None,
        *,
        k: int = Databases.DEFAULT_K,
        w: int = Databases.DEFAULT_W,
    ) -> Databases:
        r"""Compile a local `.gbk` file and companion `.toml` metadata file into a 1-database batch."""
        gbk = Path(gbk_path)
        if not gbk.is_file():
            raise FileNotFoundError(gbk)
        raw_meta = cls._resolve_meta(gbk.with_suffix(".toml") if toml_path is None else Path(toml_path))
        return cls(k=k, w=w)(GenBankReader.parse_bytes(gbk.read_bytes(), uppercase=True), meta=raw_meta)


@final
class DatabaseManager:
    r"""Static controller managing curated and custom schemes inside a single `~/.kaptor/databases.bacz` store."""

    KNOWN: ClassVar[dict[str, tuple[str, str, str]]] = {
        "kpsc_k": ("klebgenomics", "KpSC_surface_antigen_loci", "Klebsiella_pneumoniae_Species_Complex_K"),
        "kpsc_o": ("klebgenomics", "KpSC_surface_antigen_loci", "Klebsiella_pneumoniae_Species_Complex_O"),
        "kosc_k": ("klebgenomics", "KoSC-surface-antigen-loci", "Klebsiella_oxytoca_Species_Complex_K_locus_database"),
        "kosc_o": ("klebgenomics", "KoSC-surface-antigen-loci", "Klebsiella_oxytoca_Species_Complex_O_locus_database"),
        "ab_k": ("johannajkenyon", "Abaumannii_surface_polysaccharide_loci", "Acinetobacter_baumannii_K"),
        "ab_o": ("johannajkenyon", "Abaumannii_surface_polysaccharide_loci", "Acinetobacter_baumannii_OC"),
        "ecoli_kps": ("rgladstone", "EC-K-typing", "EC-K-typing_group2and3"),
    }
    RAW_GITHUB_URL: ClassVar[str] = "https://raw.githubusercontent.com"
    _VER_RE: ClassVar[re.Pattern[str]] = re.compile(r"\d+")
    _STR_META_COLS: ClassVar[tuple[tuple[str, str], ...]] = tuple(
        (k, f"{k}s" if k != "branch" else "branches")
        for k in ("keyword", "name", "organism", "antigen", "pathway", "version", "owner", "repo", "branch", "genbank")
    )

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        r"""Reject instantiation of this static namespace class."""
        raise TypeError("DatabaseManager is a static namespace and cannot be instantiated.")

    @classmethod
    def default_path(cls, store_path: str | Path | None = None) -> Path:
        r"""Resolve the single `.bacz` database archive path (`$KAPTOR_DB`, `$KAPTOR_DB_DIR/databases.bacz`, or `~/.kaptor/databases.bacz`)."""
        if store_path is not None:
            return Path(store_path)
        if env_db := os.environ.get("KAPTOR_DB"):
            return Path(env_db)
        base_dir = Path(os.environ.get("KAPTOR_DB_DIR", Path.home() / ".kaptor"))
        return base_dir / "databases.bacz"

    @classmethod
    def known(cls) -> list[str]:
        r"""Return all officially registered Kaptive database keywords."""
        return list(cls.KNOWN.keys())

    @classmethod
    def _parse_version(cls, ver: str | bytes) -> tuple[int, ...]:
        text = ver.decode("utf-8", errors="replace") if isinstance(ver, bytes) else str(ver)
        return tuple(int(m) for m in cls._VER_RE.findall(text))

    @classmethod
    def installed(cls, *, store_path: str | Path | None = None) -> list[str]:
        r"""Return installed database keywords via columnar metadata read without decompressing sequences."""
        path = cls.default_path(store_path)
        if not path.is_file():
            return []
        with BatchStore.open(path, Databases) as store:
            kw_col = store.read_column("keywords")
        return [bytes(k).decode("utf-8") for k in kw_col.tolist()]

    @classmethod
    def metadata_table(cls, *, store_path: str | Path | None = None) -> list[dict[str, Any]]:
        r"""Read metadata summaries for every database stored in `databases.bacz` without loading sequences."""
        path = cls.default_path(store_path)
        if not path.is_file():
            return []
        req = (*(c for _, c in cls._STR_META_COLS), "taxa", "id_thresholds", "lengths", "dois", "contacts")
        with BatchStore.open(path, Databases) as store:
            cols = {name: store.read_column(name) for name in req}
        return [
            {
                **{k: bytes(cols[c][i]).decode("utf-8") for k, c in cls._STR_META_COLS},
                "taxon": int(cols["taxa"][i]),
                "id_threshold": float(cols["id_thresholds"][i]),
                "n_loci": int(cols["lengths"][i]),
                "doi": json.loads(bytes(cols["dois"][i]).decode("utf-8") or "[]"),
                "contact": json.loads(bytes(cols["contacts"][i]).decode("utf-8") or "{}"),
            }
            for i in range(len(cols["keywords"]))
        ]

    @staticmethod
    def _installed_status_row(row: dict[str, Any]) -> dict[str, Any]:
        return {
            **row,
            "installed": True,
            "status": "installed",
            "source": f"{row['owner']}/{row['repo']}@{row['branch']}",
        }

    @classmethod
    def status_table(
        cls,
        *,
        store_path: str | Path | None = None,
        installed_only: bool = False,
        available_only: bool = False,
    ) -> list[dict[str, Any]]:
        r"""Return a unified status table merging installed metadata columns with registered official schemes."""
        installed_rows = cls.metadata_table(store_path=store_path)
        by_kw = {row["keyword"]: row for row in installed_rows}
        rows: list[dict[str, Any]] = []
        for kwd, (owner, repo, db_name) in cls.KNOWN.items():
            if kwd in by_kw:
                if not available_only:
                    rows.append(cls._installed_status_row(by_kw[kwd]))
            elif not installed_only:
                base = dict.fromkeys(("organism", "antigen", "pathway", "version"), "")
                rows.append(
                    {
                        **base,
                        "keyword": kwd,
                        "name": db_name,
                        "taxon": 0,
                        "id_threshold": 0.0,
                        "n_loci": 0,
                        "owner": owner,
                        "repo": repo,
                        "branch": "main",
                        "genbank": f"{db_name}.gbk",
                        "doi": [],
                        "contact": {},
                        "installed": False,
                        "status": "available",
                        "source": f"{owner}/{repo}@main",
                    }
                )
        if not available_only:
            rows.extend(cls._installed_status_row(r) for r in installed_rows if r["keyword"] not in cls.KNOWN)
        return rows

    @classmethod
    def _save_store(cls, dbs: Databases, *, store_path: str | Path | None = None) -> Path:
        path = cls.default_path(store_path)
        if len(dbs) == 0:
            if path.is_file():
                path.unlink()
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        with BatchStore.from_batch(path, dbs, row_group_size=1, compress=True):
            pass
        return path

    @classmethod
    def _upsert_store(cls, incoming: Databases, *, store_path: str | Path | None = None) -> Databases:
        path = cls.default_path(store_path)
        if len(incoming) == 0:
            return cls.load(store_path=path) if path.is_file() else Databases.empty()
        merged = cls.load(store_path=path).upsert(incoming) if path.is_file() else incoming
        cls._save_store(merged, store_path=path)
        return merged

    @classmethod
    def _fetch_remote_pair(
        cls,
        client: Client,
        owner: str,
        repo: str,
        db_name: str,
        *,
        branch: str = "main",
        local_versions: dict[str, str] | None = None,
        force: bool = False,
    ) -> tuple[AnnotatedSeqs, dict[str, Any]] | None:
        base = f"{owner}/{repo}/{branch}"
        raw_meta = DatabaseCompiler._resolve_meta(client.get_bytes(f"{base}/{db_name}.toml"))
        kwd = str(raw_meta["keyword"])
        if not force and local_versions and (cur_ver := local_versions.get(kwd)) is not None:
            if cls._parse_version(cur_ver) >= cls._parse_version(str(raw_meta["version"])):
                return None
        records = GenBankReader.parse_bytes(client.get_bytes(f"{base}/{db_name}.gbk"), uppercase=True)
        return records, raw_meta

    @classmethod
    def _fetch_and_upsert(
        cls,
        specs: Sequence[tuple[str, str, str, str]],
        *,
        local_versions: dict[str, str],
        store_path: str | Path | None = None,
        force: bool = False,
        client: Client | None = None,
    ) -> Databases:
        compiler = DatabaseCompiler()
        owned = client is None
        http = Client(cls.RAW_GITHUB_URL) if client is None else client
        try:
            fetched = http.map_concurrent(
                lambda s: cls._fetch_remote_pair(
                    http, s[0], s[1], s[2], branch=s[3], local_versions=local_versions, force=force
                ),
                specs,
            )
        finally:
            if owned:
                http.close()
        compiled = [compiler(pair[0], meta=pair[1]) for pair in fetched if pair is not None]
        if not compiled:
            return Databases.empty()
        merged = compiled[0] if len(compiled) == 1 else Databases.concat(compiled)
        cls._upsert_store(merged, store_path=store_path)
        return merged

    @classmethod
    def install(
        cls,
        keywords: str | Sequence[str] = "all",
        *,
        store_path: str | Path | None = None,
        force: bool = False,
        client: Client | None = None,
    ) -> Databases:
        r"""Download, compile, and atomically upsert official database keyword(s) into `databases.bacz`."""
        targets = [keywords] if isinstance(keywords, str) else list(keywords)
        unknown = [k for k in targets if k != "all" and k not in cls.KNOWN]
        if unknown:
            raise DatabaseError(f"Unknown database keyword(s): {unknown}. Choose from {cls.known()}.")
        return cls.add_specs(targets, store_path=store_path, force=force, client=client)

    @classmethod
    def add(
        cls,
        owner: str,
        repo: str,
        db_name: str,
        *,
        branch: str = "main",
        store_path: str | Path | None = None,
        force: bool = False,
        client: Client | None = None,
    ) -> Databases:
        r"""Download and upsert a custom GitHub-hosted Kaptive database into `databases.bacz`."""
        return cls.add_specs(f"{owner}/{repo}/{db_name}@{branch}", store_path=store_path, force=force, client=client)

    @classmethod
    def add_local(
        cls,
        gbk_paths: str | Path | Sequence[str | Path],
        *,
        store_path: str | Path | None = None,
    ) -> Databases:
        r"""Compile one or more local `.gbk` + `.toml` database pairs and upsert them into `databases.bacz`."""
        paths = [Path(gbk_paths)] if isinstance(gbk_paths, (str, Path)) else [Path(p) for p in gbk_paths]
        return Databases.empty() if not paths else cls.add_specs(paths, store_path=store_path)

    @classmethod
    def update(
        cls,
        keywords: str | Sequence[str] = "all",
        *,
        store_path: str | Path | None = None,
        force: bool = False,
        client: Client | None = None,
    ) -> Databases:
        r"""Check installed databases against upstream TOML versions and upsert any updates."""
        meta_rows = {row["keyword"]: row for row in cls.metadata_table(store_path=store_path)}
        if not meta_rows:
            return Databases.empty()
        targets = (
            list(meta_rows.keys())
            if keywords == "all"
            else ([keywords] if isinstance(keywords, str) else list(keywords))
        )
        if missing := [k for k in targets if k not in meta_rows]:
            raise DatabaseError(f"Database(s) not installed: {missing}")
        local_vers = {k: row["version"] for k, row in meta_rows.items()}
        specs = [
            (
                meta_rows[k]["owner"],
                meta_rows[k]["repo"],
                Path(meta_rows[k]["genbank"]).with_suffix("").name,
                meta_rows[k]["branch"],
            )
            for k in targets
        ]
        return cls._fetch_and_upsert(
            specs, local_versions=local_vers, store_path=store_path, force=force, client=client
        )

    @classmethod
    def add_specs(
        cls,
        specs: str | Path | Sequence[str | Path] = ("all",),
        *,
        branch: str = "main",
        store_path: str | Path | None = None,
        force: bool = False,
        client: Client | None = None,
    ) -> Databases:
        r"""Add/install official keywords (`all`), local `.gbk`/`.bacz` files, or `owner/repo/db[@branch]` specs."""
        raw = [specs] if isinstance(specs, (str, Path)) else list(specs)
        if not raw:
            raw = ["all"]
        remote_specs: list[tuple[str, str, str, str]] = []
        local_batches: list[Databases] = []
        for item in raw:
            text = str(item)
            if text == "all":
                remote_specs.extend((*cls.KNOWN[k], "main") for k in cls.known())
            elif text in cls.KNOWN:
                remote_specs.append((*cls.KNOWN[text], "main"))
            elif (p := Path(item)).is_file():
                if p.suffix == ".bacz":
                    local_batches.append(cls.load(store_path=p))
                elif p.suffix in (".gbk", ".gb", ".gbff"):
                    local_batches.append(DatabaseCompiler.from_genbank(p))
                else:
                    raise DatabaseError(f"Unsupported database file format: {p}")
            else:
                body, spec_branch = text.rsplit("@", 1) if "@" in text else (text, branch)
                parts = body.split("/")
                if len(parts) != 3 or not all(parts):
                    raise DatabaseError(
                        f"Unknown database spec {text!r}. Expected a keyword ({cls.known()}), "
                        "a `.gbk`/`.bacz` file, or `owner/repo/db_name[@branch]`."
                    )
                remote_specs.append((parts[0], parts[1], parts[2], spec_branch))

        out_parts: list[Databases] = []
        if remote_specs:
            local_vers = {row["keyword"]: row["version"] for row in cls.metadata_table(store_path=store_path)}
            rem_added = cls._fetch_and_upsert(
                list(dict.fromkeys(remote_specs)),
                local_versions=local_vers,
                store_path=store_path,
                force=force,
                client=client,
            )
            if len(rem_added) > 0:
                out_parts.append(rem_added)
        if local_batches:
            loc_merged = local_batches[0]
            for b in local_batches[1:]:
                loc_merged = loc_merged.upsert(b)
            cls._upsert_store(loc_merged, store_path=store_path)
            out_parts.append(loc_merged)
        if not out_parts:
            return Databases.empty()
        res = out_parts[0]
        for part in out_parts[1:]:
            res = res.upsert(part)
        return res

    @classmethod
    def remove(
        cls,
        keywords: str | Sequence[str] = (),
        *,
        all_dbs: bool = False,
        store_path: str | Path | None = None,
    ) -> Databases:
        r"""Remove one or more installed database keywords (or reset the entire store when `all_dbs=True`)."""
        path = cls.default_path(store_path)
        key_list = [keywords] if isinstance(keywords, str) else list(keywords)
        if all_dbs or "all" in key_list:
            cls.reset(store_path=path)
            return Databases.empty()
        if not key_list:
            raise DatabaseError("Specify at least one database keyword to remove, or pass `all_dbs=True`.")
        if not path.is_file():
            raise DatabaseError(f"No database archive found at {path}")
        current = cls.load(store_path=path)
        remaining = current.drop([k.encode("utf-8") for k in key_list], missing_ok=False)
        cls._save_store(remaining, store_path=path)
        return remaining

    @classmethod
    def reset(cls, *, store_path: str | Path | None = None) -> None:
        r"""Delete the local `databases.bacz` archive if present."""
        path = cls.default_path(store_path)
        if path.is_file():
            path.unlink()

    @classmethod
    def load(
        cls,
        keywords: str | Sequence[str] | None = None,
        *,
        store_path: str | Path | None = None,
    ) -> Databases:
        r"""Load all or selected database Row Groups directly from `databases.bacz`."""
        path = cls.default_path(store_path)
        if not path.is_file():
            raise DatabaseError(f"No database archive found at {path}. Install databases with `kaptor db install`.")
        with BatchStore.open(path, Databases) as store:
            if keywords is None or keywords == "all":
                dbs = store.to_batch()
            else:
                sel = [keywords.encode("utf-8")] if isinstance(keywords, str) else [k.encode("utf-8") for k in keywords]
                if b"all" in sel:
                    dbs = store.to_batch()
                else:
                    dbs = store[sel]
        if dbs.schema_version != Databases.SCHEMA_VERSION:
            raise StaleDatabaseError(
                f"Database archive {path} uses schema v{dbs.schema_version} (expected v{Databases.SCHEMA_VERSION})."
            )
        return dbs

    @classmethod
    def resolve(
        cls,
        specs: str | Path | Sequence[str | Path] | Databases | None = None,
        *,
        store_path: str | Path | None = None,
    ) -> Databases:
        r"""Resolve keywords, `.bacz` archives, `.gbk` sources, or `Databases` into one batch."""
        if isinstance(specs, Databases):
            return specs
        if specs is None:
            return cls.load(store_path=store_path)
        raw_list = [specs] if isinstance(specs, (str, Path)) else list(specs)
        if not raw_list:
            return cls.load(store_path=store_path)

        batches: list[Databases] = []
        store_keys: list[str] = []
        for item in raw_list:
            text = str(item)
            if text == "all":
                return cls.load(store_path=store_path)
            p = Path(item)
            if p.is_file():
                if store_keys:
                    batches.append(cls.load(store_keys, store_path=store_path))
                    store_keys.clear()
                if p.suffix == ".bacz":
                    batches.append(cls.load(store_path=p))
                elif p.suffix in (".gbk", ".gb", ".gbff"):
                    batches.append(DatabaseCompiler.from_genbank(p))
                else:
                    raise DatabaseError(f"Unsupported database file format: {p}")
            else:
                store_keys.append(text)
        if store_keys:
            batches.append(cls.load(store_keys, store_path=store_path))
        return batches[0] if len(batches) == 1 else Databases.concat(batches)
