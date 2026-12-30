r"""Columnar reference database models ([`Locus`][kaptor.db.models.Locus], [`Loci`][kaptor.db.models.Loci], [`Database`][kaptor.db.models.Database], and [`Databases`][kaptor.db.models.Databases])."""

from collections.abc import Sequence
from dataclasses import field
from typing import Any, ClassVar

import numpy as np
from baclib.hashing import BloomFilter, KeyedBase
from baclib.interval import Intervals
from baclib.seq.annotated import AnnotatedSeqs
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
    r"""Zero-copy cursor over one reference locus and its expected CDS annotations in [`Loci`][kaptor.db.models.Loci]."""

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
                serotypes=np.array([bytes(serotype)], dtype="S"),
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
    r"""Zero-copy cursor over one curated reference database inside [`Databases`][kaptor.db.models.Databases]."""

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
        self._bind_batch(
            Databases(
                keywords=np.array([bytes(keyword)], dtype="S"),
                names=np.array([bytes(name)], dtype="S"),
                genbanks=np.array([bytes(genbank)], dtype="S"),
                organisms=np.array([bytes(organism)], dtype="S"),
                taxa=np.array([int(taxon)], dtype=np.uint32),
                antigens=np.array([bytes(antigen)], dtype="S"),
                pathways=np.array([bytes(pathway)], dtype="S"),
                versions=np.array([bytes(version)], dtype="S"),
                id_thresholds=np.array([float(id_threshold)], dtype=np.float32),
                owners=np.array([bytes(owner)], dtype="S"),
                repos=np.array([bytes(repo)], dtype="S"),
                branches=np.array([bytes(branch)], dtype="S"),
                dois=np.array([bytes(doi)], dtype="S"),
                contacts=np.array([bytes(contact)], dtype="S"),
                loci=loc,
                offsets=np.zeros(1, dtype=np.int32),
                lengths=np.array([len(loc)], dtype=np.int32),
            ),
            0,
        )

    @property
    def loci(self) -> Loci:
        r"""Zero-copy [`Loci`][kaptor.db.models.Loci] slice owned by this database."""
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
        from kaptor.db.manager import DatabaseManager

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
        r"""Active [`Loci`][kaptor.db.models.Loci] slice respecting `self.active_bounds`."""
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
