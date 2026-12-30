r"""Reference database compiler ([`DatabaseCompiler`][kaptor.db.compiler.DatabaseCompiler]) turning annotated GenBank and TOML definitions into [`Databases`][kaptor.db.models.Databases]."""

import json
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from baclib.interval import Intervals
from baclib.io.genbank import GenBankReader
from baclib.pipeline import Tool
from baclib.seq.alphabet import GeneticCode
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import MinimizerSeeder
from baclib.seq.models import FeatureKey, Seqs
from baclib.struct import RaggedBatch
from baclib.types import Types

from kaptor.db.models import DatabaseError, Databases, Loci


class DatabaseCompiler(Tool[AnnotatedSeqs, Databases]):
    r"""Compile annotated locus records into a single-database [`Databases`][kaptor.db.models.Databases] batch.

    Extracts primary [Kaptive](https://github.com/klebgenomics/Kaptive) locus records from
    `AnnotatedSeqs`, skips `Extra genes:` cassettes, translates CDS features under
    [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/)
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
        r"""Compile `records` (with optional TOML or mapping `meta`) into a 1-database [`Databases`][kaptor.db.models.Databases]."""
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

        return Databases(
            keywords=np.array([str(raw_meta["keyword"]).encode("utf-8")], dtype="S"),
            names=np.array([str(raw_meta["name"]).encode("utf-8")], dtype="S"),
            genbanks=np.array([str(raw_meta["genbank"]).encode("utf-8")], dtype="S"),
            organisms=np.array([str(raw_meta["organism"]).encode("utf-8")], dtype="S"),
            taxa=np.array([int(raw_meta["taxon"])], dtype=np.uint32),
            antigens=np.array([str(raw_meta["antigen"]).encode("utf-8")], dtype="S"),
            pathways=np.array([str(raw_meta["pathway"]).encode("utf-8")], dtype="S"),
            versions=np.array([str(raw_meta["version"]).encode("utf-8")], dtype="S"),
            id_thresholds=np.array([float(raw_meta["id_threshold"])], dtype=np.float32),
            owners=np.array([str(raw_meta["owner"]).encode("utf-8")], dtype="S"),
            repos=np.array([str(raw_meta["repo"]).encode("utf-8")], dtype="S"),
            branches=np.array([str(raw_meta["branch"]).encode("utf-8")], dtype="S"),
            dois=np.array([json.dumps(raw_meta["doi"]).encode("utf-8")], dtype="S"),
            contacts=np.array([json.dumps(raw_meta["contact"]).encode("utf-8")], dtype="S"),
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
