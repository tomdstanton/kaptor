r"""Reference database store manager ([`DatabaseManager`][kaptor.db.manager.DatabaseManager]) managing `~/.kaptor/databases.bacz`, header schema checks, metadata salvage, and stale-store recovery."""

import json
import os
import re
import threading
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Never, final

import numpy as np
from baclib.client.base import Client
from baclib.io.codec import BaczCodec
from baclib.io.genbank import GenBankReader
from baclib.io.store import BatchStore
from baclib.seq.annotated import AnnotatedSeqs

from kaptor.db.compiler import DatabaseCompiler
from kaptor.db.models import DatabaseError, Databases, StaleDatabaseError
from kaptor.events import StepEvent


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
    _EXPECTED_SCHEMA: ClassVar[list[tuple[str, np.dtype[Any], tuple[int, ...]]] | None] = None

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
    def _expected_schema(cls) -> list[tuple[str, np.dtype[Any], tuple[int, ...]]]:
        if cls._EXPECTED_SCHEMA is None:
            cls._EXPECTED_SCHEMA = BaczCodec.build_batch_schema(Databases, Databases.empty())
        return cls._EXPECTED_SCHEMA

    @classmethod
    def _open_raw_store(cls, path: Path) -> BatchStore[Any]:
        try:
            return BatchStore.open(path)
        except (ValueError, TypeError, KeyError, OSError, LookupError, ImportError, AttributeError, BufferError) as exc:
            raise StaleDatabaseError(
                f"Database archive {path} is unreadable or uses an incompatible schema ({exc}). "
                "Run 'kaptor db add --force' or 'kaptor db reset'."
            ) from exc

    @classmethod
    def _header_stale_reason(cls, store: BatchStore[Any], path: Path, *, managed: bool = True) -> str | None:
        if store.batch_type is not Databases:
            return f"Database archive {path} stores {store.batch_type.__name__}, expected Databases."
        meta = store._shared_vals.get("schema_meta")
        if not isinstance(meta, np.ndarray) or len(meta) < 3:
            return f"Database archive {path} is missing schema metadata."
        ver, k, w = int(meta[0]), int(meta[1]), int(meta[2])
        if ver != Databases.SCHEMA_VERSION:
            return f"Database archive {path} uses schema v{ver} (expected v{Databases.SCHEMA_VERSION})."
        if k < 1 or w < 1:
            return f"Database archive {path} has invalid seed parameters (k={k}, w={w})."
        if managed and (k != Databases.DEFAULT_K or w != Databases.DEFAULT_W):
            return (
                f"Database archive {path} uses seed parameters (k={k}, w={w}), "
                f"expected (k={Databases.DEFAULT_K}, w={Databases.DEFAULT_W})."
            )
        if store._schema != cls._expected_schema():
            return f"Database archive {path} column layout is incompatible with the current kaptor schema."
        return None

    @classmethod
    def installed(cls, *, store_path: str | Path | None = None) -> list[str]:
        r"""Return installed database keywords via columnar metadata read without decompressing sequences."""
        path = cls.default_path(store_path)
        if not path.is_file():
            return []
        with cls._open_raw_store(path) as store:
            try:
                kw_col = store.read_column("keywords")
            except (KeyError, ValueError, TypeError, OSError) as exc:
                raise StaleDatabaseError(
                    f"Database archive {path} has unreadable keyword column ({exc}). "
                    "Run 'kaptor db add --force' or 'kaptor db reset'."
                ) from exc
        return [bytes(k).decode("utf-8") for k in kw_col.tolist()]

    @classmethod
    def _read_metadata(cls, *, store_path: str | Path | None = None) -> tuple[list[dict[str, Any]], str | None]:
        path = cls.default_path(store_path)
        if not path.is_file():
            return [], None
        req = (*(c for _, c in cls._STR_META_COLS), "taxa", "id_thresholds", "lengths", "dois", "contacts")
        with cls._open_raw_store(path) as store:
            stale_reason = cls._header_stale_reason(store, path, managed=True)
            try:
                cols = {name: store.read_column(name) for name in req}
                rows = [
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
            except (KeyError, ValueError, TypeError, OSError, json.JSONDecodeError) as exc:
                raise StaleDatabaseError(
                    f"Database archive {path} has unreadable metadata columns ({exc}). "
                    "Run 'kaptor db add --force' or 'kaptor db reset'."
                ) from exc
        return rows, stale_reason

    @classmethod
    def metadata_table(cls, *, store_path: str | Path | None = None) -> list[dict[str, Any]]:
        r"""Read metadata summaries for every database stored in `databases.bacz` without loading sequences."""
        return cls._read_metadata(store_path=store_path)[0]

    @staticmethod
    def _installed_status_row(row: dict[str, Any], *, stale: bool = False) -> dict[str, Any]:
        return {
            **row,
            "installed": True,
            "status": "stale" if stale else "installed",
            "source": f"{row['owner']}/{row['repo']}@{row['branch']}",
        }

    @classmethod
    def status_table(
        cls, *, store_path: str | Path | None = None, installed_only: bool = False, available_only: bool = False
    ) -> list[dict[str, Any]]:
        r"""Return a unified status table merging installed metadata columns with registered official schemes."""
        installed_rows, stale_reason = cls._read_metadata(store_path=store_path)
        is_stale = stale_reason is not None
        by_kw = {row["keyword"]: row for row in installed_rows}
        rows: list[dict[str, Any]] = []
        for kwd, (owner, repo, db_name) in cls.KNOWN.items():
            if kwd in by_kw:
                if not available_only:
                    rows.append(cls._installed_status_row(by_kw[kwd], stale=is_stale))
            elif not installed_only:
                rows.append(
                    {
                        **dict.fromkeys(("organism", "antigen", "pathway", "version"), ""),
                        **{"keyword": kwd, "name": db_name, "taxon": 0, "id_threshold": 0.0, "n_loci": 0},
                        **{"owner": owner, "repo": repo, "branch": "main", "genbank": f"{db_name}.gbk"},
                        **{"doi": [], "contact": {}, "installed": False, "status": "available"},
                        "source": f"{owner}/{repo}@main",
                    }
                )
        if not available_only:
            rows.extend(
                cls._installed_status_row(r, stale=is_stale) for r in installed_rows if r["keyword"] not in cls.KNOWN
            )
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
    def _remote_spec_for_row(cls, row: dict[str, Any]) -> tuple[str, str, str, str] | None:
        if row["owner"] and row["repo"]:
            stem = Path(row["genbank"]).with_suffix("").name or row["name"]
            return (row["owner"], row["repo"], stem, row["branch"] or "main")
        if (known := cls.KNOWN.get(row["keyword"])) is not None:
            return (*known, "main")
        return None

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
    def _fetch_compiled(
        cls,
        specs: Sequence[tuple[str, str, str, str]],
        *,
        local_versions: dict[str, str],
        force: bool = False,
        client: Client | None = None,
        bar: Any = None,
    ) -> Databases:
        compiler = DatabaseCompiler()
        owned = client is None
        http = Client(cls.RAW_GITHUB_URL) if client is None else client
        lock = threading.Lock()
        scope = StepEvent.progress("databases", total=len(specs), unit="db") if bar is None else StepEvent._NOOP

        def _fetch_one(s: tuple[str, str, str, str], active_bar: Any) -> tuple[AnnotatedSeqs, dict[str, Any]] | None:
            try:
                return cls._fetch_remote_pair(
                    http, s[0], s[1], s[2], branch=s[3], local_versions=local_versions, force=force
                )
            finally:
                if active_bar.enabled:
                    with lock:
                        active_bar.update(advance=1)

        try:
            with scope as owned_bar:
                active_bar = owned_bar if bar is None else bar
                fetched = http.map_concurrent(lambda s: _fetch_one(s, active_bar), specs)
        finally:
            if owned:
                http.close()
        compiled = [compiler(pair[0], meta=pair[1]) for pair in fetched if pair is not None]
        if not compiled:
            return Databases.empty()
        return compiled[0] if len(compiled) == 1 else Databases.concat(compiled)

    @classmethod
    def _fetch_and_upsert(
        cls,
        specs: Sequence[tuple[str, str, str, str]],
        *,
        local_versions: dict[str, str],
        store_path: str | Path | None = None,
        force: bool = False,
        client: Client | None = None,
        bar: Any = None,
        replace_store: bool = False,
    ) -> Databases:
        merged = cls._fetch_compiled(specs, local_versions=local_versions, force=force, client=client, bar=bar)
        if len(merged) == 0:
            return merged
        if replace_store:
            cls._save_store(merged, store_path=store_path)
        else:
            cls._upsert_store(merged, store_path=store_path)
        return merged

    @classmethod
    def update(
        cls,
        keywords: str | Sequence[str] = "all",
        *,
        store_path: str | Path | None = None,
        force: bool = False,
        client: Client | None = None,
    ) -> Databases:
        r"""Check installed databases against upstream TOML versions (or stale schema) and upsert updates."""
        rows, stale_reason = cls._read_metadata(store_path=store_path)
        meta_rows = {row["keyword"]: row for row in rows}
        if not meta_rows:
            if stale_reason is not None:
                raise StaleDatabaseError(stale_reason)
            return Databases.empty()
        targets = (
            list(meta_rows.keys())
            if keywords == "all"
            else ([keywords] if isinstance(keywords, str) else list(keywords))
        )
        if missing := [k for k in targets if k not in meta_rows]:
            raise DatabaseError(f"Database(s) not installed: {missing}")
        is_stale = stale_reason is not None
        active_keys = list(meta_rows.keys()) if is_stale else targets
        specs: list[tuple[str, str, str, str]] = []
        for k in active_keys:
            spec = cls._remote_spec_for_row(meta_rows[k])
            if spec is None:
                if is_stale:
                    raise StaleDatabaseError(
                        f"Cached database {k!r} uses an outdated schema and has no remote GitHub source to rebuild "
                        "automatically. Re-add its local '.gbk' file with 'kaptor db add <file.gbk> --force' or run "
                        "'kaptor db reset'."
                    )
                raise DatabaseError(f"Database {k!r} has no remote GitHub source to update.")
            specs.append(spec)
        local_vers = {} if is_stale else {k: row["version"] for k, row in meta_rows.items()}
        return cls._fetch_and_upsert(
            specs,
            local_versions=local_vers,
            store_path=store_path,
            force=force or is_stale,
            client=client,
            replace_store=is_stale,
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
        r"""Add official keywords (`all`), local `.gbk`/`.bacz` files, or `owner/repo/db[@branch]` specs."""
        raw = [specs] if isinstance(specs, (str, Path)) else list(specs)
        if not raw:
            raw = ["all"]
        remote_specs: list[tuple[str, str, str, str]] = []
        local_paths: list[Path] = []
        for item in raw:
            text = str(item)
            if text == "all":
                remote_specs.extend((*cls.KNOWN[k], "main") for k in cls.known())
            elif text in cls.KNOWN:
                remote_specs.append((*cls.KNOWN[text], "main"))
            elif (p := Path(item)).is_file():
                if p.suffix not in (".bacz", ".gbk", ".gb", ".gbff"):
                    raise DatabaseError(f"Unsupported database file format: {p}")
                local_paths.append(p)
            else:
                body, spec_branch = text.rsplit("@", 1) if "@" in text else (text, branch)
                parts = body.split("/")
                if len(parts) != 3 or not all(parts):
                    raise DatabaseError(
                        f"Unknown database spec {text!r}. Expected a keyword ({cls.known()}), "
                        "a `.gbk`/`.bacz` file, or `owner/repo/db_name[@branch]`."
                    )
                remote_specs.append((parts[0], parts[1], parts[2], spec_branch))

        try:
            existing_rows, stale_reason = cls._read_metadata(store_path=store_path)
        except StaleDatabaseError:
            if not force:
                raise
            existing_rows, stale_reason = [], "corrupt"
        is_stale = stale_reason is not None

        unique_remote = list(dict.fromkeys(remote_specs))
        out_parts: list[Databases] = []
        local_batches: list[Databases] = []
        with StepEvent.progress("databases", total=len(unique_remote) + len(local_paths), unit="db") as bar:
            for p in local_paths:
                local_batches.append(
                    cls.load(store_path=p, managed=False) if p.suffix == ".bacz" else DatabaseCompiler.from_genbank(p)
                )
                if bar.enabled:
                    bar.update(advance=1)
            if is_stale and existing_rows:
                covered_local = {bytes(k).decode("utf-8") for b in local_batches for k in b.keywords.tolist()}
                seen_remote = {(s[0], s[1], s[2]) for s in unique_remote}
                before_n = len(unique_remote)
                for row in existing_rows:
                    if row["keyword"] in covered_local:
                        continue
                    rem_spec = cls._remote_spec_for_row(row)
                    if rem_spec is None:
                        if not force:
                            raise StaleDatabaseError(
                                f"Cached database {row['keyword']!r} uses an outdated schema and has no remote GitHub "
                                "source. Re-add its local '.gbk' file or pass '--force' to overwrite."
                            )
                    elif (rem_spec[0], rem_spec[1], rem_spec[2]) not in seen_remote:
                        unique_remote.append(rem_spec)
                        seen_remote.add((rem_spec[0], rem_spec[1], rem_spec[2]))
                if bar.enabled and len(unique_remote) > before_n:
                    bar.update(total=len(unique_remote) + len(local_paths))
            if unique_remote:
                local_vers = {} if is_stale else {row["keyword"]: row["version"] for row in existing_rows}
                rem_added = cls._fetch_compiled(
                    unique_remote, local_versions=local_vers, force=force or is_stale, client=client, bar=bar
                )
                if len(rem_added) > 0:
                    out_parts.append(rem_added)
        if local_batches:
            loc_merged = local_batches[0]
            for b in local_batches[1:]:
                loc_merged = loc_merged.upsert(b)
            out_parts.append(loc_merged)
        if not out_parts:
            return Databases.empty()
        res = out_parts[0]
        for part in out_parts[1:]:
            res = res.upsert(part)
        if is_stale:
            cls._save_store(res, store_path=store_path)
        else:
            cls._upsert_store(res, store_path=store_path)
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
        managed: bool = True,
    ) -> Databases:
        r"""Load all or selected database Row Groups directly from `databases.bacz`."""
        path = cls.default_path(store_path)
        if not path.is_file():
            raise DatabaseError(f"No database archive found at {path}. Install databases with `kaptor db add`.")
        with cls._open_raw_store(path) as store:
            if (reason := cls._header_stale_reason(store, path, managed=managed)) is not None:
                raise StaleDatabaseError(reason)
            if keywords is None or keywords == "all":
                sel: list[bytes] | None = None
            else:
                sel = [keywords.encode("utf-8")] if isinstance(keywords, str) else [k.encode("utf-8") for k in keywords]
                if b"all" in sel:
                    sel = None
            if sel is not None:
                for key_b in sel:
                    if key_b not in store:
                        raise KeyError(key_b)
            try:
                dbs: Databases = store.to_batch() if sel is None else store[sel]
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise StaleDatabaseError(
                    f"Database archive {path} failed to load ({exc}). Run 'kaptor db update' or 'kaptor db reset'."
                ) from exc
        return dbs

    @classmethod
    def _load_managed(
        cls,
        keywords: str | Sequence[str] | None = None,
        *,
        store_path: str | Path | None = None,
    ) -> Databases:
        try:
            return cls.load(keywords, store_path=store_path, managed=True)
        except StaleDatabaseError as stale_err:
            path = cls.default_path(store_path)
            t0 = time.perf_counter()
            if not StepEvent.has_listener():
                warnings.warn(
                    f"Cached database archive {path} uses an outdated schema; rebuilding...",
                    UserWarning,
                    stacklevel=3,
                )
            try:
                rebuilt = cls.update("all", store_path=path, force=True)
            except StaleDatabaseError:
                raise
            except DatabaseError as net_err:
                raise StaleDatabaseError(
                    f"Cached database archive {path} uses an outdated schema and automatic rebuild failed "
                    f"({net_err}). Connect to the internet and run 'kaptor db update'."
                ) from net_err
            if len(rebuilt) == 0:
                raise stale_err
            if StepEvent.has_listener():
                StepEvent.emit("db rebuild", t0, {"databases": len(rebuilt)})
            return rebuilt.select(keywords)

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
            return cls._load_managed(store_path=store_path)
        raw_list = [specs] if isinstance(specs, (str, Path)) else list(specs)
        if not raw_list:
            return cls._load_managed(store_path=store_path)

        batches: list[Databases] = []
        store_keys: list[str] = []
        for item in raw_list:
            text = str(item)
            if text == "all":
                return cls._load_managed(store_path=store_path)
            p = Path(item)
            if p.is_file():
                if store_keys:
                    batches.append(cls._load_managed(store_keys, store_path=store_path))
                    store_keys.clear()
                if p.suffix == ".bacz":
                    batches.append(cls.load(store_path=p, managed=False))
                elif p.suffix in (".gbk", ".gb", ".gbff"):
                    batches.append(DatabaseCompiler.from_genbank(p))
                else:
                    raise DatabaseError(f"Unsupported database file format: {p}")
            else:
                store_keys.append(text)
        if store_keys:
            batches.append(cls._load_managed(store_keys, store_path=store_path))
        return batches[0] if len(batches) == 1 else Databases.concat(batches)
