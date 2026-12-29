"""Tests for `Loci`, `Databases`, `DatabaseCompiler`, and single-archive `DatabaseManager`."""

import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.client.base import Client
from baclib.io.genbank import GenBankReader
from baclib.io.store import BatchStore
from baclib.pipeline import Tool
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.models import Seqs

import kaptor.db.manager as db_manager_mod
from kaptor.db.compiler import DatabaseCompiler
from kaptor.db.manager import DatabaseManager
from kaptor.db.models import DatabaseError, Databases, StaleDatabaseError
from kaptor.events import StepEvent
from tests.conftest import format_gbk_record, write_gbk_toml


class _MockClient(Client):
    """Offline mock replacing `baclib.client.base.Client` for `DatabaseManager` remote flows."""

    def __init__(self, files: dict[str, bytes]) -> None:
        super().__init__("https://mock.local")
        self._files = files

    def get_bytes(self, endpoint: str | bytes, *, allow_404: bool = False, **kwargs: Any) -> bytes:
        del allow_404, kwargs
        key = endpoint.decode("utf-8") if isinstance(endpoint, bytes) else endpoint
        if key not in self._files:
            raise KeyError(key)
        return self._files[key]

    def map_concurrent[T, R](self, fn: Callable[[T], Any], items: Iterable[T]) -> list[R]:
        return [fn(x) for x in items]


def test_database_compiler_skips_extra_and_formats_unknown(sim_panel: dict[str, Any]) -> None:
    """Verify `DatabaseCompiler` skips `Extra genes:`, translates CDSs, and fills `unknown (<locus>)`."""
    ak = DatabaseCompiler.from_genbank(sim_panel["paths"]["sim_a_k"])
    assert len(ak) == 1
    assert bytes(ak[0].keyword) == b"sim_a_k"
    assert int(ak[0].taxon) == 1001
    assert len(ak[0].loci) == 3
    assert ak[0].loci.seqs.ids.tolist() == [b"KL1", b"KL2", b"KL_1_2"]
    assert ak[0].loci.serotypes.tolist() == [b"K1", b"K2", b"unknown (KL_1_2)"]
    assert ak[0].loci[0].gene_clusters.tolist() == [b"galF", b"wzy", b"wzx", b"ugd"]
    assert len(ak[0].loci[0].translations) == 4
    assert ak[0].loci.seeds.total_elements > 0

    ann = ak[0].loci.to_annotated_seqs()
    assert len(ann) == 3 and len(ann.features) == 12


def test_database_compiler_tool_contract(sim_panel: dict[str, Any]) -> None:
    """Verify `DatabaseCompiler` implements `Tool[AnnotatedSeqs, Databases]` directly."""
    compiler = DatabaseCompiler()
    assert isinstance(compiler, Tool)
    assert compiler.input_type is AnnotatedSeqs
    assert compiler.output_type is Databases
    assert compiler.is_streamable is False

    gbk_path: Path = sim_panel["paths"]["sim_a_k"]
    toml_path = gbk_path.with_suffix(".toml")
    ann_lower = GenBankReader.parse_bytes(gbk_path.read_bytes(), uppercase=False)

    compiled_default = compiler(ann_lower)
    assert len(compiled_default) == 1
    assert bytes(compiled_default[0].keyword) == b"custom"
    assert float(compiled_default[0].id_threshold) == 80.0
    assert compiled_default[0].loci.seqs.seqs.tobytes().isupper()
    assert compiled_default[0].loci.genes.seqs.tobytes().isupper()

    compiled_path = compiler(ann_lower, meta=toml_path)
    compiled_bytes = compiler(ann_lower, meta=toml_path.read_bytes())
    assert bytes(compiled_path[0].keyword) == b"sim_a_k"
    assert bytes(compiled_bytes[0].keyword) == b"sim_a_k"
    assert compiled_path[0].loci.seqs.ids.tolist() == [b"KL1", b"KL2", b"KL_1_2"]

    with pytest.raises(ValueError, match="k must be >= 1"):
        DatabaseCompiler(k=0)
    with pytest.raises(ValueError, match="w must be >= 1"):
        DatabaseCompiler(w=0)


def test_database_compiler_validation_errors(tmp_path: Path) -> None:
    """Reject missing companion `.toml` or malformed metadata."""
    lonely_gbk = tmp_path / "lonely.gbk"
    lonely_gbk.write_text("", encoding="utf-8")
    with pytest.raises(DatabaseError, match="Missing companion TOML"):
        DatabaseCompiler.from_genbank(lonely_gbk)

    bad_toml = tmp_path / "lonely.toml"
    bad_toml.write_text('keyword = "only_one"\n', encoding="utf-8")
    with pytest.raises(DatabaseError, match="missing required field"):
        DatabaseCompiler.from_genbank(lonely_gbk, bad_toml)


def test_databases_keyed_indexing_and_disambiguation(sim_panel: dict[str, Any]) -> None:
    """Verify `KeyedBase`, `select`, colliding `KL1` qualification, `BloomFilter`, and `ColoredSeeds`."""
    dbs: Databases = sim_panel["dbs"]
    assert len(dbs) == 3
    assert dbs.keywords.tolist() == [b"sim_a_k", b"sim_a_o", b"sim_b_k"]

    sub = dbs.select(["sim_a_k", "sim_b_k"])
    assert sub.keywords.tolist() == [b"sim_a_k", b"sim_b_k"]
    assert len(sub.active_loci) == 5
    qnames = sub.qualified_locus_names.tolist()
    assert b"sim_a_k:KL1" in qnames and b"sim_b_k:KL1" in qnames

    bf = sub.bloom_filter()
    assert bf is sub.bloom_filter()
    assert sub.colored_seeds.num_colors == 5
    assert sub.expected_genes_per_locus().tolist() == [4, 4, 4, 4, 4]
    assert np.all(sub.expected_bp_per_locus() > 2000)


def test_single_archive_store_lifecycle_and_status_table(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Exercise single `databases.bacz` add_specs, unified status_table, selective load, upsert, remove, and reset."""
    store = tmp_path / "databases.bacz"
    paths = sim_panel["paths"]

    added = DatabaseManager.add_specs([paths["sim_a_k"], paths["sim_a_o"]], store_path=store)
    assert len(added) == 2 and store.is_file()
    assert DatabaseManager.installed(store_path=store) == ["sim_a_k", "sim_a_o"]

    status_all = DatabaseManager.status_table(store_path=store)
    installed_only = DatabaseManager.status_table(store_path=store, installed_only=True)
    avail_only = DatabaseManager.status_table(store_path=store, available_only=True)
    assert len(installed_only) == 2
    assert len(avail_only) == len(DatabaseManager.KNOWN)
    assert len(status_all) == len(installed_only) + len(avail_only)

    only_o = DatabaseManager.load("sim_a_o", store_path=store)
    assert only_o.keywords.tolist() == [b"sim_a_o"] and len(only_o.active_loci) == 2

    v2_dir = tmp_path / "v2"
    v2_dir.mkdir()
    gbk_v2, _ = write_gbk_toml(
        v2_dir,
        "sim_a_o",
        1001,
        [
            format_gbk_record(
                "OL101",
                sim_panel["seqs"]["sim_a_o:OL101"],
                [(f"g{i}", 36 + i * 600, 636 + i * 600) for i in range(4)],
                serotype="O1",
            )
        ],
        version="2.0.0",
        antigen="O",
    )
    DatabaseManager.add_specs([gbk_v2, paths["sim_b_k"]], store_path=store)
    meta2 = {row["keyword"]: row for row in DatabaseManager.metadata_table(store_path=store)}
    assert set(meta2.keys()) == {"sim_a_k", "sim_a_o", "sim_b_k"}
    assert meta2["sim_a_o"]["version"] == "2.0.0"

    assert len(DatabaseManager.resolve(None, store_path=store)) == 3
    assert DatabaseManager.resolve(["sim_a_k", paths["sim_b_k"]], store_path=store).keywords.tolist() == [
        b"sim_a_k",
        b"sim_b_k",
    ]

    rem = DatabaseManager.remove("sim_b_k", store_path=store)
    assert rem.keywords.tolist() == [b"sim_a_k", b"sim_a_o"]
    DatabaseManager.remove(all_dbs=True, store_path=store)
    assert not store.is_file()


def test_remote_add_specs_and_version_aware_update(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Verify `DatabaseManager.add_specs` (`owner/repo/db@branch`) and `update` version checks."""
    store = tmp_path / "remote.bacz"
    gbk_path: Path = sim_panel["paths"]["sim_a_k"]
    gbk_raw = gbk_path.read_bytes()
    toml_v1 = gbk_path.with_suffix(".toml").read_bytes()
    toml_v2 = toml_v1.replace(b'version = "1.0.0"', b'version = "1.1.0"')

    base = "testorg/synthetic-db/main"
    client_v1 = _MockClient({f"{base}/sim_a_k.gbk": gbk_raw, f"{base}/sim_a_k.toml": toml_v1})
    added = DatabaseManager.add_specs("testorg/synthetic-db/sim_a_k@main", store_path=store, client=client_v1)
    assert added.keywords.tolist() == [b"sim_a_k"]

    skipped = DatabaseManager.update("sim_a_k", store_path=store, client=client_v1)
    assert len(skipped) == 0

    client_v2 = _MockClient({f"{base}/sim_a_k.gbk": gbk_raw, f"{base}/sim_a_k.toml": toml_v2})
    updated = DatabaseManager.update("all", store_path=store, client=client_v2)
    assert updated.versions.tolist() == [b"1.1.0"]


def test_stale_header_detection_salvage_and_key_error(
    sim_panel: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify header-level invalidation (`schema_meta`, `(k, w)`, column drift, corrupt bytes) and `status_table`."""
    valid_store = tmp_path / "valid.bacz"
    DatabaseManager._save_store(sim_panel["dbs"], store_path=valid_store)
    with pytest.raises(KeyError):
        DatabaseManager.load("missing_kw", store_path=valid_store)

    stale_ver = tmp_path / "stale_ver.bacz"
    DatabaseManager._save_store(
        sim_panel["dbs"].replace(schema_meta=np.array([999, 21, 11], dtype=np.int32)), store_path=stale_ver
    )
    with pytest.raises(StaleDatabaseError, match="schema v999"):
        DatabaseManager.load(store_path=stale_ver)
    stale_rows = DatabaseManager.status_table(store_path=stale_ver, installed_only=True)
    assert [r["keyword"] for r in stale_rows] == ["sim_a_k", "sim_a_o", "sim_b_k"]
    assert all(r["status"] == "stale" for r in stale_rows)

    custom_kw = tmp_path / "custom_kw.bacz"
    custom_dbs = DatabaseCompiler.from_genbank(sim_panel["paths"]["sim_a_k"], k=19, w=9)
    DatabaseManager._save_store(custom_dbs, store_path=custom_kw)
    with pytest.raises(StaleDatabaseError, match="seed parameters"):
        DatabaseManager.load(store_path=custom_kw)
    explicit_loaded = DatabaseManager.resolve(custom_kw)
    assert explicit_loaded.seed_k == 19 and explicit_loaded.seed_w == 9

    wrong_type = tmp_path / "wrong_type.bacz"
    with BatchStore.from_batch(wrong_type, Seqs.from_parts([b"s1"], [b"ACGT"]), compress=True):
        pass
    with pytest.raises(StaleDatabaseError, match="expected Databases"):
        DatabaseManager.load(store_path=wrong_type)

    monkeypatch.setattr(DatabaseManager, "_EXPECTED_SCHEMA", [("synthetic_drift", np.dtype(np.int32), ())])
    with pytest.raises(StaleDatabaseError, match="column layout"):
        DatabaseManager.load(store_path=valid_store)
    assert all(
        r["status"] == "stale" for r in DatabaseManager.status_table(store_path=valid_store, installed_only=True)
    )
    monkeypatch.undo()

    corrupt = tmp_path / "corrupt.bacz"
    corrupt.write_bytes(b"not-a-valid-bacz-archive")
    with pytest.raises(StaleDatabaseError, match="unreadable"):
        DatabaseManager.load(store_path=corrupt)
    with pytest.raises(StaleDatabaseError, match="unreadable"):
        DatabaseManager.status_table(store_path=corrupt)


def test_stale_update_resolve_auto_rebuild_and_corrupt_force_add(
    sim_panel: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify stale multi-DB `update`, `resolve` auto-rebuild (warning vs `StepEvent`), explicit `.bacz`, and `--force`."""
    ak_gbk: Path = sim_panel["paths"]["sim_a_k"]
    ao_gbk: Path = sim_panel["paths"]["sim_a_o"]
    files = {
        "org/repo/main/sim_a_k.gbk": ak_gbk.read_bytes(),
        "org/repo/main/sim_a_k.toml": ak_gbk.with_suffix(".toml")
        .read_bytes()
        .replace(b'owner = "testorg"', b'owner = "org"')
        .replace(b'repo = "synthetic-db"', b'repo = "repo"'),
        "org/repo/main/sim_a_o.gbk": ao_gbk.read_bytes(),
        "org/repo/main/sim_a_o.toml": ao_gbk.with_suffix(".toml")
        .read_bytes()
        .replace(b'owner = "testorg"', b'owner = "org"')
        .replace(b'repo = "synthetic-db"', b'repo = "repo"'),
    }
    client = _MockClient(files)

    store = tmp_path / "managed.bacz"
    DatabaseManager.add_specs(["org/repo/sim_a_k@main", "org/repo/sim_a_o@main"], store_path=store, client=client)
    valid_dbs = DatabaseManager.load(store_path=store)
    stale_dbs = valid_dbs.replace(schema_meta=np.array([999, 21, 11], dtype=np.int32))
    DatabaseManager._save_store(stale_dbs, store_path=store)

    # Stale update on a single keyword rebuilds all installed schemes even when remote versions match (1.0.0)
    rebuilt = DatabaseManager.update("sim_a_k", store_path=store, client=client)
    assert set(rebuilt.keywords.tolist()) == {b"sim_a_k", b"sim_a_o"}
    assert DatabaseManager.load(store_path=store).schema_version == Databases.SCHEMA_VERSION

    # Explicit stale .bacz file raises StaleDatabaseError and is never overwritten
    explicit_stale = tmp_path / "explicit_stale.bacz"
    DatabaseManager._save_store(stale_dbs, store_path=explicit_stale)
    before_bytes = explicit_stale.read_bytes()
    with pytest.raises(StaleDatabaseError):
        DatabaseManager.resolve(explicit_stale)
    assert explicit_stale.read_bytes() == before_bytes

    # Managed resolve auto-rebuilds with UserWarning when no StepEvent listener is bound
    monkeypatch.setattr(db_manager_mod, "Client", lambda _base: _MockClient(files))
    DatabaseManager._save_store(stale_dbs, store_path=store)
    with pytest.warns(UserWarning, match="outdated schema"):
        resolved = DatabaseManager.resolve("sim_a_k", store_path=store)
    assert resolved.keywords.tolist() == [b"sim_a_k"]
    assert set(DatabaseManager.installed(store_path=store)) == {"sim_a_k", "sim_a_o"}

    # With an active StepEvent listener, auto-rebuild emits a StepEvent and no UserWarning
    DatabaseManager._save_store(stale_dbs, store_path=store)
    events: list[StepEvent] = []
    with warnings.catch_warnings(record=True) as caught, StepEvent.listen(events.append):
        resolved_ev = DatabaseManager.resolve("sim_a_o", store_path=store)
    assert resolved_ev.keywords.tolist() == [b"sim_a_o"]
    assert not caught
    assert any(ev.step == "db rebuild" and ev.metrics.get("databases") == 2 for ev in events)

    # Corrupt store rejects non-force add_specs and recovers cleanly with force=True
    corrupt = tmp_path / "corrupt_add.bacz"
    corrupt.write_bytes(b"corrupt-payload")
    with pytest.raises(StaleDatabaseError):
        DatabaseManager.add_specs("org/repo/sim_a_k@main", store_path=corrupt, force=False, client=client)
    recovered = DatabaseManager.add_specs("org/repo/sim_a_k@main", store_path=corrupt, force=True, client=client)
    assert recovered.keywords.tolist() == [b"sim_a_k"]
    assert DatabaseManager.load(store_path=corrupt).keywords.tolist() == [b"sim_a_k"]
