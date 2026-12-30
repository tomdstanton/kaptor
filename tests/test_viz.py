"""Unit and CLI tests for `kaptor.viz.compare` (`LocusComparator`) and `kaptor.viz.plot` (`Visualizer`)."""

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import xy
from baclib.io.auto import BioIO
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assembler, Assemblies
from baclib.seq.models import Seqs

from kaptor.assemble import LocusAssembler
from kaptor.cli import App
from kaptor.db.models import Databases
from kaptor.typing import GeneCall, GeneCalls, GeneState, LocusCall, LocusTyper
from kaptor.viz.compare import LocusComparator, LocusComparisons, TrackGeneFlags, TrackGeneState
from kaptor.viz.plot import Visualizer
from tests.conftest import make_dna, make_orf, simulate_paired_reads


def test_comparator_reference_only_synteny_and_homology_families(sim_panel: dict[str, Any]) -> None:
    """Reference-only comparison clusters shared `galF`/`ugd` genes into families and keeps unique `wzy`/`wzx` singletons."""
    dbs: Databases = sim_panel["dbs"]
    comp = LocusComparator(refs=("sim_a_k:KL1", "sim_a_k:KL2")).compare_sources((), dbs)
    assert len(comp) == 2
    assert comp.kinds.tolist() == [b"reference", b"reference"]
    assert comp.loci.tolist() == [b"KL1", b"KL2"]
    assert len(comp.edges) >= 2

    t0, t1 = comp[0], comp[1]
    assert t0.homology_ids[0] >= 0 and t0.homology_ids[0] == t1.homology_ids[0]
    assert t0.homology_ids[3] >= 0 and t0.homology_ids[3] == t1.homology_ids[3]
    assert t0.homology_ids[1] == -1 and t1.homology_ids[1] == -1


def test_comparator_hybrid_denovo_orf_and_bacz_roundtrip(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """Assembled locus carrying an exogenous 750 bp ORF recovers both reference (`NORMAL`) and `DE_NOVO` genes."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    _, _, wzy_end = sim_panel["coords"]["sim_a_k:KL1"][1]
    exog_block = make_dna(60, seed=918) + b"AAGGAGGTGATAA" + make_orf(250, seed=919) + make_dna(60, seed=920)
    ins_seq = kl1[:wzy_end] + exog_block + kl1[wzy_end:]

    reads = simulate_paired_reads([(ins_seq, 40.0)], seed=711, sample="ins_iso")
    calls = LocusTyper()(reads, dbs)
    asm = LocusAssembler(assembler=Assembler(k=21, min_count=2, min_base_qual=10, max_tip_len=42))(calls)
    comp = LocusComparator()(asm, dbs)

    assert len(comp) == 2
    assert comp.kinds.tolist() == [b"assembly", b"reference"]
    asm_track = comp[0]
    states = [TrackGeneState(int(TrackGeneFlags.STATE.extract(int(f)))) for f in asm_track.gene_flags.tolist()]
    assert TrackGeneState.NORMAL in states
    assert TrackGeneState.DE_NOVO in states
    assert len(comp.edges) >= 3

    out_bacz = tmp_path / "comp.bacz"
    BioIO.write(out_bacz, comp, fmt="bacz")
    reloaded = BioIO.read(out_bacz, LocusComparisons)
    assert len(reloaded) == len(comp)
    assert reloaded.gene_ids.tolist() == comp.gene_ids.tolist()
    assert len(reloaded.edges) == len(comp.edges)


def test_comparator_locus_calls_preserves_missing_gene_state(sim_panel: dict[str, Any]) -> None:
    """Passing `LocusCalls` to `LocusComparator` preserves `TrackGeneState.MISSING` alongside the auto-resolved ref."""
    dbs: Databases = sim_panel["dbs"]
    gc = GeneCalls.concat(
        [
            GeneCall(b"KL1_01_galF", gene_cluster=b"galF", gene_position=1, state=GeneState.NORMAL).to_batch(),
            GeneCall(b"KL1_02_wzy", gene_cluster=b"wzy", gene_position=2, state=GeneState.MISSING).to_batch(),
            GeneCall(b"KL1_03_wzx", gene_cluster=b"wzx", gene_position=3, state=GeneState.NORMAL).to_batch(),
            GeneCall(b"KL1_04_ugd", gene_cluster=b"ugd", gene_position=4, state=GeneState.NORMAL).to_batch(),
        ]
    )
    calls = LocusCall(b"S_MISS", b"sim_a_k", b"KL1", type_name=b"K1", gene_calls=gc).to_batch()
    comp = LocusComparator()(calls, dbs)
    assert len(comp) == 2 and comp.kinds.tolist() == [b"call", b"reference"]
    st = [TrackGeneState(int(TrackGeneFlags.STATE.extract(int(f)))) for f in comp[0].gene_flags.tolist()]
    assert st[1] is TrackGeneState.MISSING


def test_comparator_filters_contained_duplicates_and_unanchored_slivers(sim_panel: dict[str, Any]) -> None:
    """`LocusComparator` drops `>=85%`-contained duplicate walks and `<500 bp` unanchored edge slivers."""
    dbs: Databases = sim_panel["dbs"]
    kl1 = sim_panel["seqs"]["sim_a_k:KL1"]
    sliver = make_dna(150, seed=921)
    ctgs = Seqs.from_parts([b"main", b"dup", b"sliver"], [kl1, kl1[100:-100], sliver])
    asm = Assemblies.from_seqs(ctgs, names=b"S_FILT:sim_a_k:KL1")
    comp = LocusComparator(auto_ref=False)(asm, dbs)
    assert len(comp) == 1 and comp[0].n_piece == 1
    assert comp[0].total_bp == len(kl1)


def test_visualizer_renders_all_containers_html_svg_and_server(sim_panel: dict[str, Any], tmp_path: Path) -> None:
    """`Visualizer` renders `LocusComparisons`, `Genomes`, `AnnotatedSeqs`, `LocusCalls`, and `Assemblies` without DB calls."""
    dbs: Databases = sim_panel["dbs"]
    reads = simulate_paired_reads(
        [(sim_panel["seqs"]["sim_a_k:KL1"], 35.0), (sim_panel["seqs"]["sim_a_o:OL101"], 30.0)],
        seed=712,
        sample="viz_iso",
    )
    calls = LocusTyper()(reads, dbs)
    asm = LocusAssembler()(calls)
    comp = LocusComparator()(asm, dbs)
    ann = BioIO.read(sim_panel["paths"]["sim_a_k"], AnnotatedSeqs)

    viz = Visualizer(title="Panel Synteny")
    charts = viz.charts(comp)
    assert set(charts) == {"sim_a_k", "sim_a_o"}
    assert all(isinstance(ch, xy.Chart) for ch in charts.values())

    assert isinstance(viz.chart(comp.genomes), xy.Chart)
    assert isinstance(viz.chart(ann), xy.Chart)
    assert isinstance(viz.chart(calls), xy.Chart)
    assert isinstance(viz.chart(asm), xy.Chart)

    card = viz.card_html(comp, chart_id="test-card", db="sim_a_k", include_bundle=True)
    assert "kaptor-xy-chart" in card and "data-kaptor-xy-runtime" in card

    html_out = tmp_path / "synteny.html"
    svg_out = tmp_path / "synteny.svg"
    res_html = viz.export(comp, html_out)
    res_svg = viz.export(comp, svg_out, db="sim_a_k")
    assert html_out.is_file() and res_html["size_bytes"] > 1000
    html_text = html_out.read_text(encoding="utf-8")
    assert "kaptor-tab" in html_text and 'rel="icon" type="image/svg+xml"' in html_text
    assert svg_out.is_file() and res_svg["format"] == "svg"
    assert "<svg" in svg_out.read_text(encoding="utf-8")

    # Localhost preview server GET + favicon.svg + readiness beacon
    url, srv = viz.serve(comp, open_browser=False)
    try:
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            assert resp.status == 200 and b"kaptor viz" in resp.read()
        with urllib.request.urlopen(f"{url}favicon.svg", timeout=5.0) as resp:
            assert resp.status == 200 and resp.headers.get_content_type() == "image/svg+xml"
            assert b"lucide-chart-radar" in resp.read()
        req = urllib.request.Request(f"{url}__kaptor_ready", data=b"1", method="POST")
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 204
        assert srv.served_event.is_set() and srv.ready_event.is_set()
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_compare_and_viz_exports(
    sim_panel: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end CLI `kaptor compare` -> `.bacz` -> `kaptor viz -o out.html` & `-o out.svg`."""
    store = tmp_path / "databases.bacz"
    BioIO.write(store, sim_panel["dbs"], fmt="bacz")
    reads = simulate_paired_reads([(sim_panel["seqs"]["sim_a_k:KL1"], 35.0)], seed=713, sample="cli_viz")
    asm_path = tmp_path / "asm.bacz"
    BioIO.write(asm_path, LocusAssembler()(LocusTyper()(reads, sim_panel["dbs"])), fmt="bacz")

    comp_path = tmp_path / "comp.bacz"
    App.CLI(["compare", str(asm_path), "--store", str(store), "-r", "sim_a_k:KL2", "-o", str(comp_path), "--json"])
    c_res = json.loads(capsys.readouterr().out)
    assert c_res["ok"] and c_res["result"]["n_tracks"] == 3

    html_out = tmp_path / "cli_synteny.html"
    svg_out = tmp_path / "cli_synteny.svg"
    App.CLI(["viz", str(comp_path), "-o", str(html_out), "--json"])
    v_html = json.loads(capsys.readouterr().out)
    assert v_html["ok"] and html_out.is_file()

    App.CLI(["viz", str(comp_path), "-d", "sim_a_k", "-o", str(svg_out), "--json"])
    v_svg = json.loads(capsys.readouterr().out)
    assert v_svg["ok"] and "<svg" in svg_out.read_text(encoding="utf-8")
