r"""Interactive locus gene diagrams and synteny plots powered by `xy` (`kaptor[viz]`).

[`Visualizer`][kaptor.viz.plot.Visualizer] is a pure zero-compute renderer consuming pre-computed
[`LocusComparisons`][kaptor.viz.compare.LocusComparisons], `Genomes`, `AnnotatedSeqs`,
[`LocusCalls`][kaptor.typing.LocusCalls], or `Assemblies` (directly or from `.bacz`/`.gfa`/`.gbk`
files) and emitting interactive `xy.Chart` objects, embeddable HTML cards, standalone tabbed HTML
viewers, static SVG/PNG figures, or a local preview server.
"""

import base64
import html
import http.server
import importlib.resources
import json
import re
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import xy
from baclib.io.auto import BioIO
from baclib.io.base import BioFormat
from baclib.seq.annotated import AnnotatedSeqs
from baclib.seq.assembly import Assemblies, ContigNode
from baclib.seq.genome import Genomes
from baclib.seq.models import FeatureKey
from baclib.struct import Struct

from kaptor.assemble import LocusAssembler
from kaptor.pipeline import ReadIngestor
from kaptor.typing import GeneState, LocusCalls
from kaptor.viz.compare import LocusComparisons, TrackGeneFlags, TrackGeneState

type VizTarget = str | Path | LocusComparisons | Genomes | AnnotatedSeqs | LocusCalls | Assemblies


class _VizRequestHandler(http.server.BaseHTTPRequestHandler):
    r"""Quiet single-page HTTP handler serving the standalone `xy` viewer and readiness beacon."""

    def do_GET(self) -> None:
        srv = self.server
        assert isinstance(srv, _VizHttpServer)
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = srv.html_bytes
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            srv.served_event.set()
            return
        if path == "/__kaptor_ready":
            srv.ready_event.set()
            self.send_response(204)
            self.end_headers()
            return
        if path in ("/favicon.svg", "/favicon.ico"):
            body = Visualizer._FAVICON_SVG.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        srv = self.server
        assert isinstance(srv, _VizHttpServer)
        path = urllib.parse.urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 0:
            self.rfile.read(min(length, 4096))
        if path == "/__kaptor_ready":
            srv.ready_event.set()
            self.send_response(204)
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        del format, args


class _VizHttpServer(http.server.ThreadingHTTPServer):
    r"""Localhost threaded HTTP server holding the rendered HTML document and lifecycle events."""

    allow_reuse_address: bool = True
    daemon_threads: bool = True

    def __init__(self, server_address: tuple[str, int], html_bytes: bytes) -> None:
        self.html_bytes: bytes = html_bytes
        self.served_event: threading.Event = threading.Event()
        self.ready_event: threading.Event = threading.Event()
        super().__init__(server_address, _VizRequestHandler)


class Visualizer(Struct):
    r"""Zero-compute `xy` renderer for locus gene diagrams, multi-track synteny, calls, and assemblies.

    Attributes:
        title: Optional chart title prefix overriding automatic scheme titles.
        width: Chart width (`"100%"` or pixel integer).
        height: Optional explicit chart height in pixels (auto-scaled by track count when `None`).
        show_labels: Whether to draw gene labels above gene arrows.
        show_ribbons: Whether to draw pairwise protein homology synteny ribbons.
        min_identity: Minimum `% AA identity` cutoff for displayed synteny ribbons.
        theme: Theme palette mode (`"auto"` CSS variables, `"light"`, or `"dark"`).
    """

    type ThemeMode = Literal["auto", "light", "dark"]

    _SCRIPT_CLOSE_RE: ClassVar[re.Pattern[str]] = re.compile(r"</script", re.IGNORECASE)
    _FAVICON_SVG: ClassVar[str] = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        'class="lucide lucide-chart-radar preview-icon">'
        "<style>svg{color:#000}@media (prefers-color-scheme:dark){svg{color:#fff}}</style>"
        '<path d="M12 2v10"/><path d="m16 18 3.085-8.125L12 4.103 3.473 9.442l3.196 10.554z"/>'
        '<path d="m2 9 10 3 6 9"/><path d="m6 21 6-9 10-3"/></svg>'
    )
    _BRAND_ICON_SVG: ClassVar[str] = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        'aria-hidden="true">'
        '<path d="M12 2v10"/><path d="m16 18 3.085-8.125L12 4.103 3.473 9.442l3.196 10.554z"/>'
        '<path d="m2 9 10 3 6 9"/><path d="m6 21 6-9 10-3"/></svg>'
    )
    _FAMILY_PALETTE: ClassVar[tuple[str, ...]] = (
        "#2563eb",
        "#0891b2",
        "#0d9488",
        "#16a34a",
        "#65a30d",
        "#ca8a04",
        "#ea580c",
        "#dc2626",
        "#db2777",
        "#9333ea",
        "#4f46e5",
        "#0284c7",
    )
    _STATE_COLORS: ClassVar[dict[TrackGeneState, str]] = {
        TrackGeneState.PARTIAL: "#f97316",
        TrackGeneState.TRUNCATED: "#ef4444",
        TrackGeneState.NOVEL: "#8b5cf6",
        TrackGeneState.MISSING: "#cbd5e1",
        TrackGeneState.DE_NOVO: "#f59e0b",
    }
    _CALL_STATE_COLORS: ClassVar[dict[GeneState, str]] = {
        GeneState.NORMAL: "#0d9488",
        GeneState.PARTIAL: "#f97316",
        GeneState.TRUNCATED: "#ef4444",
        GeneState.NOVEL: "#8b5cf6",
        GeneState.MISSING: "#cbd5e1",
    }
    _UNSHARED_COLOR: ClassVar[str] = "#64748b"
    _ARROW_HALF_H: ClassVar[float] = 0.22
    _ARROW_HEAD_FRAC: ClassVar[float] = 0.35
    _ARROW_HEAD_MAX_BP: ClassVar[float] = 240.0
    _MAX_LABELED_GENES: ClassVar[int] = 45
    _VIEWER_CSS: ClassVar[str] = """
:root { --kaptor-chart-bg:#ffffff; --kaptor-chart-plot:#f8fafc; --kaptor-chart-grid:#e2e8f0;
  --kaptor-chart-axis:#cbd5e1; --kaptor-chart-text:#1e293b; --kaptor-hud-bg:#f8fafc; --kaptor-hud-bd:#e2e8f0; }
@media (prefers-color-scheme: dark) { :root[data-theme="auto"] {
  --kaptor-chart-bg:#0f172a; --kaptor-chart-plot:#111827; --kaptor-chart-grid:#1e293b;
  --kaptor-chart-axis:#334155; --kaptor-chart-text:#e2e8f0; --kaptor-hud-bg:#111827; --kaptor-hud-bd:#1e293b; } }
:root[data-theme="dark"] {
  --kaptor-chart-bg:#0f172a; --kaptor-chart-plot:#111827; --kaptor-chart-grid:#1e293b;
  --kaptor-chart-axis:#334155; --kaptor-chart-text:#e2e8f0; --kaptor-hud-bg:#111827; --kaptor-hud-bd:#1e293b; }
html, body { margin:0; padding:0; background:var(--kaptor-chart-bg); color:var(--kaptor-chart-text);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
.kaptor-hud { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:10px 16px;
  background:var(--kaptor-hud-bg); border-bottom:1px solid var(--kaptor-hud-bd); flex-wrap:wrap; }
.kaptor-brand { display:flex; align-items:center; gap:10px; font-weight:600; font-size:14px; }
.kaptor-badge { background:#0284c7; color:#fff; border-radius:999px; padding:2px 9px; font-size:11px; }
.kaptor-tabs { display:flex; gap:6px; flex-wrap:wrap; }
.kaptor-tab { border:1px solid var(--kaptor-hud-bd); background:transparent; color:inherit; border-radius:6px;
  padding:4px 10px; font-size:12px; font-weight:600; cursor:pointer; }
.kaptor-tab.active { background:#0284c7; border-color:#0284c7; color:#fff; }
.kaptor-stage { padding:16px; max-width:1400px; margin:0 auto; }
.kaptor-panel { display:none; }
.kaptor-panel.active { display:block; }
.kaptor-xy-card { border:1px solid var(--kaptor-hud-bd); border-radius:10px; overflow:hidden;
  background:var(--kaptor-chart-bg); padding:8px; }
"""

    title: str = ""
    width: int | str = "100%"
    height: int | None = None
    show_labels: bool = True
    show_ribbons: bool = True
    min_identity: float = 40.0
    theme: Visualizer.ThemeMode = "auto"

    def _xy_theme(self) -> Any:
        if self.theme == "light":
            return xy.theme(
                background="#ffffff",
                plot_background="#f8fafc",
                grid_color="#e2e8f0",
                axis_color="#cbd5e1",
                text_color="#1e293b",
            )
        if self.theme == "dark":
            return xy.theme(
                background="#0f172a",
                plot_background="#111827",
                grid_color="#1e293b",
                axis_color="#334155",
                text_color="#e2e8f0",
            )
        return xy.theme(
            background="var(--kaptor-chart-bg, #ffffff)",
            plot_background="var(--kaptor-chart-plot, #f8fafc)",
            grid_color="var(--kaptor-chart-grid, #e2e8f0)",
            axis_color="var(--kaptor-chart-axis, #cbd5e1)",
            text_color="var(--kaptor-chart-text, #334155)",
        )

    @classmethod
    def load_target(cls, target: VizTarget) -> LocusComparisons | Genomes | AnnotatedSeqs | LocusCalls | Assemblies:
        r"""Load an in-memory container, file path (`.bacz`, `.gfa`, `.gbk`), or `stdin` (`-`)."""
        if isinstance(target, (LocusComparisons, Genomes, AnnotatedSeqs, LocusCalls, Assemblies)):
            return target
        if ReadIngestor.is_stdin(target):
            with ReadIngestor.open_bacz_reader(target) as rdr:
                obj = rdr.load()
        else:
            p = Path(target)
            fmt = BioFormat.from_path(p)
            if fmt is BioFormat.GFA:
                obj = BioIO.read(p, Assemblies, fmt=BioFormat.GFA)
            elif fmt is BioFormat.BACZ:
                obj = BioIO.read(p)
            else:
                obj = BioIO.read(p, AnnotatedSeqs)
        if isinstance(obj, (LocusComparisons, Genomes, AnnotatedSeqs, LocusCalls, Assemblies)):
            return obj
        raise TypeError(
            f"Unsupported visualization target type: {type(obj).__name__}; "
            "expected LocusComparisons, Genomes, AnnotatedSeqs, LocusCalls, or Assemblies."
        )

    @classmethod
    def _append_arrow_tris(
        cls,
        buckets: dict[tuple[str, float, str], list[tuple[float, float, float, float, float, float]]],
        *,
        x0: float,
        x1: float,
        y: float,
        strand: int,
        color: str,
        opacity: float,
        group_name: str,
    ) -> None:
        lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
        span = max(hi - lo, 1.0)
        hh = cls._ARROW_HALF_H
        head = min(span * cls._ARROW_HEAD_FRAC, cls._ARROW_HEAD_MAX_BP)
        tris = buckets.setdefault((color, opacity, group_name), [])
        if strand >= 0:
            neck = max(lo, hi - head)
            if neck > lo:
                tris.append((lo, y - hh, neck, y - hh, neck, y + hh))
                tris.append((lo, y - hh, neck, y + hh, lo, y + hh))
            tris.append((neck, y - hh, hi, y, neck, y + hh))
        else:
            neck = min(hi, lo + head)
            if neck < hi:
                tris.append((neck, y - hh, hi, y - hh, hi, y + hh))
                tris.append((neck, y - hh, hi, y + hh, neck, y + hh))
            tris.append((neck, y - hh, lo, y, neck, y + hh))

    @classmethod
    def _gene_color(cls, state: TrackGeneState, homology_id: int) -> tuple[str, float, str]:
        if state in cls._STATE_COLORS:
            op = 0.28 if state is TrackGeneState.MISSING else 0.92
            return cls._STATE_COLORS[state], op, state.name.lower().replace("_", " ")
        if homology_id >= 0:
            return cls._FAMILY_PALETTE[homology_id % len(cls._FAMILY_PALETTE)], 0.92, "shared family"
        return cls._UNSHARED_COLOR, 0.88, "unique gene"

    def _chart_comparison_group(
        self,
        comp: LocusComparisons,
        track_indices: list[int],
        scheme_key: str,
    ) -> xy.Chart:
        n_t = len(track_indices)
        y_pos = {ti: float(n_t - 1 - rank) for rank, ti in enumerate(track_indices)}
        tick_vals = [float(n_t - 1 - rank) for rank in range(n_t)]
        tick_labels = []
        for ti in track_indices:
            kind_s = bytes(comp.kinds[ti]).decode("utf-8", errors="replace")
            loc_s = bytes(comp.loci[ti]).decode("utf-8", errors="replace")
            type_s = bytes(comp.types[ti]).decode("utf-8", errors="replace")
            samp_s = bytes(comp.samples[ti]).decode("utf-8", errors="replace")
            suffix = f" ({type_s})" if type_s and type_s != loc_s else ""
            if kind_s == "reference":
                tick_labels.append(f"ref · {loc_s}{suffix}")
            else:
                tick_labels.append(f"{samp_s} · {loc_s}{suffix}")

        marks: list[Any] = []
        # 1. Track piece backbones
        seg_x0: list[float] = []
        seg_y0: list[float] = []
        seg_x1: list[float] = []
        seg_y1: list[float] = []
        min_x = float("inf")
        max_x = float("-inf")
        for ti in track_indices:
            y = y_pos[ti]
            t_off = float(comp.track_offsets_bp[ti])
            g_off, g_len = int(comp.offsets[ti]), int(comp.lengths[ti])
            if g_len == 0:
                tot = max(float(comp.total_bps[ti]), 1000.0)
                seg_x0.append(t_off)
                seg_y0.append(y)
                seg_x1.append(t_off + tot)
                seg_y1.append(y)
                min_x, max_x = min(min_x, t_off), max(max_x, t_off + tot)
                continue
            p_idx = TrackGeneFlags.PIECE_INDEX.extract_array(comp.gene_flags[g_off : g_off + g_len])
            sts = comp.plot_intervals.starts[g_off : g_off + g_len]
            ens = comp.plot_intervals.ends[g_off : g_off + g_len]
            for pid in np.unique(p_idx).tolist():
                pm = p_idx == pid
                px0 = float(np.min(sts[pm])) + t_off
                px1 = float(np.max(ens[pm])) + t_off
                seg_x0.append(px0)
                seg_y0.append(y)
                seg_x1.append(px1)
                seg_y1.append(y)
                min_x, max_x = min(min_x, px0), max(max_x, px1)
        if seg_x0:
            marks.append(
                xy.segments(seg_x0, seg_y0, seg_x1, seg_y1, color="#94a3b8", width=2.2, opacity=0.75, name="Contig")
            )

        # 2. Synteny ribbons (adjacent or pairwise tracks within this scheme group)
        if self.show_ribbons and len(comp.edges) > 0 and n_t >= 2:
            rank_of = {ti: r for r, ti in enumerate(track_indices)}
            rx0: list[float] = []
            ry0: list[float] = []
            rx1: list[float] = []
            ry1: list[float] = []
            rx2: list[float] = []
            ry2: list[float] = []
            r_col: list[float] = []
            ed = comp.edges
            hh = self._ARROW_HALF_H
            for k in range(len(ed)):
                ti, tj = int(ed.query_tracks[k]), int(ed.target_tracks[k])
                if ti not in rank_of or tj not in rank_of:
                    continue
                if abs(rank_of[ti] - rank_of[tj]) != 1:
                    continue
                pid = float(ed.identities[k])
                if pid < self.min_identity:
                    continue
                top_t, bot_t = (ti, tj) if y_pos[ti] > y_pos[tj] else (tj, ti)
                top_g, bot_g = (
                    (int(ed.query_genes[k]), int(ed.target_genes[k]))
                    if top_t == ti
                    else (
                        int(ed.target_genes[k]),
                        int(ed.query_genes[k]),
                    )
                )
                tx0 = float(comp.plot_intervals.starts[top_g]) + float(comp.track_offsets_bp[top_t])
                tx1 = float(comp.plot_intervals.ends[top_g]) + float(comp.track_offsets_bp[top_t])
                bx0 = float(comp.plot_intervals.starts[bot_g]) + float(comp.track_offsets_bp[bot_t])
                bx1 = float(comp.plot_intervals.ends[bot_g]) + float(comp.track_offsets_bp[bot_t])
                if int(comp.plot_intervals.strands[top_g]) * int(comp.plot_intervals.strands[bot_g]) < 0:
                    bx0, bx1 = bx1, bx0
                yt = y_pos[top_t] - hh
                yb = y_pos[bot_t] + hh
                rx0.extend((tx0, tx0))
                ry0.extend((yt, yt))
                rx1.extend((tx1, bx1))
                ry1.extend((yt, yb))
                rx2.extend((bx1, bx0))
                ry2.extend((yb, yb))
                r_col.extend((pid, pid))
            if rx0:
                marks.append(
                    xy.triangle_mesh(
                        rx0,
                        ry0,
                        rx1,
                        ry1,
                        rx2,
                        ry2,
                        color=r_col,
                        colormap=["#cbd5e1", "#60a5fa", "#1d4ed8"],
                        domain=(max(0.0, self.min_identity), 100.0),
                        opacity=0.30,
                        _joined_fill=True,
                        name="Synteny (% AA ID)",
                    )
                )

        # 3. Directional gene arrows + hover anchors + optional gene labels
        tri_buckets: dict[tuple[str, float, str], list[tuple[float, float, float, float, float, float]]] = {}
        hx: list[float] = []
        hy: list[float] = []
        h_gene: list[str] = []
        h_cluster: list[str] = []
        h_product: list[str] = []
        h_state: list[str] = []
        h_ident: list[float] = []
        h_cov: list[float] = []
        h_piece: list[str] = []
        annotations: list[Any] = []
        total_g_group = sum(int(comp.lengths[ti]) for ti in track_indices)
        emit_labels = self.show_labels and total_g_group <= self._MAX_LABELED_GENES * max(n_t, 1)

        for ti in track_indices:
            y = y_pos[ti]
            t_off = float(comp.track_offsets_bp[ti])
            g_off, g_len = int(comp.offsets[ti]), int(comp.lengths[ti])
            for j in range(g_off, g_off + g_len):
                gx0 = float(comp.plot_intervals.starts[j]) + t_off
                gx1 = float(comp.plot_intervals.ends[j]) + t_off
                gst = int(comp.plot_intervals.strands[j])
                st_enum = TrackGeneState(int(TrackGeneFlags.STATE.extract(int(comp.gene_flags[j]))))
                color, op, grp_nm = self._gene_color(st_enum, int(comp.homology_ids[j]))
                self._append_arrow_tris(
                    tri_buckets,
                    x0=gx0,
                    x1=gx1,
                    y=y,
                    strand=gst,
                    color=color,
                    opacity=op,
                    group_name=grp_nm,
                )
                gid = bytes(comp.gene_ids[j]).decode("utf-8", errors="replace")
                gcl = bytes(comp.gene_clusters[j]).decode("utf-8", errors="replace")
                gpr = bytes(comp.gene_products[j]).decode("utf-8", errors="replace")
                gpc = bytes(comp.piece_ids[j]).decode("utf-8", errors="replace")
                hx.append(0.5 * (gx0 + gx1))
                hy.append(y)
                h_gene.append(gcl or gid)
                h_cluster.append(gcl or "-")
                h_product.append(gpr or "-")
                h_state.append(st_enum.name.lower())
                h_ident.append(round(float(comp.gene_identities[j]), 1))
                h_cov.append(round(float(comp.gene_coverages[j]), 1))
                h_piece.append(gpc)
                if emit_labels and g_len <= self._MAX_LABELED_GENES and (gx1 - gx0) >= 220.0:
                    lbl = gcl if gcl else gid.split("_")[-1]
                    annotations.append(
                        xy.text(
                            0.5 * (gx0 + gx1),
                            y + self._ARROW_HALF_H + 0.04,
                            lbl[:16],
                            dx=0.0,
                            dy=-4.0,
                            anchor="middle",
                            style={"fontSize": "10px"},
                        )
                    )

        for (color, op, grp_nm), tris in tri_buckets.items():
            marks.append(
                xy.triangle_mesh(
                    [t[0] for t in tris],
                    [t[1] for t in tris],
                    [t[2] for t in tris],
                    [t[3] for t in tris],
                    [t[4] for t in tris],
                    [t[5] for t in tris],
                    color=color,
                    opacity=op,
                    _joined_fill=True,
                    name=grp_nm,
                )
            )

        if hx:
            marks.append(
                xy.scatter(
                    x="x",
                    y="y",
                    data={
                        "x": hx,
                        "y": hy,
                        "gene": h_gene,
                        "cluster": h_cluster,
                        "product": h_product,
                        "state": h_state,
                        "identity_pct": h_ident,
                        "coverage_pct": h_cov,
                        "piece": h_piece,
                    },
                    color="#0f172a",
                    size=10.0,
                    opacity=0.01,
                    name="Genes",
                )
            )

        if not np.isfinite(min_x) or not np.isfinite(max_x):
            min_x, max_x = 0.0, 1000.0
        pad = max((max_x - min_x) * 0.04, 250.0)
        eff_height = self.height if self.height is not None else max(240, 110 + n_t * 115)
        eff_title = f"{self.title} ({scheme_key})" if self.title else f"Locus Synteny · {scheme_key}"
        return xy.chart(
            *marks,
            *annotations,
            xy.x_axis(label="Position (bp)", domain=(min_x - pad, max_x + pad), grid=True),
            xy.y_axis(
                tick_values=tick_vals,
                tick_labels=tick_labels,
                domain=(-0.55, float(n_t) - 0.35),
                grid=False,
            ),
            xy.legend(show=False),
            xy.tooltip(
                show=True,
                title="{gene}",
                fields=["cluster", "product", "state", "identity_pct", "coverage_pct", "piece"],
                labels={
                    "cluster": "Gene",
                    "product": "Product",
                    "state": "State",
                    "identity_pct": "AA Identity (%)",
                    "coverage_pct": "Coverage (%)",
                    "piece": "Piece",
                },
            ),
            xy.modebar(show=True),
            self._xy_theme(),
            title=eff_title,
            width=self.width,
            height=eff_height,
        )

    def _chart_genomes_or_annotated(self, batch: Genomes | AnnotatedSeqs) -> xy.Chart:
        n_t = len(batch)
        if n_t == 0:
            return xy.chart(title=self.title or "Empty Genome Batch", width=self.width, height=220)
        tick_vals = [float(n_t - 1 - i) for i in range(n_t)]
        tick_labels: list[str] = []
        seg_x0: list[float] = []
        seg_y0: list[float] = []
        seg_x1: list[float] = []
        seg_y1: list[float] = []
        tri_buckets: dict[tuple[str, float, str], list[tuple[float, float, float, float, float, float]]] = {}
        hx: list[float] = []
        hy: list[float] = []
        h_name: list[str] = []
        h_strand: list[str] = []
        max_x = 1000.0

        for i in range(n_t):
            y = float(n_t - 1 - i)
            if isinstance(batch, Genomes):
                gv = batch[i]
                lbl = bytes(gv.name).decode("utf-8", errors="replace") or f"genome_{i + 1}"
                tot = float(gv.length_bp)
                ivs = gv.intervals
                g_ids = [bytes(x).decode("utf-8", errors="replace") for x in gv.seqs.ids.tolist()]
            else:
                lbl = bytes(batch.seqs.ids[i]).decode("utf-8", errors="replace") or f"seq_{i + 1}"
                tot = float(batch.seqs.lengths[i])
                feats = batch[i].features
                mask = feats.keys == np.uint8(int(FeatureKey.CDS))
                ivs = feats.intervals[mask]
                g_ids = [f"{lbl}_cds{j + 1}" for j in range(len(ivs))]
            tick_labels.append(lbl)
            seg_x0.append(0.0)
            seg_y0.append(y)
            seg_x1.append(max(tot, 1.0))
            seg_y1.append(y)
            max_x = max(max_x, tot)
            for j in range(len(ivs)):
                gx0, gx1, gst = float(ivs.starts[j]), float(ivs.ends[j]), int(ivs.strands[j])
                col = "#0284c7" if gst >= 0 else "#0d9488"
                self._append_arrow_tris(
                    tri_buckets,
                    x0=gx0,
                    x1=gx1,
                    y=y,
                    strand=gst,
                    color=col,
                    opacity=0.90,
                    group_name="+" if gst >= 0 else "-",
                )
                hx.append(0.5 * (gx0 + gx1))
                hy.append(y)
                h_name.append(g_ids[j] if j < len(g_ids) else f"gene_{j + 1}")
                h_strand.append("+" if gst >= 0 else "-")

        marks: list[Any] = [xy.segments(seg_x0, seg_y0, seg_x1, seg_y1, color="#94a3b8", width=2.2, opacity=0.75)]
        for (color, op, grp_nm), tris in tri_buckets.items():
            marks.append(
                xy.triangle_mesh(
                    [t[0] for t in tris],
                    [t[1] for t in tris],
                    [t[2] for t in tris],
                    [t[3] for t in tris],
                    [t[4] for t in tris],
                    [t[5] for t in tris],
                    color=color,
                    opacity=op,
                    _joined_fill=True,
                    name=grp_nm,
                )
            )
        if hx:
            marks.append(
                xy.scatter(
                    x="x",
                    y="y",
                    data={"x": hx, "y": hy, "gene": h_name, "strand": h_strand},
                    color="#0f172a",
                    size=9.0,
                    opacity=0.01,
                )
            )
        eff_height = self.height if self.height is not None else max(220, 100 + n_t * 95)
        return xy.chart(
            *marks,
            xy.x_axis(label="Position (bp)", domain=(-max_x * 0.03, max_x * 1.03)),
            xy.y_axis(tick_values=tick_vals, tick_labels=tick_labels, domain=(-0.55, float(n_t) - 0.35), grid=False),
            xy.tooltip(show=True, title="{gene}", fields=["strand"]),
            xy.modebar(show=True),
            self._xy_theme(),
            title=self.title or "Gene Architecture",
            width=self.width,
            height=eff_height,
        )

    def _chart_calls(self, calls: LocusCalls) -> xy.Chart:
        n_c = len(calls)
        if n_c == 0:
            return xy.chart(title=self.title or "Empty Locus Calls", width=self.width, height=220)
        tick_vals = [float(n_c - 1 - i) for i in range(n_c)]
        tick_labels: list[str] = []
        tri_buckets: dict[tuple[str, float, str], list[tuple[float, float, float, float, float, float]]] = {}
        hx: list[float] = []
        hy: list[float] = []
        h_gene: list[str] = []
        h_state: list[str] = []
        h_ident: list[float] = []
        h_depth: list[float] = []
        max_x = 1.0
        for i in range(n_c):
            y = float(n_c - 1 - i)
            samp = bytes(calls.samples[i]).decode("utf-8", errors="replace")
            dbk = bytes(calls.db_keywords[i]).decode("utf-8", errors="replace")
            loc = bytes(calls.loci[i]).decode("utf-8", errors="replace")
            tick_labels.append(f"{samp} · {dbk}:{loc} ({float(calls.depths[i]):.1f}x)")
            gc = calls[i].gene_calls
            max_x = max(max_x, float(len(gc)))
            for j in range(len(gc)):
                st = GeneState(int(gc.states[j]))
                col = self._CALL_STATE_COLORS[st]
                op = 0.28 if st is GeneState.MISSING else 0.92
                self._append_arrow_tris(
                    tri_buckets,
                    x0=float(j) + 0.08,
                    x1=float(j) + 0.92,
                    y=y,
                    strand=1,
                    color=col,
                    opacity=op,
                    group_name=st.name.lower(),
                )
                gid = bytes(gc.gene_clusters[j]).decode("utf-8", errors="replace") or bytes(gc.gene_ids[j]).decode(
                    "utf-8", errors="replace"
                )
                hx.append(float(j) + 0.5)
                hy.append(y)
                h_gene.append(gid)
                h_state.append(st.name.lower())
                h_ident.append(round(float(gc.protein_identities[j]), 1))
                h_depth.append(round(float(gc.mean_depths[j]), 1))
        marks: list[Any] = [
            xy.triangle_mesh(
                [t[0] for t in tris],
                [t[1] for t in tris],
                [t[2] for t in tris],
                [t[3] for t in tris],
                [t[4] for t in tris],
                [t[5] for t in tris],
                color=color,
                opacity=op,
                _joined_fill=True,
                name=grp_nm,
            )
            for (color, op, grp_nm), tris in tri_buckets.items()
        ]
        if hx:
            marks.append(
                xy.scatter(
                    x="x",
                    y="y",
                    data={
                        "x": hx,
                        "y": hy,
                        "gene": h_gene,
                        "state": h_state,
                        "identity_pct": h_ident,
                        "depth": h_depth,
                    },
                    color="#0f172a",
                    size=9.0,
                    opacity=0.01,
                )
            )
        eff_height = self.height if self.height is not None else max(220, 100 + n_c * 85)
        return xy.chart(
            *marks,
            xy.x_axis(label="Expected Locus Gene Order", domain=(0.0, max_x + 0.2)),
            xy.y_axis(tick_values=tick_vals, tick_labels=tick_labels, domain=(-0.55, float(n_c) - 0.35), grid=False),
            xy.tooltip(show=True, title="{gene}", fields=["state", "identity_pct", "depth"]),
            xy.modebar(show=True),
            self._xy_theme(),
            title=self.title or "Locus Call Gene QC",
            width=self.width,
            height=eff_height,
        )

    def _chart_assemblies(self, asm: Assemblies) -> xy.Chart:
        n_l = len(asm)
        if n_l == 0 or asm.total_nodes == 0:
            return xy.chart(title=self.title or "Empty Assemblies", width=self.width, height=220)
        tick_vals = [float(n_l - 1 - i) for i in range(n_l)]
        tick_labels: list[str] = []
        tri_buckets: dict[tuple[str, float, str], list[tuple[float, float, float, float, float, float]]] = {}
        hx: list[float] = []
        hy: list[float] = []
        h_id: list[str] = []
        h_len: list[int] = []
        h_depth: list[float] = []
        h_circ: list[str] = []
        n0 = int(asm.node_offsets[0])
        u_ids = asm.active_contigs.ids
        u_lens = asm.contig_lengths[n0 : int(asm.node_offsets[-1])]
        u_depths = asm.depths[n0 : int(asm.node_offsets[-1])]
        u_circ = asm.is_circular_nodes
        u_tip = ContigNode.IS_TIP.extract_array(asm.active_node_types) != np.uint32(0)
        max_x = 1000.0
        for i in range(n_l):
            y = float(n_l - 1 - i)
            samp, dbk, loc = LocusAssembler.parse_name(bytes(asm.names[i]))
            lbl_s = (
                f"{samp.decode('utf-8', 'replace')} · {dbk.decode('utf-8', 'replace')}:{loc.decode('utf-8', 'replace')}"
            )
            tick_labels.append(lbl_s)
            s, e = int(asm.node_offsets[i]) - n0, int(asm.node_offsets[i + 1]) - n0
            cursor = 0.0
            for u in range(s, e):
                ln = float(u_lens[u])
                col = "#16a34a" if bool(u_circ[u]) else ("#f59e0b" if bool(u_tip[u]) else "#0284c7")
                grp = "circular" if bool(u_circ[u]) else ("tip" if bool(u_tip[u]) else "unitig")
                self._append_arrow_tris(
                    tri_buckets,
                    x0=cursor,
                    x1=cursor + ln,
                    y=y,
                    strand=1,
                    color=col,
                    opacity=0.90,
                    group_name=grp,
                )
                hx.append(cursor + 0.5 * ln)
                hy.append(y)
                h_id.append(bytes(u_ids[u]).decode("utf-8", errors="replace"))
                h_len.append(int(u_lens[u]))
                h_depth.append(round(float(u_depths[u]), 1))
                h_circ.append("yes" if bool(u_circ[u]) else "no")
                cursor += ln + 150.0
            max_x = max(max_x, cursor)
        marks: list[Any] = [
            xy.triangle_mesh(
                [t[0] for t in tris],
                [t[1] for t in tris],
                [t[2] for t in tris],
                [t[3] for t in tris],
                [t[4] for t in tris],
                [t[5] for t in tris],
                color=color,
                opacity=op,
                _joined_fill=True,
                name=grp_nm,
            )
            for (color, op, grp_nm), tris in tri_buckets.items()
        ]
        if hx:
            marks.append(
                xy.scatter(
                    x="x",
                    y="y",
                    data={"x": hx, "y": hy, "unitig": h_id, "length_bp": h_len, "depth": h_depth, "circular": h_circ},
                    color="#0f172a",
                    size=9.0,
                    opacity=0.01,
                )
            )
        eff_height = self.height if self.height is not None else max(220, 100 + n_l * 90)
        return xy.chart(
            *marks,
            xy.x_axis(label="Assembled Unitigs (bp)", domain=(0.0, max_x * 1.02)),
            xy.y_axis(tick_values=tick_vals, tick_labels=tick_labels, domain=(-0.55, float(n_l) - 0.35), grid=False),
            xy.tooltip(show=True, title="{unitig}", fields=["length_bp", "depth", "circular"]),
            xy.modebar(show=True),
            self._xy_theme(),
            title=self.title or "Assembled Locus Unitigs",
            width=self.width,
            height=eff_height,
        )

    def charts(self, target: VizTarget) -> dict[str, xy.Chart]:
        r"""Build one `xy.Chart` per scheme (for `LocusComparisons`) or one overview chart."""
        obj = self.load_target(target)
        if isinstance(obj, LocusComparisons):
            if len(obj) == 0:
                return {"comparison": xy.chart(title=self.title or "Empty Comparison", width=self.width, height=220)}
            groups: dict[str, list[int]] = {}
            for i in range(len(obj)):
                key = bytes(obj.db_keywords[i]).decode("utf-8", errors="replace") or "comparison"
                groups.setdefault(key, []).append(i)
            return {k: self._chart_comparison_group(obj, idxs, k) for k, idxs in groups.items()}
        if isinstance(obj, (Genomes, AnnotatedSeqs)):
            return {"genes": self._chart_genomes_or_annotated(obj)}
        if isinstance(obj, LocusCalls):
            return {"calls": self._chart_calls(obj)}
        return {"assemblies": self._chart_assemblies(obj)}

    def chart(self, target: VizTarget, *, db: str | None = None) -> xy.Chart:
        r"""Return a single `xy.Chart` (filtered by `db` scheme key when provided)."""
        built = self.charts(target)
        if db is not None:
            if db not in built:
                valid = ", ".join(built)
                raise KeyError(f"Scheme {db!r} not found in visualization; available: {valid}.")
            return built[db]
        return next(iter(built.values()))

    @classmethod
    def runtime_script_html(cls) -> str:
        r"""Return an inline `<script>` loading the `xy` standalone JS bundle once per page."""
        bundle_js = importlib.resources.files("xy").joinpath("static/standalone.js").read_text(encoding="utf-8")
        safe_js = cls._SCRIPT_CLOSE_RE.sub(r"<\\/script", bundle_js)
        return (
            '<script data-kaptor-xy-runtime="1">'
            f"if(!window.xy){{{safe_js};window.xy=xy;}}"
            "if(window.__kaptorSyncXyCharts){window.__kaptorSyncXyCharts();}"
            "</script>"
        )

    def card_html(
        self,
        target: VizTarget,
        chart_id: str = "kaptor-viz-chart",
        *,
        db: str | None = None,
        include_bundle: bool = False,
    ) -> str:
        r"""Render one chart as an embeddable HTML card wired to `docs/javascripts/xy-mount.js`."""
        ch = self.chart(target, db=db)
        spec, blob = ch.figure().build_payload()
        escaped_spec = html.escape(json.dumps(spec, separators=(",", ":")), quote=True)
        b64_blob = base64.b64encode(blob).decode("ascii")
        card = (
            '<div class="kaptor-xy-card">'
            f'<div id="{html.escape(chart_id, quote=True)}" class="kaptor-xy-chart" '
            f'data-xy-spec="{escaped_spec}" data-xy-blob="{b64_blob}"></div>'
            "</div>"
        )
        return f"{card}\n{self.runtime_script_html()}" if include_bundle else card

    def to_html(self, target: VizTarget, path: str | Path | None = None) -> str:
        r"""Render a standalone tabbed HTML viewer containing all charts and the `xy` runtime."""
        built = self.charts(target)
        keys = list(built)
        tabs_html = "".join(
            f'<button type="button" class="kaptor-tab{" active" if i == 0 else ""}" '
            f'data-tab="{html.escape(k, quote=True)}">{html.escape(k)}</button>'
            for i, k in enumerate(keys)
        )
        panels: list[str] = []
        for i, k in enumerate(keys):
            spec, blob = built[k].figure().build_payload()
            esc = html.escape(json.dumps(spec, separators=(",", ":")), quote=True)
            b64 = base64.b64encode(blob).decode("ascii")
            panels.append(
                f'<div class="kaptor-panel{" active" if i == 0 else ""}" data-panel="{html.escape(k, quote=True)}">'
                f'<div class="kaptor-xy-card"><div class="kaptor-xy-chart" '
                f'data-xy-spec="{esc}" data-xy-blob="{b64}"></div></div></div>'
            )
        heading = html.escape(self.title or "kaptor locus viewer")
        favicon_b64 = base64.b64encode(self._FAVICON_SVG.encode("utf-8")).decode("ascii")
        runtime = self.runtime_script_html()
        doc = (
            f'<!DOCTYPE html><html lang="en" data-theme="{html.escape(self.theme, quote=True)}"><head>'
            f'<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,{favicon_b64}">'
            f"<title>{heading}</title><style>{self._VIEWER_CSS}</style></head><body>"
            f'<header class="kaptor-hud"><div class="kaptor-brand">{self._BRAND_ICON_SVG}'
            f'<span class="kaptor-badge">kaptor viz</span>'
            f'<span>{heading}</span></div><nav class="kaptor-tabs">{tabs_html}</nav></header>'
            f'<main class="kaptor-stage">{"".join(panels)}</main>'
            f"{runtime}"
            "<script>(()=>{const views=new Map();"
            "function dec(b){const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u.buffer;}"
            "function mountVisible(){if(!window.xy||!window.xy.renderStandalone)return;"
            "document.querySelectorAll('.kaptor-panel.active .kaptor-xy-chart').forEach(el=>{"
            "if(views.has(el))return;const sp=JSON.parse(el.dataset.xySpec||'{}');"
            "views.set(el,window.xy.renderStandalone(el,sp,dec(el.dataset.xyBlob||'')));});}"
            "document.querySelectorAll('.kaptor-tab').forEach(btn=>btn.addEventListener('click',()=>{"
            "const k=btn.dataset.tab;document.querySelectorAll('.kaptor-tab').forEach(b=>b.classList.toggle('active',b.dataset.tab===k));"
            "document.querySelectorAll('.kaptor-panel').forEach(p=>p.classList.toggle('active',p.dataset.panel===k));mountVisible();}));"
            "mountVisible();if(location.protocol.startsWith('http')){try{navigator.sendBeacon('/__kaptor_ready','1');}catch(_){}}"
            "})();</script></body></html>"
        )
        if path is not None:
            out_p = Path(path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(doc, encoding="utf-8")
        return doc

    def export(
        self,
        target: VizTarget,
        output: str | Path,
        *,
        db: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        r"""Write `.html`, `.svg`, or `.png` output for `target` and return a structured summary."""
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_p.suffix.lower()
        built = self.charts(target)
        if suffix in (".html", ".htm"):
            doc = self.to_html(target, out_p)
            size_b = len(doc.encode("utf-8"))
        elif suffix == ".svg":
            ch = self.chart(target, db=db)
            svg = ch.to_svg(str(out_p), width=width, height=height)
            size_b = len(svg.encode("utf-8"))
        elif suffix == ".png":
            ch = self.chart(target, db=db)
            png = ch.to_png(str(out_p), width=width, height=height)
            size_b = len(png)
        else:
            raise ValueError(f"Unsupported visualization export format {suffix!r}; choose .html, .svg, or .png.")
        return {
            "output": str(out_p),
            "format": suffix.lstrip("."),
            "schemes": list(built),
            "size_bytes": int(size_b),
        }

    def serve(
        self,
        target: VizTarget,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        open_browser: bool = True,
        wait_ready_s: float = 0.0,
    ) -> tuple[str, _VizHttpServer]:
        r"""Serve the standalone interactive viewer over localhost HTTP and return `(url, server)`."""
        html_bytes = self.to_html(target).encode("utf-8")
        server = _VizHttpServer((host, port), html_bytes)
        actual_port = int(server.server_address[1])
        url = f"http://{host}:{actual_port}/"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        if open_browser:
            webbrowser.open(url)
        if wait_ready_s > 0.0:
            deadline = time.monotonic() + wait_ready_s
            while time.monotonic() < deadline and not server.ready_event.is_set():
                server.ready_event.wait(timeout=min(0.1, max(0.0, deadline - time.monotonic())))
        return url, server
