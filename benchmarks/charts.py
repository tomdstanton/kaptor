"""Build interactive `xy` charts and pure-Python Markdown tables from `docs/assets/benchmarks/` `.tsv` files."""

import base64
import csv
import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, final

import xy
from baclib.io.auto import BioIO

from kaptor.viz.compare import LocusComparisons
from kaptor.viz.plot import Visualizer


@final
class BenchmarkCharts:
    """Interactive `xy` chart and `.tsv` Markdown table builders consumed by `docs/benchmarks.md`."""

    ASSETS_DIR: ClassVar[Path] = Path(__file__).resolve().parent.parent / "docs" / "assets" / "benchmarks"
    _PLAT_LABELS: ClassVar[tuple[tuple[str, str], ...]] = (
        ("illumina_40x", "Illumina 40x"),
        ("ont_30x", "ONT 30x"),
        ("hybrid_20x_15x", "Hybrid 20x+15x"),
    )
    _STEP_LABELS: ClassVar[dict[str, str]] = {
        "test_benchmark_screen": "Screen",
        "test_benchmark_type_mixture": "Type (Mix)",
        "test_benchmark_assemble": "Assemble",
        "test_benchmark_compare": "Compare",
    }

    @classmethod
    def _load_json(cls, filename: str, assets_dir: Path | None = None) -> dict[str, Any]:
        root = cls.ASSETS_DIR if assets_dir is None else assets_dir
        return json.loads((root / filename).read_text(encoding="utf-8"))

    @classmethod
    def _load_tsv(cls, filename: str, assets_dir: Path | None = None) -> tuple[list[str], list[list[str]]]:
        root = cls.ASSETS_DIR if assets_dir is None else assets_dir
        with (root / filename).open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh, delimiter="\t"))
        return (rows[0], rows[1:]) if rows else ([], [])

    @staticmethod
    def _is_numeric_col(values: Sequence[str]) -> bool:
        seen = False
        for v in values:
            s = v.strip()
            if not s or s == "-":
                continue
            seen = True
            try:
                float(s)
            except ValueError:
                return False
        return seen

    @classmethod
    def render_tsv_md(
        cls,
        filename: str,
        *,
        align: Sequence[str] | None = None,
        assets_dir: Path | None = None,
    ) -> str:
        """Render a committed `.tsv` file directly into a GitHub-Flavored Markdown table (zero pandas/tabulate)."""
        header, rows = cls._load_tsv(filename, assets_dir)
        if not header:
            return ""
        n_cols = len(header)
        if align is None:
            col_align = [
                "right" if cls._is_numeric_col([r[c] for r in rows if c < len(r)]) else "left" for c in range(n_cols)
            ]
        else:
            col_align = list(align)
        sep_map = {"left": ":---", "center": ":---:", "right": "---:"}
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep_map.get(a, ":---") for a in col_align) + " |",
        ]
        for r in rows:
            padded = [r[c] if c < len(r) else "" for c in range(n_cols)]
            lines.append("| " + " | ".join(padded) + " |")
        return "\n".join(lines)

    @staticmethod
    def _live_theme() -> Any:
        return xy.theme(
            background="var(--kaptor-chart-bg, #ffffff)",
            plot_background="var(--kaptor-chart-plot, #f8fafc)",
            grid_color="var(--kaptor-chart-grid, #e2e8f0)",
            axis_color="var(--kaptor-chart-axis, #cbd5e1)",
            text_color="var(--kaptor-chart-text, #334155)",
        )

    @classmethod
    def _render_card(cls, chart: Any, chart_id: str, *, include_bundle: bool = False) -> str:
        spec, blob = chart.figure().build_payload()
        escaped_spec = html.escape(json.dumps(spec, separators=(",", ":")), quote=True)
        b64_blob = base64.b64encode(blob).decode("ascii")
        card = (
            '<div class="kaptor-xy-card">'
            f'<div id="{chart_id}" class="kaptor-xy-chart" '
            f'data-xy-spec="{escaped_spec}" data-xy-blob="{b64_blob}"></div>'
            "</div>"
        )
        return f"{card}\n{Visualizer.runtime_script_html()}" if include_bundle else card

    @classmethod
    def environment_admonition_md(cls, assets_dir: Path | None = None) -> str:
        """Render the run-environment info admonition from committed `summary.json` and `pytest_benchmark.json`."""
        summary = cls._load_json("summary.json", assets_dir)
        bench = cls._load_json("pytest_benchmark.json", assets_dir)
        cpu_brand = str(bench.get("machine_info", {}).get("cpu", {}).get("brand_raw", "")).strip()
        lines = [
            '!!! info "Run Environment"',
            f"    - **Python:** {summary['python_version']}",
            f"    - **Platform:** {summary['platform']}",
        ]
        if cpu_brand:
            lines.append(f"    - **CPU:** {cpu_brand}")
        lines.append(
            f"    - **Reference Store:** {summary['n_databases']} databases ({summary['n_reference_loci']} loci), "
            f"{summary['n_genomes']} circular ground-truth genomes (`tests/data/sim/truth.bacz`)"
        )
        lines.append("    - **Command:** `just bench` (`pytest-benchmark` + `benchmarks/suite.py`)")
        return "\n".join(lines)

    @classmethod
    def platform_accuracy_html(cls, *, include_bundle: bool = True, assets_dir: Path | None = None) -> str:
        """Render grouped locus recall and precision (%) across Illumina 40x, ONT 30x, and Hybrid 20x+15x."""
        summary = cls._load_json("summary.json", assets_dir)
        plats = summary["platforms"]
        labels = [lbl for _, lbl in cls._PLAT_LABELS]
        recalls = [round(float(plats[k]["recall"]) * 100.0, 2) for k, _ in cls._PLAT_LABELS]
        precs = [round(float(plats[k]["precision"]) * 100.0, 2) for k, _ in cls._PLAT_LABELS]
        chart = xy.column_chart(
            xy.column(
                labels,
                [recalls, precs],
                mode="grouped",
                series=["Locus Recall (%)", "Locus Precision (%)"],
                colors=["#06b6d4", "#2563eb"],
                width=0.64,
                corner_radius=4.0,
                opacity=0.92,
            ),
            xy.x_axis(label="Sequencing Platform", grid=False),
            xy.y_axis(label="Accuracy (%, higher is better)", domain=(0.0, 106.0)),
            xy.legend(loc="outside top"),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Single-Isolate Locus Typing Accuracy Across Platforms (8 Circular Genomes, 7 Databases)",
            width="100%",
            height=360,
            navigation=False,
        )
        return cls._render_card(chart, "kaptor-chart-platforms", include_bundle=include_bundle)

    @classmethod
    def depth_titration_html(cls, *, include_bundle: bool = False, assets_dir: Path | None = None) -> str:
        """Render Illumina depth-titration curves (recall, precision, mean completeness) from 5x to 40x."""
        header, rows = cls._load_tsv("depth_titration.tsv", assets_dir)
        idx = {col: i for i, col in enumerate(header)}
        depths = [float(r[idx["depth_x"]]) for r in rows]
        rec = [round(float(r[idx["locus_recall"]]) * 100.0, 2) for r in rows]
        prec = [round(float(r[idx["locus_precision"]]) * 100.0, 2) for r in rows]
        comp = [round(float(r[idx["mean_completeness"]]) * 100.0, 2) for r in rows]
        chart = xy.line_chart(
            xy.line(depths, rec, name="Locus Recall (%)", color="#06b6d4", width=2.5),
            xy.scatter(depths, rec, color="#06b6d4", size=6.0, opacity=1.0),
            xy.line(depths, prec, name="Locus Precision (%)", color="#2563eb", width=2.5),
            xy.scatter(depths, prec, color="#2563eb", size=6.0, opacity=1.0),
            xy.line(depths, comp, name="Mean Completeness (%)", color="#8b5cf6", width=2.2),
            xy.scatter(depths, comp, color="#8b5cf6", size=5.5, opacity=0.95),
            xy.x_axis(label="Illumina Depth (x)", tick_values=depths),
            xy.y_axis(label="Metric (%, higher is better)", domain=(0.0, 106.0)),
            xy.legend(loc="outside top"),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Illumina Depth Titration Across All 8 Circular Truth Genomes (5x–40x)",
            width="100%",
            height=360,
            navigation=False,
        )
        return cls._render_card(chart, "kaptor-chart-titration", include_bundle=include_bundle)

    @classmethod
    def mixture_proportions_html(cls, *, include_bundle: bool = False, assets_dir: Path | None = None) -> str:
        """Render called vs target strain proportion scatter plot against the `y = x` identity line."""
        header, rows = cls._load_tsv("mixtures.tsv", assets_dir)
        idx = {col: i for i, col in enumerate(header)}
        intra_t: list[float] = []
        intra_c: list[float] = []
        cross_t: list[float] = []
        cross_c: list[float] = []
        for r in rows:
            t_maj, c_maj = float(r[idx["target_major"]]), float(r[idx["called_major"]])
            t_min, c_min = float(r[idx["target_minor"]]), float(r[idx["called_minor"]])
            if r[idx["kind"]] == "intra":
                intra_t.extend((t_maj, t_min))
                intra_c.extend((c_maj, c_min))
            else:
                cross_t.extend((t_maj, t_min))
                cross_c.extend((c_maj, c_min))
        chart = xy.chart(
            xy.line([0.0, 1.0], [0.0, 1.0], name="Ideal (y = x)", color="#94a3b8", width=1.6),
            xy.scatter(intra_t, intra_c, name="Intra-group (1:1, 3:1, 9:1)", color="#06b6d4", size=7.5, opacity=0.9),
            xy.scatter(cross_t, cross_c, name="Cross-group (1:1)", color="#2563eb", size=8.0, opacity=0.95),
            xy.x_axis(label="Target Proportion", domain=(0.0, 1.02)),
            xy.y_axis(label="Called Proportion", domain=(0.0, 1.02)),
            xy.legend(loc="outside top"),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Two-Strain Mixture Proportion Recovery (Target vs Called)",
            width="100%",
            height=370,
            navigation=False,
        )
        return cls._render_card(chart, "kaptor-chart-mixtures", include_bundle=include_bundle)

    @classmethod
    def step_runtime_html(cls, *, include_bundle: bool = False, assets_dir: Path | None = None) -> str:
        """Render per-step microbenchmark median runtime (ms) from `step_timings.tsv`."""
        header, rows = cls._load_tsv("step_timings.tsv", assets_dir)
        idx = {col: i for i, col in enumerate(header)}
        labels = [cls._STEP_LABELS.get(r[idx["benchmark"]], r[idx["benchmark"]]) for r in rows]
        medians = [round(float(r[idx["median_ms"]]), 2) for r in rows]
        max_ms = max((*medians, 1.0))
        chart = xy.column_chart(
            xy.column(
                labels,
                medians,
                colors=["#06b6d4"],
                width=0.58,
                corner_radius=4.0,
                opacity=0.92,
                name="Median runtime (ms)",
            ),
            xy.x_axis(label="Engine Stage", grid=False),
            xy.y_axis(label="Median Runtime (ms, lower is better)", domain=(0.0, max_ms * 1.18)),
            xy.legend(show=False),
            xy.tooltip(show=True),
            xy.modebar(show=False),
            cls._live_theme(),
            title="Core Engine Microbenchmark Latency (Median ms)",
            width="100%",
            height=340,
            navigation=False,
        )
        return cls._render_card(chart, "kaptor-chart-steps", include_bundle=include_bundle)

    @classmethod
    def synteny_showcase_html(cls, *, include_bundle: bool = False, assets_dir: Path | None = None) -> str:
        """Render the live `kaptor.viz` synteny showcase from committed `showcase_synteny.bacz` (offline CI-safe)."""
        root = cls.ASSETS_DIR if assets_dir is None else assets_dir
        comp = BioIO.read(root / "showcase_synteny.bacz", LocusComparisons)
        viz = Visualizer(title="Assembled vs Reference Synteny (kpsc_k KL64 & KL1)", height=460)
        return viz.card_html(comp, chart_id="kaptor-chart-synteny", db="kpsc_k", include_bundle=include_bundle)
