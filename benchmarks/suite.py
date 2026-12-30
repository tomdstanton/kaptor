r"""Deterministic real-DB benchmark runner generating `.tsv`, `summary.json`, and `showcase_synteny.bacz` for docs."""

import csv
import json
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, final

import numpy as np
from baclib.io.auto import BioIO
from baclib.seq.reads.models import Reads
from clio.arg import Arg

from benchmarks.sim import GenomeTruth, GenomeTruths, MixtureSampler
from kaptor.db.manager import DatabaseManager
from kaptor.pipeline import KaptorPipeline, ReadIngestor
from kaptor.typing import LocusCalls
from kaptor.viz.compare import LocusComparator


@final
class BenchmarkSuite:
    r"""Evaluate kaptor on `tests/data/sim/truth.bacz` against all installed databases and write docs assets."""

    TRUTH_PATH: ClassVar[Path] = Path("tests/data/sim/truth.bacz")
    ASSETS_DIR: ClassVar[Path] = Path("docs/assets/benchmarks")
    TITRATION_DEPTHS: ClassVar[tuple[int, ...]] = (5, 10, 15, 20, 30, 40)
    INTRA_RATIOS: ClassVar[tuple[tuple[float, float, str, float, float], ...]] = (
        (20.0, 20.0, "1:1", 0.50, 0.50),
        (30.0, 10.0, "3:1", 0.75, 0.25),
        (36.0, 4.0, "9:1", 0.90, 0.10),
    )

    @staticmethod
    def _expected_pairs(genome: GenomeTruth) -> set[tuple[bytes, bytes]]:
        return {(bytes(c.db_keyword), bytes(c.locus)) for c in genome.calls}

    @staticmethod
    def _format_pairs(pairs: set[tuple[bytes, bytes]]) -> str:
        return ";".join(f"{db.decode()}:{loc.decode()}" for db, loc in sorted(pairs)) or "-"

    @staticmethod
    def _write_tsv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)

    @staticmethod
    def _score_calls(calls: LocusCalls, expected: set[tuple[bytes, bytes]]) -> dict[str, Any]:
        got = {(bytes(c.db_keyword), bytes(c.locus)) for c in calls if c.typeable}
        tp = len(got & expected)
        fp = len(got - expected)
        rec = float(tp) / float(len(expected)) if expected else 1.0
        prec = float(tp) / float(len(got)) if got else (1.0 if not expected else 0.0)
        mean_comp = float(np.mean(calls.completeness)) if len(calls) > 0 else 0.0
        mean_id = float(np.mean(calls.percent_identities)) if len(calls) > 0 else 0.0
        return {
            "got": got,
            "tp": tp,
            "fp": fp,
            "exact": got == expected,
            "recall": rec,
            "precision": prec,
            "mean_completeness": mean_comp,
            "mean_identity": mean_id,
        }

    @classmethod
    def _run_single_isolates(
        cls, truth: GenomeTruths, pipe: KaptorPipeline
    ) -> tuple[list[list[Any]], dict[str, dict[str, float]]]:
        dbs = pipe.dbs
        rows: list[list[Any]] = []
        agg: dict[str, list[int]] = {
            "illumina_40x": [0, 0, 0, 0],
            "ont_30x": [0, 0, 0, 0],
            "hybrid_20x_15x": [0, 0, 0, 0],
        }
        for i in range(len(truth)):
            g = truth[i]
            acc = bytes(g.accession).decode("utf-8")
            grp = bytes(g.group).decode("utf-8")
            exp = cls._expected_pairs(g)
            hyb = Reads.concat(
                [
                    MixtureSampler.sample_genome(g, depth=20.0, long_reads=False, seed=7 + i),
                    MixtureSampler.sample_genome(g, depth=15.0, long_reads=True, seed=17 + i),
                ]
            )
            for plat, raw_reads in (
                ("illumina_40x", g.illumina_reads),
                ("ont_30x", g.ont_reads),
                ("hybrid_20x_15x", hyb),
            ):
                stamped = ReadIngestor.stamp_sample(raw_reads, f"{acc}_{plat}")
                t0 = time.perf_counter()
                calls = pipe.typer(stamped, dbs)
                t_type = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                _ = pipe.assembler(calls)
                t_asm = (time.perf_counter() - t1) * 1000.0
                sc = cls._score_calls(calls, exp)
                agg[plat][0] += sc["tp"]
                agg[plat][1] += len(exp)
                agg[plat][2] += len(sc["got"])
                agg[plat][3] += int(sc["exact"])
                rows.append(
                    [
                        acc,
                        grp,
                        plat,
                        cls._format_pairs(exp),
                        cls._format_pairs(sc["got"]),
                        "true" if sc["exact"] else "false",
                        f"{sc['recall']:.4f}",
                        f"{sc['precision']:.4f}",
                        f"{sc['mean_completeness']:.4f}",
                        f"{sc['mean_identity']:.2f}",
                        f"{t_type:.1f}",
                        f"{t_asm:.1f}",
                    ]
                )
        plat_summary = {
            plat: {
                "recall": round(vals[0] / max(vals[1], 1), 4),
                "precision": round(vals[0] / max(vals[2], 1), 4),
                "exact_genomes": vals[3],
                "n_genomes": len(truth),
            }
            for plat, vals in agg.items()
        }
        return rows, plat_summary

    @classmethod
    def _run_depth_titration(cls, truth: GenomeTruths, pipe: KaptorPipeline) -> list[list[Any]]:
        dbs = pipe.dbs
        rows: list[list[Any]] = []
        for depth in cls.TITRATION_DEPTHS:
            tot_tp = 0
            tot_exp = 0
            tot_got = 0
            exact_g = 0
            comps: list[float] = []
            for i in range(len(truth)):
                g = truth[i]
                exp = cls._expected_pairs(g)
                sub = ReadIngestor.stamp_sample(
                    MixtureSampler.sample_genome(g, depth=float(depth), long_reads=False, seed=300 + depth * 10 + i),
                    f"{bytes(g.accession).decode()}_{depth}x",
                )
                calls = pipe.typer(sub, dbs)
                sc = cls._score_calls(calls, exp)
                tot_tp += sc["tp"]
                tot_exp += len(exp)
                tot_got += len(sc["got"])
                exact_g += int(sc["exact"])
                comps.append(sc["mean_completeness"])
            rows.append(
                [
                    depth,
                    len(truth),
                    exact_g,
                    f"{tot_tp / max(tot_exp, 1):.4f}",
                    f"{tot_tp / max(tot_got, 1):.4f}",
                    f"{float(np.mean(comps)):.4f}",
                ]
            )
        return rows

    @classmethod
    def _run_mixtures(cls, truth: GenomeTruths, pipe: KaptorPipeline) -> tuple[list[list[Any]], float]:
        dbs = pipe.dbs
        rows: list[list[Any]] = []
        errs: list[float] = []

        for grp_b in (b"kpsc", b"kosc", b"ab", b"ecoli_kps"):
            sub = truth[truth.groups == grp_b]
            if len(sub) < 2:
                continue
            g0, g1 = sub[0], sub[1]
            exp0, exp1 = cls._expected_pairs(g0), cls._expected_pairs(g1)
            union = exp0 | exp1
            for d0, d1, ratio, t_maj, t_min in cls.INTRA_RATIOS:
                mixed = ReadIngestor.stamp_sample(
                    MixtureSampler.mix([(g0, d0), (g1, d1)], seed=500 + int(d0)),
                    f"{grp_b.decode()}_{ratio}",
                )
                calls = pipe.typer(mixed, dbs)
                sc = cls._score_calls(calls, union)
                props = {(bytes(c.db_keyword), bytes(c.locus)): float(c.scheme_proportion) for c in calls}
                maj_vals = [props.get(p, 0.0) for p in exp0 - exp1]
                min_vals = [props.get(p, 0.0) for p in exp1 - exp0]
                c_maj = float(np.mean(maj_vals)) if maj_vals else 0.0
                c_min = float(np.mean(min_vals)) if min_vals else 0.0
                ae = 0.5 * (abs(c_maj - t_maj) + abs(c_min - t_min))
                errs.append(ae)
                rows.append(
                    [
                        grp_b.decode(),
                        "intra",
                        ratio,
                        f"{t_maj:.3f}",
                        f"{c_maj:.3f}",
                        f"{t_min:.3f}",
                        f"{c_min:.3f}",
                        f"{ae:.4f}",
                        sc["tp"],
                        len(union),
                        sc["fp"],
                    ]
                )

        cross_specs = (
            ("kpsc_kosc", b"kpsc", 0, b"kosc", 0, 601),
            ("kpsc_ab", b"kpsc", 1, b"ab", 0, 602),
            ("kpsc_ecoli", b"kpsc", 0, b"ecoli_kps", 0, 603),
        )
        for name, grp0, idx0, grp1, idx1, seed in cross_specs:
            sub0 = truth[truth.groups == grp0]
            sub1 = truth[truth.groups == grp1]
            if len(sub0) <= idx0 or len(sub1) <= idx1:
                continue
            g0 = sub0[idx0]
            g1 = sub1[idx1]
            exp0, exp1 = cls._expected_pairs(g0), cls._expected_pairs(g1)
            union = exp0 | exp1
            mixed = ReadIngestor.stamp_sample(MixtureSampler.mix([(g0, 20.0), (g1, 20.0)], seed=seed), name)
            calls = pipe.typer(mixed, dbs)
            sc = cls._score_calls(calls, union)
            props = {(bytes(c.db_keyword), bytes(c.locus)): float(c.sample_proportion) for c in calls}
            c_maj = float(np.mean([props.get(p, 0.0) for p in exp0]))
            c_min = float(np.mean([props.get(p, 0.0) for p in exp1]))
            ae = 0.5 * (abs(c_maj - 0.50) + abs(c_min - 0.50))
            errs.append(ae)
            rows.append(
                [
                    name,
                    "cross",
                    "1:1",
                    "0.500",
                    f"{c_maj:.3f}",
                    "0.500",
                    f"{c_min:.3f}",
                    f"{ae:.4f}",
                    sc["tp"],
                    len(union),
                    sc["fp"],
                ]
            )
        return rows, round(float(np.mean(errs)), 4) if errs else 0.0

    @classmethod
    def _extract_step_timings(cls, assets_dir: Path) -> list[list[Any]]:
        bench_path = assets_dir / "pytest_benchmark.json"
        if not bench_path.is_file():
            return []
        payload = json.loads(bench_path.read_text(encoding="utf-8"))
        rows: list[list[Any]] = []
        for entry in payload.get("benchmarks", ()):
            st = entry["stats"]
            rows.append(
                [
                    str(entry["name"]),
                    f"{float(st['median']) * 1000.0:.2f}",
                    f"{float(st.get('iqr', 0.0)) * 1000.0:.2f}",
                    f"{float(st['mean']) * 1000.0:.2f}",
                    f"{float(st['ops']):.1f}",
                ]
            )
        return rows

    @classmethod
    def _build_showcase_synteny(
        cls,
        truth: GenomeTruths,
        pipe: KaptorPipeline,
        out_path: Path,
        *,
        seed: int = 777,
    ) -> dict[str, int]:
        kpsc = truth[truth.groups == b"kpsc"]
        if len(kpsc) < 2:
            return {"tracks": 0, "genes": 0, "edges": 0}
        dbs_k = pipe.dbs.select("kpsc_k")
        mixed = ReadIngestor.stamp_sample(MixtureSampler.mix([(kpsc[0], 20.0), (kpsc[1], 20.0)], seed=seed), "kpsc_mix")
        calls = pipe.typer(mixed, dbs_k)
        asm = pipe.assembler(calls)
        comp = LocusComparator(auto_ref=True)(asm, dbs_k)
        BioIO.write(out_path, comp, fmt="bacz")
        return {"tracks": len(comp), "genes": len(comp.gene_ids), "edges": len(comp.edges)}

    @classmethod
    def run(
        cls,
        *,
        truth_path: Annotated[Path, Arg(short="-t", help="Input `GenomeTruths` `.bacz` corpus path.")] = TRUTH_PATH,
        assets_dir: Annotated[
            Path, Arg(short="-o", help="Output directory for `.tsv`, `summary.json`, and `showcase_synteny.bacz`.")
        ] = ASSETS_DIR,
        showcase_seed: Annotated[int, Arg(help="Deterministic PRNG seed for the 1:1 `kpsc_mix` synteny showcase.")] = (
            777
        ),
        microbenchmarks: Annotated[
            bool,
            Arg(help="Run `pytest-benchmark` on `benchmarks/test_benchmarks.py` before writing `step_timings.tsv`."),
        ] = True,
    ) -> dict[str, Any]:
        r"""Execute all benchmark evaluations and write `.tsv`, `summary.json`, and `showcase_synteny.bacz`."""
        assets_dir.mkdir(parents=True, exist_ok=True)
        if microbenchmarks:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-n",
                    "0",
                    "benchmarks/test_benchmarks.py",
                    "--benchmark-only",
                    f"--benchmark-json={assets_dir / 'pytest_benchmark.json'}",
                ],
                check=True,
            )
        truth = BioIO.read(truth_path, GenomeTruths)
        dbs = DatabaseManager.resolve()
        _ = dbs.colored_seeds
        pipe = KaptorPipeline(dbs=dbs)

        single_rows, plat_summary = cls._run_single_isolates(truth, pipe)
        cls._write_tsv(
            assets_dir / "single_isolate.tsv",
            (
                "accession",
                "group",
                "platform",
                "expected_loci",
                "called_loci",
                "exact_match",
                "recall",
                "precision",
                "mean_completeness",
                "mean_identity",
                "type_ms",
                "assemble_ms",
            ),
            single_rows,
        )

        titr_rows = cls._run_depth_titration(truth, pipe)
        cls._write_tsv(
            assets_dir / "depth_titration.tsv",
            ("depth_x", "n_genomes", "exact_genomes", "locus_recall", "locus_precision", "mean_completeness"),
            titr_rows,
        )

        mix_rows, mix_mae = cls._run_mixtures(truth, pipe)
        cls._write_tsv(
            assets_dir / "mixtures.tsv",
            (
                "mixture",
                "kind",
                "ratio",
                "target_major",
                "called_major",
                "target_minor",
                "called_minor",
                "abs_error",
                "loci_recalled",
                "loci_expected",
                "false_positives",
            ),
            mix_rows,
        )

        step_rows = cls._extract_step_timings(assets_dir)
        cls._write_tsv(
            assets_dir / "step_timings.tsv",
            ("benchmark", "median_ms", "iqr_ms", "mean_ms", "ops_per_s"),
            step_rows,
        )

        showcase_meta = cls._build_showcase_synteny(
            truth, pipe, assets_dir / "showcase_synteny.bacz", seed=showcase_seed
        )
        summary: dict[str, Any] = {
            "python_version": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "n_genomes": len(truth),
            "n_databases": len(dbs),
            "n_reference_loci": len(dbs.active_loci),
            "platforms": plat_summary,
            "mixture_mae": mix_mae,
            "showcase": showcase_meta,
        }
        (assets_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
