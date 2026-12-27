r"""Command-line interface for kaptor powered by [pyclio](https://github.com/tomdstanton/clio).

Provides composable one-stream-in, one-stream-out `.bacz` pipeline subcommands registered on
[`App.CLI`][kaptor.cli.App]:

- [`Db`][kaptor.cli.Db] (`kaptor db`): manage the `~/.kaptor/databases.bacz` reference store
  (`list`/`ls`, `add`/`install`, `update`, `remove`/`rm`, `reset`, `info`).
- [`Screen`][kaptor.cli.Screen] (`kaptor screen`): Stage-1 Bloom sieving and uncapped seed screening
  emitting `ScreenHits` `.bacz`.
- [`Type`][kaptor.cli.Type] (`kaptor type`): Stage-2 competitive deconvolution and physical QC
  emitting `LocusCalls` `.bacz`.
- [`Assemble`][kaptor.cli.Assemble] (`kaptor assemble`): Stage-3 targeted bidirected cDBG/mDBG
  assembly emitting `LocusAssemblies` `.bacz`.
- [`Tsv`][kaptor.cli.Tsv] (`kaptor tsv`): export one or more `.bacz` archives to TSV/CSV or
  `stdout`.
- [`Info`][kaptor.cli.Info] (`kaptor info`): display package metadata and version details.
"""

import sys
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Never, final

from baclib.io.auto import BioIO
from baclib.math.decomposition import DirichletModel
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, SeederAssembler
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import SyncmerSeeder
from clio.agent import AgentResult
from clio.arg import Arg
from clio.cli import Cli, PackageMeta
from clio.color import Colors
from clio.command import Command, CommandGroup

from kaptor.assemble import LocusAssembler
from kaptor.db import DatabaseManager, Databases
from kaptor.pipeline import KaptorPipeline, ReadIngestor, StageEvent
from kaptor.screen import ReadScreener
from kaptor.tsv import KaptorTsv
from kaptor.typing import LocusTyper


@final
class _CliShared:
    r"""Shared CLI helpers for `stdout`/TTY checks, `stderr` spinners, and verbose summaries."""

    DEFAULT_ASSEMBLER: ClassVar[Assembler] = Assembler(
        k=31, min_count=2, min_base_qual=10, max_tip_len=62, max_bubble_len=124
    )
    DEFAULT_MDBG: ClassVar[SeederAssembler] = SeederAssembler(
        k=5,
        seeder=SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, s=4, canonical=True),
        min_count=2,
        min_depth=2.0,
        max_tip_len=1500,
        max_bubble_len=1500,
    )
    INTERLEAVED_MAP: ClassVar[dict[str, bool | Literal["auto"]]] = {
        "auto": "auto",
        "true": True,
        "false": False,
    }

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        raise TypeError("_CliShared is a static namespace and cannot be instantiated.")

    @staticmethod
    def is_stdout(path: Path) -> bool:
        return ReadIngestor.is_stdout(path)

    @staticmethod
    def resolve_inputs(cmd: Command, inputs: Sequence[Path], long_reads: Path | None) -> tuple[Path, ...]:
        ReadIngestor.validate_single_stdin(inputs, long_reads)
        if inputs:
            return tuple(inputs)
        if long_reads is not None:
            return ()
        cmd.guard_tty("stdin", "-", label="inputs")
        return (Path("-"),)

    @staticmethod
    def is_json_capture() -> bool:
        return AgentResult._ACTIVE_MESSAGE_SINK.get() is not None

    @staticmethod
    def emit_stage(cli: Cli | None, stage: StageEvent) -> None:
        if cli is not None:
            metrics_str = ", ".join(f"{k}={v}" for k, v in stage.metrics.items())
            cli.msg(f"  {Colors.cyan(stage.stage):<14} {stage.elapsed_s * 1000:7.1f} ms  ({metrics_str})")

    @staticmethod
    def emit_box(cli: Cli | None, title: str, lines: Sequence[str], *, enabled: bool) -> None:
        if enabled and cli is not None:
            cli.msg(Colors.box("\n".join(lines), title=title))

    @classmethod
    @contextmanager
    def live_status(
        cls,
        cli: Cli | None,
        initial: str,
        *,
        is_verbose: bool,
        is_stdout: bool = False,
    ) -> Generator[tuple[Callable[[str], None] | None, Callable[[StageEvent], None] | None]]:
        use_spinner = (
            cli is not None
            and not is_stdout
            and not cli.agent_mode
            and not cls.is_json_capture()
            and hasattr(sys.stderr, "isatty")
            and sys.stderr.isatty()
        )
        if not use_spinner:
            yield None, (lambda ev: cls.emit_stage(cli, ev)) if is_verbose else None
            return
        assert cli is not None
        with cli.spinner(initial) as sp:

            def _on_stage(ev: StageEvent) -> None:
                if is_verbose:
                    sys.stderr.write("\r\033[2K")
                    sys.stderr.flush()
                    cls.emit_stage(cli, ev)
                sp.update(f"{ev.stage} · complete")

            yield sp.update, _on_stage

    @staticmethod
    def resolve_dbs(db: Sequence[str], store: Path | None) -> Databases:
        return DatabaseManager.resolve(list(db) if db else None, store_path=store)


@final
class DbList(Command):
    r"""List installed and available databases in one unified status table."""

    name = "list"
    aliases = ("ls",)

    def __call__(
        self,
        *,
        installed: Annotated[bool, Arg(help="Show only databases installed in `databases.bacz`.")] = False,
        available: Annotated[bool, Arg(help="Show only registered databases not yet installed.")] = False,
        store: Annotated[
            Path | None,
            Arg(help="Optional `databases.bacz` archive path overriding `$KAPTOR_DB`."),
        ] = None,
    ) -> list[dict[str, Any]]:
        r"""Inspect installed and registered databases via columnar metadata reads."""
        rows = DatabaseManager.status_table(store_path=store, installed_only=installed, available_only=available)
        if not _CliShared.is_json_capture():
            if not rows:
                print("No databases found.")
            else:
                headers = ("KEYWORD", "STATUS", "VERSION", "LOCI", "TAXON", "ANTIGEN", "SOURCE")
                table = [
                    (
                        row["keyword"],
                        row["status"],
                        row["version"] or "-",
                        str(row["n_loci"]) if row["installed"] else "-",
                        str(row["taxon"]) if row["taxon"] else "-",
                        row["antigen"] or "-",
                        row["source"],
                    )
                    for row in rows
                ]
                widths = [max(len(headers[c]), *(len(r[c]) for r in table)) for c in range(len(headers))]
                print("  ".join(headers[c].ljust(widths[c]) for c in range(len(headers))))
                for r in table:
                    print("  ".join(r[c].ljust(widths[c]) for c in range(len(headers))))
        return rows


@final
class DbAdd(Command):
    r"""Install official database keywords, local `.gbk`/`.bacz` files, or GitHub `owner/repo/db[@branch]` specs."""

    name = "add"
    aliases = ("install",)

    def __call__(
        self,
        targets: Annotated[
            tuple[str, ...] | list[str],
            Arg(positional=True, help="Keyword(s), `all`, `.gbk`/`.bacz` path(s), or `owner/repo/db[@branch]`."),
        ] = ("all",),
        *,
        branch: Annotated[str, Arg(short="-b", help="Git branch for remote `owner/repo/db` specs.")] = "main",
        force: Annotated[bool, Arg(help="Re-download and recompile even when already up-to-date.")] = False,
        store: Annotated[Path | None, Arg(help="Target `databases.bacz` archive path.")] = None,
    ) -> dict[str, Any]:
        r"""Compile and atomically upsert databases into `databases.bacz`."""
        t0 = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose
        with _CliShared.live_status(self.cli, "db add · fetching and compiling databases...", is_verbose=is_verbose):
            added = DatabaseManager.add_specs(list(targets), branch=branch, store_path=store, force=force)
        summary = {
            "store": str(DatabaseManager.default_path(store)),
            "added": [bytes(k).decode("utf-8") for k in added.keywords.tolist()],
            "installed": DatabaseManager.installed(store_path=store),
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
        if self.cli is not None and not _CliShared.is_json_capture():
            self.cli.msg(
                f"Updated {summary['store']} (added={summary['added'] or 'none'}, installed={len(summary['installed'])})"
            )
        return summary


@final
class DbUpdate(Command):
    r"""Check installed databases against upstream TOML versions and upsert newer releases."""

    name = "update"

    def __call__(
        self,
        keywords: Annotated[
            tuple[str, ...] | list[str],
            Arg(positional=True, help="Installed keyword(s) to update."),
        ] = ("all",),
        *,
        force: Annotated[bool, Arg(help="Re-download and recompile even when already up-to-date.")] = False,
        store: Annotated[Path | None, Arg(help="Target `databases.bacz` archive path.")] = None,
    ) -> dict[str, Any]:
        r"""Update installed databases inside `databases.bacz`."""
        t0 = time.perf_counter()
        is_verbose = self.cli is not None and self.cli.verbose
        with _CliShared.live_status(self.cli, "db update · checking upstream versions...", is_verbose=is_verbose):
            updated = DatabaseManager.update(list(keywords), store_path=store, force=force)
        summary = {
            "store": str(DatabaseManager.default_path(store)),
            "updated": [bytes(k).decode("utf-8") for k in updated.keywords.tolist()],
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
        if self.cli is not None and not _CliShared.is_json_capture():
            self.cli.msg(f"Updated {summary['updated'] or '0 databases (already up-to-date)'}.")
        return summary


@final
class DbRemove(Command):
    r"""Remove installed database keyword(s) from `databases.bacz` (or `--all` to wipe the archive)."""

    name = "remove"
    aliases = ("rm",)

    def __call__(
        self,
        keywords: Annotated[
            tuple[str, ...] | list[str],
            Arg(positional=True, help="Installed database keyword(s) to remove."),
        ] = (),
        *,
        all_dbs: Annotated[bool, Arg(short="--all", help="Delete the entire `databases.bacz` archive.")] = False,
        store: Annotated[Path | None, Arg(help="Target `databases.bacz` archive path.")] = None,
    ) -> dict[str, Any]:
        r"""Remove database entries by keyword or wipe the archive."""
        remaining = DatabaseManager.remove(list(keywords), all_dbs=all_dbs, store_path=store)
        summary = {
            "store": str(DatabaseManager.default_path(store)),
            "installed": [bytes(k).decode("utf-8") for k in remaining.keywords.tolist()],
        }
        if self.cli is not None and not _CliShared.is_json_capture():
            self.cli.msg(f"Store {summary['store']} now has {len(summary['installed'])} installed database(s).")
        return summary


@final
class DbReset(Command):
    r"""Delete the local `databases.bacz` archive."""

    name = "reset"

    def __call__(
        self,
        *,
        store: Annotated[Path | None, Arg(help="Target `databases.bacz` archive path.")] = None,
    ) -> dict[str, Any]:
        r"""Remove the local database archive file."""
        path = DatabaseManager.default_path(store)
        DatabaseManager.reset(store_path=path)
        if self.cli is not None and not _CliShared.is_json_capture():
            self.cli.msg(f"Removed {path}.")
        return {"store": str(path), "removed": True}


@final
class DbInfo(Command):
    r"""Display detailed metadata, thresholds, DOIs, and locus counts for installed databases."""

    name = "info"

    def __call__(
        self,
        keywords: Annotated[
            tuple[str, ...] | list[str],
            Arg(positional=True, help="Optional subset of installed keywords to display."),
        ] = (),
        *,
        store: Annotated[Path | None, Arg(help="Target `databases.bacz` archive path.")] = None,
    ) -> list[dict[str, Any]]:
        r"""Inspect detailed metadata rows for installed or requested databases."""
        rows = DatabaseManager.metadata_table(store_path=store)
        if keywords:
            wanted = set(keywords)
            rows = [row for row in rows if row["keyword"] in wanted]
        if not _CliShared.is_json_capture():
            if not rows:
                print("No matching installed databases.")
            for row in rows:
                print(
                    f"{row['keyword']}  ({row['name']} v{row['version']})\n"
                    f"  organism={row['organism']}  taxon={row['taxon']}  antigen={row['antigen']}  "
                    f"loci={row['n_loci']}  id_threshold={row['id_threshold']}%\n"
                    f"  source=https://github.com/{row['owner']}/{row['repo']}/tree/{row['branch']}  "
                    f"dois={', '.join(row['doi']) if row['doi'] else '-'}"
                )
        return rows


@final
class Db(CommandGroup):
    r"""Manage single-archive `~/.kaptor/databases.bacz` reference databases."""

    name = "db"
    subcommands = (DbList, DbAdd, DbUpdate, DbRemove, DbReset, DbInfo)


@final
class Screen(Command):
    r"""Stage 1: Bloom-sieve reads and shortlist candidate loci into a `ScreenHits` `.bacz` stream."""

    name = "screen"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(positional=True, block_tty="stdin", help="FASTQ `R1 [R2]`, `.bacz` `Reads`, or `-` for stdin."),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Stage-1 `ScreenHits` `.bacz` path, or `-` for stdout.",
            ),
        ] = Path("-"),
        long: Annotated[
            Path | None,
            Arg(
                group="Inputs",
                block_tty="stdin",
                help="Optional long-read FASTQ, FASTA, or `.bacz` input (standalone or hybrid).",
            ),
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"],
            Arg(group="Inputs", help="Single-file interleaved paired-end detection mode."),
        ] = "auto",
        db: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-d", group="Databases", help="Database keyword(s), `.gbk`, or `.bacz` archive to search."),
        ] = (),
        store: Annotated[Path | None, Arg(group="Databases", help="Override `databases.bacz` store path.")] = None,
        sample: Annotated[str | None, Arg(short="-s", group="Inputs", help="Explicit sample identifier.")] = None,
        solver: Annotated[
            Literal["em", "vb"],
            Arg(group="Screening", help="Stage-1 sparse deconvolution solver."),
        ] = "em",
    ) -> dict[str, Any]:
        r"""Run Stage-1 Bloom sieving and screening and stream `ScreenHits` `.bacz` to `output`."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_inputs(self, inputs, long)
        is_verbose = self.cli is not None and self.cli.verbose
        eff_solver: DirichletModel.Solver = solver
        dbs = _CliShared.resolve_dbs(db, store)
        pipe = KaptorPipeline(dbs=dbs, screener=ReadScreener(solver=eff_solver))
        with _CliShared.live_status(
            self.cli,
            "screen · sieving and screening reads...",
            is_verbose=is_verbose,
            is_stdout=_CliShared.is_stdout(output),
        ) as (on_prog, on_stg):
            hits = pipe.run_screen(
                eff_inputs,
                long_reads=long,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                on_stage=on_stg,
            )
            if on_prog is not None:
                on_prog(f"saving · writing {output}...")
            size_bytes = BioIO.write(output, hits, fmt="bacz")
        summary = {
            "n_candidates": len(hits),
            "n_reads": len(hits.reads),
            "n_queries": hits.n_queries,
            "n_mapped": hits.n_mapped,
            "output": str(output),
            "size_bytes": size_bytes,
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "kaptor screen",
            [
                f"Candidates : {summary['n_candidates']:,} (mapped={summary['n_mapped']:,} / {summary['n_queries']:,})",
                f"Reads      : {summary['n_reads']:,} sieved",
                f"Archive    : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed    : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Type(Command):
    r"""Stage 2: Type and deconvolve surface loci into a `LocusCalls` `.bacz` stream."""

    name = "type"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="Stage-1 `ScreenHits` `.bacz`, `Reads` `.bacz`, FASTQ `R1 [R2]`, or `-` for stdin.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Stage-2 `LocusCalls` `.bacz` path, or `-` for stdout.",
            ),
        ] = Path("-"),
        long: Annotated[
            Path | None,
            Arg(
                group="Inputs",
                block_tty="stdin",
                help="Optional long-read FASTQ, FASTA, or `.bacz` input (standalone or hybrid).",
            ),
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"],
            Arg(group="Inputs", help="Single-file interleaved paired-end detection mode."),
        ] = "auto",
        db: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-d", group="Databases", help="Database keyword(s), `.gbk`, or `.bacz` archive to search."),
        ] = (),
        store: Annotated[Path | None, Arg(group="Databases", help="Override `databases.bacz` store path.")] = None,
        sample: Annotated[str | None, Arg(short="-s", group="Inputs", help="Explicit sample identifier.")] = None,
        solver: Annotated[
            Literal["em", "vb"],
            Arg(group="Typing", help="Competitive deconvolution solver."),
        ] = "em",
        min_completeness: Annotated[
            float, Arg(group="Typing", help="Minimum expected-gene completeness for `Typeable`.")
        ] = 0.5,
        min_depth: Annotated[float, Arg(group="Typing", help="Minimum mean sequencing depth to retain a call.")] = 1.0,
        allow_below_threshold: Annotated[
            bool, Arg(group="Typing", help="Allow expected genes below `id_threshold` to remain `Typeable`.")
        ] = False,
    ) -> dict[str, Any]:
        r"""Run Stage-2 competitive typing/deconvolution and stream `LocusCalls` `.bacz` to `output`."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_inputs(self, inputs, long)
        is_verbose = self.cli is not None and self.cli.verbose
        eff_solver: DirichletModel.Solver = solver
        dbs = _CliShared.resolve_dbs(db, store)
        typer = LocusTyper(
            solver=eff_solver,
            min_completeness=min_completeness,
            min_depth=min_depth,
            allow_below_threshold=allow_below_threshold,
        )
        pipe = KaptorPipeline(dbs=dbs, screener=typer.screener, typer=typer)
        with _CliShared.live_status(
            self.cli,
            "type · deconvolving and typing surface loci...",
            is_verbose=is_verbose,
            is_stdout=_CliShared.is_stdout(output),
        ) as (on_prog, on_stg):
            calls = pipe.run_type(
                eff_inputs,
                long_reads=long,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                on_stage=on_stg,
            )
            if on_prog is not None:
                on_prog(f"saving · writing {output}...")
            size_bytes = BioIO.write(output, calls, fmt="bacz")
        summary = {
            "sample": bytes(calls.samples[0]).decode("utf-8")
            if len(calls) > 0
            else (sample or ReadIngestor.infer_sample_name(eff_inputs, fallback=long).decode("utf-8")),
            "n_calls": len(calls),
            "n_recruited_reads": len(calls.recruited_reads),
            "calls": [
                {
                    "db": bytes(calls.db_keywords[i]).decode("utf-8"),
                    "locus": bytes(calls.loci[i]).decode("utf-8"),
                    "type": bytes(calls.types[i]).decode("utf-8"),
                    "typeable": bool(calls.typeable[i]),
                    "problems": bytes(calls.problem_symbols[i]).decode("utf-8"),
                    "depth": round(float(calls.depths[i]), 2),
                    "scheme_proportion": round(float(calls.scheme_proportions[i]), 4),
                    "sample_proportion": round(float(calls.sample_proportions[i]), 4),
                    "completeness": round(float(calls.completeness[i]), 4),
                    "identity": round(float(calls.percent_identities[i]), 2),
                }
                for i in range(len(calls))
            ],
            "output": str(output),
            "size_bytes": size_bytes,
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "kaptor type",
            [
                f"Sample    : {summary['sample']} ({summary['n_calls']:,} call(s))",
                f"Recruited : {summary['n_recruited_reads']:,} reads",
                f"Archive   : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed   : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Assemble(Command):
    r"""Stage 3: Assemble recruited locus templates into a `LocusAssemblies` `.bacz` graph stream."""

    name = "assemble"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="Stage-2 `LocusCalls` `.bacz`, Stage-1 `ScreenHits` `.bacz`, FASTQ `R1 [R2]`, or `-` for stdin.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Stage-3 `LocusAssemblies` `.bacz` path, or `-` for stdout.",
            ),
        ] = Path("-"),
        mode: Annotated[
            Literal["auto", "short", "long"],
            Arg(group="Assembly", help="Assembly regime selecting short-read cDBG or long-read mDBG."),
        ] = "auto",
        assembler: Annotated[Assembler, Arg(group="Short-Read cDBG Assembly")] = _CliShared.DEFAULT_ASSEMBLER,
        mdbg: Annotated[SeederAssembler, Arg(prefix="mdbg", group="Long-Read mDBG Assembly")] = _CliShared.DEFAULT_MDBG,
        long: Annotated[
            Path | None,
            Arg(
                group="Inputs",
                block_tty="stdin",
                help="Optional long-read FASTQ, FASTA, or `.bacz` input when starting from raw reads.",
            ),
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"],
            Arg(group="Inputs", help="Single-file interleaved paired-end detection mode."),
        ] = "auto",
        db: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-d", group="Databases", help="Database spec(s) used only when running from raw reads/screen."),
        ] = (),
        store: Annotated[Path | None, Arg(group="Databases", help="Override `databases.bacz` store path.")] = None,
        sample: Annotated[str | None, Arg(short="-s", group="Inputs", help="Explicit sample identifier.")] = None,
    ) -> dict[str, Any]:
        r"""Run Stage-3 targeted bidirected cDBG/mDBG assembly and stream `LocusAssemblies` `.bacz` to `output`."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_inputs(self, inputs, long)
        is_verbose = self.cli is not None and self.cli.verbose
        pipe = KaptorPipeline(assembler=LocusAssembler(assembler=assembler, mdbg=mdbg, mode=mode))
        with _CliShared.live_status(
            self.cli,
            "assemble · building locus cDBG graphs...",
            is_verbose=is_verbose,
            is_stdout=_CliShared.is_stdout(output),
        ) as (on_prog, on_stg):
            asm = pipe.run_assemble(
                eff_inputs,
                long_reads=long,
                db_resolver=lambda: _CliShared.resolve_dbs(db, store),
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                on_stage=on_stg,
            )
            if on_prog is not None:
                on_prog(f"saving · writing {output}...")
            size_bytes = BioIO.write(output, asm, fmt="bacz")
        summary = {
            "n_loci": len(asm),
            "n_unitigs": asm.total_nodes,
            "n_edges": asm.total_edges,
            "n_walks": len(asm.paths),
            "output": str(output),
            "size_bytes": size_bytes,
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "kaptor assemble",
            [
                f"Loci    : {summary['n_loci']:,} ({summary['n_unitigs']:,} unitigs, {summary['n_edges']:,} edges)",
                f"Walks   : {summary['n_walks']:,}",
                f"Archive : {summary['output']} ({summary['size_bytes']:,} bytes)",
                f"Elapsed : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Tsv(Command):
    r"""Export one or more kaptor `.bacz` archives to a TSV/CSV file or stdout (`-`)."""

    name = "tsv"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="One or more `.bacz` archives (`calls`, `screen`, `assemblies`, `databases`), or `-` for stdin.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                help="Output TSV/CSV path, or `-` for stdout (`.gz`/`.bz2`/`.xz`/`.zst`).",
            ),
        ] = Path("-"),
        table: Annotated[
            str | None,
            Arg(
                short="-t",
                group="Table Selection",
                help="Table view (`calls`, `hits`, `loci`, `unitigs`, `links`, `databases`).",
            ),
        ] = None,
        columns: Annotated[
            list[str] | None,
            Arg(short="-c", group="Formatting", help="Subset or reorder columns (repeatable or comma-separated)."),
        ] = None,
        sep: Annotated[
            str | None,
            Arg(group="Formatting", help="Column delimiter (defaults to tab, or `,` for `.csv` outputs)."),
        ] = None,
        no_header: Annotated[bool, Arg(group="Formatting", help="Omit the header line.")] = False,
        precision: Annotated[int, Arg(group="Formatting", help="Decimal places for float columns (0-15).")] = 6,
        na: Annotated[str, Arg(group="Formatting", help="Placeholder for missing or NaN values.")] = "NA",
    ) -> dict[str, Any]:
        r"""Detect the `.bacz` batch type and stream rows across all inputs under one header."""
        eff_inputs = _CliShared.resolve_inputs(self, inputs, None)
        is_stdout = _CliShared.is_stdout(output)
        is_verbose = self.cli is not None and self.cli.verbose and not is_stdout
        if is_stdout:
            return KaptorTsv.export(
                eff_inputs,
                "-",
                table=table,
                columns=columns,
                header=not no_header,
                sep=sep,
                na_rep=na,
                float_precision=precision,
            )
        with _CliShared.live_status(self.cli, "tsv · exporting...", is_verbose=is_verbose):
            summary = KaptorTsv.export(
                eff_inputs,
                output,
                table=table,
                columns=columns,
                header=not no_header,
                sep=sep,
                na_rep=na,
                float_precision=precision,
            )
        _CliShared.emit_box(
            self.cli,
            "kaptor tsv",
            [
                f"Inputs  : {summary['n_inputs']:,} archive(s)",
                f"Table   : {summary['batch_type']}.{summary['table']} ({len(summary['columns'])} cols)",
                f"Output  : {summary['output']} ({summary['bytes_written']:,} B)",
                f"Elapsed : {summary['elapsed_s']:.3f} s",
            ],
            enabled=is_verbose,
        )
        return summary


@final
class Info(Command):
    r"""Display kaptor package metadata and version information."""

    name = "info"

    def __call__(self) -> dict[str, Any]:
        r"""Display and return resolved distribution metadata."""
        return PackageMeta.emit("kaptor", summary="Read-based surface-locus typing and mixture deconvolution.")


@final
class App:
    r"""Static CLI entrypoint namespace for kaptor.

    Attributes:
        CLI: Configured `Cli` application registering the kaptor subcommands.
    """

    CLI: ClassVar[Cli] = Cli(
        prog="kaptor",
        description="API-first Python library and CLI tool for read-based surface-locus typing and mixture deconvolution.",
        commands=[Db, Screen, Type, Assemble, Tsv, Info],
        enable_agent_flags=True,
        examples=(
            "```bash\n"
            "# Install official databases into a single ~/.kaptor/databases.bacz archive\n"
            "kaptor db add kpsc_k kpsc_o\n\n"
            "# Full 3-stage UNIX pipe (one .bacz stream in, one .bacz stream out)\n"
            "kaptor screen sample_R1.fastq.gz sample_R2.fastq.gz \\\n"
            "  | tee screen.bacz \\\n"
            "  | kaptor type | tee calls.bacz \\\n"
            "  | kaptor assemble > assemblies.bacz\n\n"
            "# Export one or more .bacz archives directly to tidy TSV or CSV\n"
            "kaptor type SRR6307304.fastq.gz | kaptor tsv > calls.tsv\n"
            "kaptor tsv runs/*.bacz -o cohort.tsv.zst\n"
            "```"
        ),
        sections={
            "notes": (
                "Every analysis stage (`screen`, `type`, `assemble`) reads from positional `R1 [R2]` or `stdin` "
                "and streams `.bacz` to `stdout` when piped, while refusing to write binary `.bacz` "
                "to an interactive terminal if `-o` is omitted. `kaptor tsv` exports one or more `.bacz` "
                "archives directly to TSV/CSV or `stdout`."
            ),
            "tips": (
                "Pass `--json` for structured output, `--dry-run` to validate arguments before running, "
                "or `--schema` / `--help-md` / `--skill` for machine-readable CLI specifications."
            ),
        },
    )

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        r"""Prevent instantiation of static CLI namespace."""
        raise TypeError(f"{cls.__name__} is a static CLI namespace and cannot be instantiated.")

    @classmethod
    def main(cls, argv: Sequence[str] | None = None) -> None:
        r"""Execute the kaptor CLI entrypoint."""
        cls.CLI.run(argv)


if __name__ == "__main__":
    App.main()
