r"""Command-line interface for kaptor powered by [pyclio](https://github.com/tomdstanton/clio).

Provides composable commands registered on [`App.CLI`][kaptor.cli.App]:

- [`Db`][kaptor.cli.Db] (`kaptor db`): download, update, list, or remove reference databases.
- [`Screen`][kaptor.cli.Screen] (`kaptor screen`): quickly check reads for candidate loci.
- [`Type`][kaptor.cli.Type] (`kaptor type`): identify K and O antigen loci and strain proportions.
- [`Assemble`][kaptor.cli.Assemble] (`kaptor assemble`): assemble the reads matching each detected locus.
- [`Tsv`][kaptor.cli.Tsv] (`kaptor tsv`): convert `.bacz` result files into TSV or CSV tables.
- [`Info`][kaptor.cli.Info] (`kaptor info`): display installed version and package details.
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
from kaptor.pipeline import KaptorPipeline, ReadIngestor, StepEvent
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
    def emit_step(cli: Cli | None, event: StepEvent) -> None:
        if cli is not None:
            metrics_str = ", ".join(f"{k}={v}" for k, v in event.metrics.items())
            cli.msg(f"  {Colors.cyan(event.step):<14} {event.elapsed_s * 1000:7.1f} ms  ({metrics_str})")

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
    ) -> Generator[tuple[Callable[[str], None] | None, Callable[[StepEvent], None] | None]]:
        use_spinner = (
            cli is not None
            and not is_stdout
            and not cli.agent_mode
            and not cls.is_json_capture()
            and hasattr(sys.stderr, "isatty")
            and sys.stderr.isatty()
        )
        if not use_spinner:
            yield None, (lambda ev: cls.emit_step(cli, ev)) if is_verbose else None
            return
        assert cli is not None
        with cli.spinner(initial) as sp:

            def _on_step(ev: StepEvent) -> None:
                if is_verbose:
                    sys.stderr.write("\r\033[2K")
                    sys.stderr.flush()
                    cls.emit_step(cli, ev)
                sp.update(f"{ev.step} · complete")

            yield sp.update, _on_step

    @staticmethod
    def resolve_dbs(db: Sequence[str], store: Path | None) -> Databases:
        return DatabaseManager.resolve(list(db) if db else None, store_path=store)


@final
class DbList(Command):
    r"""List installed and available reference databases."""

    name = "list"
    aliases = ("ls",)

    def __call__(
        self,
        *,
        installed: Annotated[bool, Arg(help="Show only databases currently installed.")] = False,
        available: Annotated[bool, Arg(help="Show only official databases not yet installed.")] = False,
        store: Annotated[
            Path | None,
            Arg(help="Path to a custom `databases.bacz` file (overrides `$KAPTOR_DB`)."),
        ] = None,
    ) -> list[dict[str, Any]]:
        r"""List installed and official reference databases."""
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
    r"""Download official reference databases, GitHub repositories, or local GenBank files."""

    name = "add"
    aliases = ("install",)

    def __call__(
        self,
        targets: Annotated[
            tuple[str, ...] | list[str],
            Arg(
                positional=True,
                help="Database name(s), `all`, local `.gbk`/`.bacz` file(s), or `owner/repo/db[@branch]`.",
            ),
        ] = ("all",),
        *,
        branch: Annotated[str, Arg(short="-b", help="Git branch for remote `owner/repo/db` databases.")] = "main",
        force: Annotated[bool, Arg(help="Re-download and rebuild even when already up to date.")] = False,
        store: Annotated[Path | None, Arg(help="Path to a custom `databases.bacz` file.")] = None,
    ) -> dict[str, Any]:
        r"""Download and save reference databases into `databases.bacz`."""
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
    r"""Download newer versions of installed reference databases."""

    name = "update"

    def __call__(
        self,
        keywords: Annotated[
            tuple[str, ...] | list[str],
            Arg(positional=True, help="Installed database name(s) to update (default: `all`)."),
        ] = ("all",),
        *,
        force: Annotated[bool, Arg(help="Re-download and rebuild even when already up to date.")] = False,
        store: Annotated[Path | None, Arg(help="Path to a custom `databases.bacz` file.")] = None,
    ) -> dict[str, Any]:
        r"""Check for newer versions and update installed databases."""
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
    r"""Remove installed reference databases by name (or `--all` to remove everything)."""

    name = "remove"
    aliases = ("rm",)

    def __call__(
        self,
        keywords: Annotated[
            tuple[str, ...] | list[str],
            Arg(positional=True, help="Installed database name(s) to remove."),
        ] = (),
        *,
        all_dbs: Annotated[bool, Arg(short="--all", help="Delete the entire `databases.bacz` file.")] = False,
        store: Annotated[Path | None, Arg(help="Path to a custom `databases.bacz` file.")] = None,
    ) -> dict[str, Any]:
        r"""Remove installed databases or delete the database file."""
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
    r"""Delete the local `databases.bacz` reference database file."""

    name = "reset"

    def __call__(
        self,
        *,
        store: Annotated[Path | None, Arg(help="Path to a custom `databases.bacz` file.")] = None,
    ) -> dict[str, Any]:
        r"""Delete the local reference database file."""
        path = DatabaseManager.default_path(store)
        DatabaseManager.reset(store_path=path)
        if self.cli is not None and not _CliShared.is_json_capture():
            self.cli.msg(f"Removed {path}.")
        return {"store": str(path), "removed": True}


@final
class DbInfo(Command):
    r"""Show version, organism, identity cutoff, and citation details for installed databases."""

    name = "info"

    def __call__(
        self,
        keywords: Annotated[
            tuple[str, ...] | list[str],
            Arg(positional=True, help="Optional database name(s) to inspect."),
        ] = (),
        *,
        store: Annotated[Path | None, Arg(help="Path to a custom `databases.bacz` file.")] = None,
    ) -> list[dict[str, Any]]:
        r"""Show detailed metadata for installed reference databases."""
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
    r"""Download, update, list, or remove reference databases."""

    name = "db"
    subcommands = (DbList, DbAdd, DbUpdate, DbRemove, DbReset, DbInfo)


@final
class Screen(Command):
    r"""Quickly check sequencing reads for matching candidate loci."""

    name = "screen"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="Input sequencing reads (`R1 [R2]` FASTQ or `.bacz`), or `-` to read from a pipe.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Output `.bacz` file for candidate matches, or `-` to write to a pipe.",
            ),
        ] = Path("-"),
        long: Annotated[
            Path | None,
            Arg(
                group="Inputs",
                block_tty="stdin",
                help="Optional long-read FASTQ, FASTA, or `.bacz` file (standalone or combined with short reads).",
            ),
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"],
            Arg(group="Inputs", help="Whether a single FASTQ file contains interleaved paired-end reads."),
        ] = "auto",
        db: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-d", group="Databases", help="Database name(s) or `.gbk`/`.bacz` file(s) to search."),
        ] = (),
        store: Annotated[Path | None, Arg(group="Databases", help="Path to a custom `databases.bacz` file.")] = None,
        sample: Annotated[
            str | None, Arg(short="-s", group="Inputs", help="Sample name recorded in the output.")
        ] = None,
        solver: Annotated[
            Literal["em", "vb"],
            Arg(group="Screening", help="Method used to estimate candidate proportions (`em` or `vb`)."),
        ] = "em",
    ) -> dict[str, Any]:
        r"""Pre-filter reads and save candidate locus matches to `output`."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_inputs(self, inputs, long)
        is_verbose = self.cli is not None and self.cli.verbose
        eff_solver: DirichletModel.Solver = solver
        dbs = _CliShared.resolve_dbs(db, store)
        pipe = KaptorPipeline(dbs=dbs, screener=ReadScreener(solver=eff_solver))
        with _CliShared.live_status(
            self.cli,
            "screen · finding candidate loci...",
            is_verbose=is_verbose,
            is_stdout=_CliShared.is_stdout(output),
        ) as (on_prog, on_stp):
            hits = pipe.run_screen(
                eff_inputs,
                long_reads=long,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                on_step=on_stp,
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
    r"""Identify K and O antigen loci and strain proportions directly from sequencing reads."""

    name = "type"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="Input sequencing reads (`R1 [R2]` FASTQ), saved `screen` results (`.bacz`), or `-` to read from a pipe.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Output `.bacz` file for locus calls and matched reads, or `-` to write to a pipe.",
            ),
        ] = Path("-"),
        long: Annotated[
            Path | None,
            Arg(
                group="Inputs",
                block_tty="stdin",
                help="Optional long-read FASTQ, FASTA, or `.bacz` file (standalone or combined with short reads).",
            ),
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"],
            Arg(group="Inputs", help="Whether a single FASTQ file contains interleaved paired-end reads."),
        ] = "auto",
        db: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-d", group="Databases", help="Database name(s) or `.gbk`/`.bacz` file(s) to search."),
        ] = (),
        store: Annotated[Path | None, Arg(group="Databases", help="Path to a custom `databases.bacz` file.")] = None,
        sample: Annotated[
            str | None, Arg(short="-s", group="Inputs", help="Sample name recorded in the output.")
        ] = None,
        solver: Annotated[
            Literal["em", "vb"],
            Arg(group="Typing", help="Method used to estimate mixed-strain proportions (`em` or `vb`)."),
        ] = "em",
        min_completeness: Annotated[
            float,
            Arg(group="Typing", help="Minimum fraction of expected locus genes (0 to 1) required for `Typeable`."),
        ] = 0.5,
        min_depth: Annotated[
            float, Arg(group="Typing", help="Minimum average read depth required to report a call.")
        ] = 1.0,
        allow_below_threshold: Annotated[
            bool,
            Arg(group="Typing", help="Keep calls `Typeable` even when a gene falls below the protein identity cutoff."),
        ] = False,
    ) -> dict[str, Any]:
        r"""Type loci from sequencing reads and save locus calls to `output`."""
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
            "type · typing loci from reads...",
            is_verbose=is_verbose,
            is_stdout=_CliShared.is_stdout(output),
        ) as (on_prog, on_stp):
            calls = pipe.run_type(
                eff_inputs,
                long_reads=long,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                on_step=on_stp,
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
    r"""Assemble the reads matching each detected locus."""

    name = "assemble"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="Saved `type` calls (`.bacz`), `screen` results (`.bacz`), FASTQ `R1 [R2]`, or `-` to read from a pipe.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Output `.bacz` file for assembled locus graphs, or `-` to write to a pipe.",
            ),
        ] = Path("-"),
        mode: Annotated[
            Literal["auto", "short", "long"],
            Arg(group="Assembly", help="Choose short-read or long-read assembly (`auto`, `short`, `long`)."),
        ] = "auto",
        assembler: Annotated[Assembler, Arg(group="Short-Read Assembly")] = _CliShared.DEFAULT_ASSEMBLER,
        mdbg: Annotated[SeederAssembler, Arg(prefix="mdbg", group="Long-Read Assembly")] = _CliShared.DEFAULT_MDBG,
        long: Annotated[
            Path | None,
            Arg(
                group="Inputs",
                block_tty="stdin",
                help="Optional long-read FASTQ, FASTA, or `.bacz` file when starting from raw reads.",
            ),
        ] = None,
        interleaved: Annotated[
            Literal["auto", "true", "false"],
            Arg(group="Inputs", help="Whether a single FASTQ file contains interleaved paired-end reads."),
        ] = "auto",
        db: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-d", group="Databases", help="Database name(s) or files used when starting from raw reads."),
        ] = (),
        store: Annotated[Path | None, Arg(group="Databases", help="Path to a custom `databases.bacz` file.")] = None,
        sample: Annotated[
            str | None, Arg(short="-s", group="Inputs", help="Sample name recorded in the output.")
        ] = None,
    ) -> dict[str, Any]:
        r"""Assemble matched locus reads and save locus assembly graphs to `output`."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_inputs(self, inputs, long)
        is_verbose = self.cli is not None and self.cli.verbose
        pipe = KaptorPipeline(assembler=LocusAssembler(assembler=assembler, mdbg=mdbg, mode=mode))
        with _CliShared.live_status(
            self.cli,
            "assemble · building locus assemblies...",
            is_verbose=is_verbose,
            is_stdout=_CliShared.is_stdout(output),
        ) as (on_prog, on_stp):
            asm = pipe.run_assemble(
                eff_inputs,
                long_reads=long,
                db_resolver=lambda: _CliShared.resolve_dbs(db, store),
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
                on_step=on_stp,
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
    r"""Convert one or more `.bacz` result files into a TSV or CSV table."""

    name = "tsv"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="One or more `.bacz` files (`calls`, `screen`, `assemblies`, `databases`), or `-` to read from a pipe.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                help="Output TSV/CSV file (`.gz`/`.bz2`/`.xz`/`.zst` supported), or `-` to print to stdout.",
            ),
        ] = Path("-"),
        table: Annotated[
            str | None,
            Arg(
                short="-t",
                group="Table Selection",
                help="Table to export (`calls`, `hits`, `loci`, `unitigs`, `links`, `databases`).",
            ),
        ] = None,
        columns: Annotated[
            list[str] | None,
            Arg(
                short="-c", group="Formatting", help="Keep or reorder specific columns (repeatable or comma-separated)."
            ),
        ] = None,
        sep: Annotated[
            str | None,
            Arg(group="Formatting", help="Column delimiter (defaults to tab, or `,` for `.csv` files)."),
        ] = None,
        no_header: Annotated[bool, Arg(group="Formatting", help="Omit the header row.")] = False,
        precision: Annotated[
            int, Arg(group="Formatting", help="Decimal places for floating-point values (0 to 15).")
        ] = 6,
        na: Annotated[str, Arg(group="Formatting", help="Text written for missing or NaN values.")] = "NA",
    ) -> dict[str, Any]:
        r"""Convert one or more matching `.bacz` files into one TSV/CSV table."""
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
    r"""Show installed kaptor version and package details."""

    name = "info"

    def __call__(self) -> dict[str, Any]:
        r"""Display installed kaptor version and package metadata."""
        return PackageMeta.emit("kaptor", summary="Type bacterial K and O antigen loci directly from sequencing reads.")


@final
class App:
    r"""Static CLI entrypoint namespace for kaptor.

    Attributes:
        CLI: Configured `Cli` application registering the kaptor subcommands.
    """

    CLI: ClassVar[Cli] = Cli(
        prog="kaptor",
        description="Type bacterial K and O antigen loci directly from sequencing reads.",
        commands=[Db, Screen, Type, Assemble, Tsv, Info],
        enable_agent_flags=True,
        examples=(
            "```bash\n"
            "# Download all official reference databases once\n"
            "kaptor db add\n\n"
            "# Type paired-end short reads and export a TSV table\n"
            "kaptor type reads_R1.fastq.gz reads_R2.fastq.gz -o calls.bacz --json\n"
            "kaptor tsv calls.bacz -o calls.tsv\n\n"
            "# Combine many sample .bacz files into one cohort table, or pipe directly\n"
            "kaptor tsv runs/*.bacz -o cohort.tsv.zst\n"
            "kaptor type reads_R1.fastq.gz reads_R2.fastq.gz | kaptor tsv > calls.tsv\n\n"
            "# Assemble the reads matching each detected locus\n"
            "kaptor assemble calls.bacz -o assemblies.bacz\n"
            "```"
        ),
        sections={
            "notes": (
                "Commands (`screen`, `type`, `assemble`) accept FASTQ files (`R1 [R2]`), saved `.bacz` files, "
                "or piped input (`-`) and write compact `.bacz` results to `-o` (or stdout when piped, refusing to "
                "print binary data directly to a terminal). `kaptor tsv` converts one or more `.bacz` files into "
                "plain or compressed TSV/CSV tables."
            ),
            "tips": (
                "Pass `--json` to print a structured summary in the terminal, `--dry-run` to validate flags "
                "before running, or `--help-md` for Markdown documentation."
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
