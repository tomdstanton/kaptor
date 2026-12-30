r"""Command-line interface for kaptor powered by [pyclio](https://github.com/tomdstanton/clio).

Provides composable commands registered on [`App.CLI`][kaptor.cli.App]:

- [`Db`][kaptor.cli.Db] (`kaptor db`): download, update, list, or remove reference databases.
- [`Screen`][kaptor.cli.Screen] (`kaptor screen`): quickly check reads for candidate loci.
- [`Type`][kaptor.cli.Type] (`kaptor type`): identify K and O antigen loci and strain proportions.
- [`Assemble`][kaptor.cli.Assemble] (`kaptor assemble`): assemble the reads matching each detected locus.
- [`Compare`][kaptor.cli.Compare] (`kaptor compare`): annotate loci and compute pairwise protein synteny.
- [`Viz`][kaptor.cli.Viz] (`kaptor viz`): render interactive locus gene diagrams and synteny plots (`kaptor[viz]`).
- [`Tsv`][kaptor.cli.Tsv] (`kaptor tsv`): convert `.bacz` result files into TSV tables.
- [`Info`][kaptor.cli.Info] (`kaptor info`): display installed version and package details.
"""

import importlib
import numbers
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Never, final

from baclib.math.decomposition import Deconvolver
from baclib.seq.alphabet import Alphabet
from baclib.seq.assembly import Assembler, SeederAssembler
from baclib.seq.hashing import NtHash2
from baclib.seq.kmers.seeds import SyncmerSeeder
from clio.agent import AgentResult, StreamIO
from clio.arg import Arg
from clio.cli import Cli, PackageMeta
from clio.color import Colors
from clio.command import Command, CommandGroup

from kaptor.assemble import LocusAssembler
from kaptor.db.manager import DatabaseManager
from kaptor.db.models import Databases
from kaptor.events import StepEvent
from kaptor.pipeline import KaptorPipeline, ReadIngestor
from kaptor.screen import ReadScreener
from kaptor.tsv import KaptorTsv, LocusCallsTsvWriter
from kaptor.typing import LocusTyper, TypingProblem
from kaptor.viz.compare import LocusComparator


@final
class _CliShared:
    r"""Shared CLI helpers for `stdout`/TTY checks, `stderr` spinners, and verbose summaries."""

    DEFAULT_SCREEN_DECONVOLVER: ClassVar[Deconvolver] = Deconvolver(solver="em", bic_prune=False)
    DEFAULT_TYPE_DECONVOLVER: ClassVar[Deconvolver] = Deconvolver(solver="em", min_weight=0.01, bic_prune=True)
    DEFAULT_ASSEMBLER: ClassVar[Assembler] = Assembler(
        k=31, min_count=2, min_base_qual=10, max_tip_len=1000, max_bubble_len=1500, max_bubble_depth_ratio=1.0
    )
    DEFAULT_MDBG: ClassVar[SeederAssembler] = SeederAssembler(
        k=5,
        seeder=SyncmerSeeder(alphabet=Alphabet.DNA, hasher=NtHash2, k=13, s=4, canonical=True),
        min_count=2,
        min_depth=2.0,
        max_tip_len=1500,
        max_bubble_len=1500,
        max_bubble_depth_ratio=1.0,
    )
    INTERLEAVED_MAP: ClassVar[dict[str, bool | Literal["auto"]]] = {
        "auto": "auto",
        "true": True,
        "false": False,
    }

    def __new__(cls, *_args: object, **_kwargs: object) -> Never:
        raise TypeError("_CliShared is a static namespace and cannot be instantiated.")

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
    def emit_step(cli: Cli | None, ev: StepEvent, *, prefix: str | None = None) -> None:
        if cli is None:
            return

        def _fmt() -> str:
            label = f"{prefix} · {ev.step}" if prefix else ev.step
            width = 22 if prefix else 18
            dur = f"{ev.elapsed_s * 1000:7.1f} ms" if ev.elapsed_s < 1.0 else f"{ev.elapsed_s:8.2f} s"
            metrics_str = ", ".join(
                f"{k}={int(v):,}" if isinstance(v, numbers.Integral) and not isinstance(v, bool) else f"{k}={v}"
                for k, v in ev.metrics.items()
            )
            suffix = f"  ({metrics_str})" if metrics_str else ""
            return f"  {Colors.cyan(f'{label:<{width}}')} {dur}{suffix}"

        cli.msg(_fmt)

    @staticmethod
    def save_archive(batch: Any, output: Path, on_prog: Callable[[str], None] | None, done_msg: str) -> int:
        if on_prog is not None:
            on_prog(f"saving · writing {output}...")
        size_bytes = ReadIngestor.save_bacz(batch, output)
        if on_prog is not None:
            on_prog(done_msg)
        return size_bytes

    @staticmethod
    def emit_box(cli: Cli | None, title: str, rows: Sequence[tuple[str, str]]) -> None:
        if cli is not None:
            width = max((len(k) for k, _ in rows), default=0)
            cli.msg(lambda: Colors.box("\n".join(f"{k:<{width}} : {v}" for k, v in rows), title=title))

    @classmethod
    def finish_archive(
        cls,
        cli: Cli | None,
        title: str,
        t0: float,
        summary: dict[str, Any],
        rows: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        out = {**summary, "elapsed_s": ReadIngestor.active_elapsed_s(t0)}
        disp_out = "stdout" if ReadIngestor.is_stdout(out["output"]) else out["output"]
        cls.emit_box(
            cli,
            title,
            [
                *rows,
                ("Archive", f"{disp_out} ({out['size_bytes']:,} bytes)"),
                ("Elapsed", f"{out['elapsed_s']:.3f} s"),
            ],
        )
        return out

    @classmethod
    @contextmanager
    def live_status(
        cls,
        cli: Cli | None,
        initial: str,
        *,
        output: Any = None,
        inputs: Any = None,
    ) -> Generator[Callable[[str], None] | None]:
        ReadIngestor.reset_stdin_wait()
        has_in = ReadIngestor.has_stdin(inputs)
        is_piped = ReadIngestor.has_stdout(output) or has_in
        if cli is None:
            with StepEvent.listen(None):
                yield None
            return
        use_spinner = not is_piped and StreamIO.is_interactive("stderr", agent_mode=cli.agent_mode)
        prefix = initial.split(" · ", 1)[0] if is_piped else None
        with cli.spinner(initial, enabled=use_spinner, transient=cli.verbose) as sp:

            def _on_step(ev: StepEvent) -> None:
                sp.update(f"{ev.step} · complete")
                cls.emit_step(cli, ev, prefix=prefix)

            def _on_progress(step: str, total: int | None, unit: str, streaming_stdin: bool) -> Any:
                label = f"  {prefix} · {step}" if prefix else f"  {step}"
                return cli.progress(
                    label,
                    total=total,
                    unit=unit,
                    transient=True,
                    enabled=not (streaming_stdin and has_in),
                )

            with StepEvent.listen(_on_step, progress=_on_progress):
                yield sp.update if use_spinner else None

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
        if not AgentResult.is_capturing():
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
        store_str = str(DatabaseManager.default_path(store))
        with _CliShared.live_status(self.cli, "db add · fetching and compiling databases...") as on_prog:
            added = DatabaseManager.add_specs(list(targets), branch=branch, store_path=store, force=force)
            added_names = [bytes(k).decode("utf-8") for k in added.keywords.tolist()]
            installed = DatabaseManager.installed(store_path=store)
            if on_prog is not None:
                on_prog(f"Added {len(added_names):,} database(s) ({len(installed):,} installed) -> {store_str}")
        summary = {
            "store": store_str,
            "added": added_names,
            "installed": installed,
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "kaptor db add",
            [
                ("Store", summary["store"]),
                ("Added", ", ".join(summary["added"]) or "none"),
                ("Installed", f"{len(summary['installed']):,} database(s)"),
                ("Elapsed", f"{summary['elapsed_s']:.3f} s"),
            ],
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
        store_str = str(DatabaseManager.default_path(store))
        with _CliShared.live_status(self.cli, "db update · checking upstream versions...") as on_prog:
            updated = DatabaseManager.update(list(keywords), store_path=store, force=force)
            updated_names = [bytes(k).decode("utf-8") for k in updated.keywords.tolist()]
            if on_prog is not None:
                on_prog(f"Updated {len(updated_names):,} database(s) -> {store_str}")
        summary = {
            "store": store_str,
            "updated": updated_names,
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
        _CliShared.emit_box(
            self.cli,
            "kaptor db update",
            [
                ("Store", summary["store"]),
                ("Updated", ", ".join(summary["updated"]) or "0 (already up to date)"),
                ("Elapsed", f"{summary['elapsed_s']:.3f} s"),
            ],
        )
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
        if self.cli is not None:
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
        if self.cli is not None:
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
        if not AgentResult.is_capturing():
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
        deconvolver: Annotated[Deconvolver, Arg(group="Screening")] = _CliShared.DEFAULT_SCREEN_DECONVOLVER,
    ) -> dict[str, Any]:
        r"""Pre-filter reads and save candidate locus matches to `output`."""
        t0 = time.perf_counter()
        eff_inputs = _CliShared.resolve_inputs(self, inputs, long)
        with _CliShared.live_status(
            self.cli,
            "screen · finding candidate loci...",
            output=output,
            inputs=(eff_inputs, long),
        ) as on_prog:
            dbs = _CliShared.resolve_dbs(db, store)
            pipe = KaptorPipeline(dbs=dbs, screener=ReadScreener(deconvolver=deconvolver))
            hits = pipe.run_screen(
                eff_inputs,
                long_reads=long,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
            )
            size_bytes = _CliShared.save_archive(
                hits,
                output,
                on_prog,
                f"Screened {len(hits):,} candidate loci ({len(hits.reads):,} reads) -> {output}",
            )
        summary = {
            "n_candidates": len(hits),
            "n_reads": len(hits.reads),
            "n_queries": hits.n_queries,
            "n_mapped": hits.n_mapped,
            "output": str(output),
            "size_bytes": size_bytes,
        }
        return _CliShared.finish_archive(
            self.cli,
            "kaptor screen",
            t0,
            summary,
            [
                (
                    "Candidates",
                    f"{summary['n_candidates']:,} (mapped={summary['n_mapped']:,} / {summary['n_queries']:,})",
                ),
                ("Reads", f"{summary['n_reads']:,} sieved"),
            ],
        )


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
        deconvolver: Annotated[Deconvolver, Arg(group="Typing")] = _CliShared.DEFAULT_TYPE_DECONVOLVER,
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
        screen_deconv = deconvolver.replace(min_weight=0.0, min_llr=0.0, bic_prune=False)
        typer = LocusTyper(
            screener=ReadScreener(deconvolver=screen_deconv),
            deconvolver=deconvolver,
            min_completeness=min_completeness,
            min_depth=min_depth,
            allow_below_threshold=allow_below_threshold,
        )
        with _CliShared.live_status(
            self.cli,
            "type · typing loci from reads...",
            output=output,
            inputs=(eff_inputs, long),
        ) as on_prog:
            dbs = _CliShared.resolve_dbs(db, store)
            pipe = KaptorPipeline(dbs=dbs, screener=typer.screener, typer=typer)
            calls = pipe.run_type(
                eff_inputs,
                long_reads=long,
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
            )
            size_bytes = _CliShared.save_archive(
                calls,
                output,
                on_prog,
                f"Typed {len(calls):,} call(s) ({len(calls.recruited_reads):,} reads) -> {output}",
            )
        flags_arr = LocusCallsTsvWriter.format_flags(calls.problems, TypingProblem)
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
                    "flags": bytes(flags_arr[i]).decode("utf-8"),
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
        }
        return _CliShared.finish_archive(
            self.cli,
            "kaptor type",
            t0,
            summary,
            [
                ("Sample", f"{summary['sample']} ({summary['n_calls']:,} call(s))"),
                ("Recruited", f"{summary['n_recruited_reads']:,} reads"),
            ],
        )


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
        polisher_rounds: Annotated[
            int, Arg(group="Assembly", help="Polishing rounds on hybrid/long unitigs (0 disables).")
        ] = 2,
        no_collapse_bubbles: Annotated[
            bool, Arg(group="Assembly", help="Keep uncollapsed multi-allele bubbles in locus graphs.")
        ] = False,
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
        pipe = KaptorPipeline(
            assembler=LocusAssembler(
                assembler=assembler,
                mdbg=mdbg,
                mode=mode,
                polisher_rounds=polisher_rounds,
                collapse_bubbles=not no_collapse_bubbles,
            )
        )
        with _CliShared.live_status(
            self.cli,
            "assemble · building locus assemblies...",
            output=output,
            inputs=(eff_inputs, long),
        ) as on_prog:
            asm = pipe.run_assemble(
                eff_inputs,
                long_reads=long,
                db_resolver=lambda: _CliShared.resolve_dbs(db, store),
                sample=sample,
                interleaved=_CliShared.INTERLEAVED_MAP[interleaved],
            )
            size_bytes = _CliShared.save_archive(
                asm,
                output,
                on_prog,
                f"Assembled {len(asm):,} loci ({asm.total_nodes:,} unitigs) -> {output}",
            )
        summary = {
            "n_loci": len(asm),
            "n_unitigs": asm.total_nodes,
            "n_edges": asm.total_edges,
            "n_walks": len(asm.paths),
            "output": str(output),
            "size_bytes": size_bytes,
        }
        return _CliShared.finish_archive(
            self.cli,
            "kaptor assemble",
            t0,
            summary,
            [
                ("Loci", f"{summary['n_loci']:,} ({summary['n_unitigs']:,} unitigs, {summary['n_edges']:,} edges)"),
                ("Walks", f"{summary['n_walks']:,}"),
            ],
        )


@final
class Compare(Command):
    r"""Annotate assembled loci, calls, or genomes and compute pairwise protein synteny."""

    name = "compare"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="Assemblies/calls/genomes `.bacz`, `.gfa`, `.gbk` file(s), or `-` from stdin.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                block_tty="stdout",
                help="Output `.bacz` file for `LocusComparisons`, or `-` to write to a pipe.",
            ),
        ] = Path("-"),
        ref: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-r", group="References", help="Additional reference locus `<db>:<locus>` (repeatable)."),
        ] = (),
        no_auto_ref: Annotated[
            bool,
            Arg(group="References", help="Disable automatic inclusion of matched reference loci from `dbs`."),
        ] = False,
        db: Annotated[
            tuple[str, ...] | list[str],
            Arg(short="-d", group="Databases", help="Database name(s) or `.gbk`/`.bacz` file(s) to search."),
        ] = (),
        store: Annotated[Path | None, Arg(group="Databases", help="Path to a custom `databases.bacz` file.")] = None,
        min_identity: Annotated[
            float, Arg(group="Synteny", help="Minimum `% AA identity` for pairwise synteny edges.")
        ] = 40.0,
        min_coverage: Annotated[
            float, Arg(group="Synteny", help="Minimum `% AA alignment coverage` for pairwise synteny edges.")
        ] = 50.0,
        piece_gap: Annotated[
            int, Arg(group="Layout", help="Base-pair visual gap inserted between assembled contig pieces.")
        ] = 500,
    ) -> dict[str, Any]:
        r"""Compare locus tracks against matched/explicit reference loci and write `LocusComparisons` `.bacz`."""
        t0 = time.perf_counter()
        eff_inputs: tuple[Path, ...] = tuple(inputs)
        if not eff_inputs and not ref:
            self.guard_tty("stdin", "-", label="inputs")
            eff_inputs = (Path("-"),)
        ReadIngestor.validate_single_stdin(eff_inputs)
        comp = LocusComparator(
            min_identity=min_identity,
            min_coverage=min_coverage,
            piece_gap_bp=piece_gap,
            auto_ref=not no_auto_ref,
            refs=tuple(ref),
        )
        pipe = KaptorPipeline(comparator=comp)
        with _CliShared.live_status(
            self.cli,
            "compare · annotating loci and computing synteny...",
            output=output,
            inputs=eff_inputs,
        ) as on_prog:
            res = pipe.run_compare(
                eff_inputs,
                db_resolver=lambda: _CliShared.resolve_dbs(db, store),
            )
            size_bytes = _CliShared.save_archive(
                res,
                output,
                on_prog,
                f"Compared {len(res):,} tracks ({len(res.edges):,} synteny edges) -> {output}",
            )
        summary = {
            "n_tracks": len(res),
            "n_genes": len(res.gene_ids),
            "n_edges": len(res.edges),
            "output": str(output),
            "size_bytes": size_bytes,
        }
        return _CliShared.finish_archive(
            self.cli,
            "kaptor compare",
            t0,
            summary,
            [
                ("Tracks", f"{summary['n_tracks']:,} ({summary['n_genes']:,} genes)"),
                ("Synteny", f"{summary['n_edges']:,} pairwise edges"),
            ],
        )


@final
class Viz(Command):
    r"""Render interactive locus gene diagrams and synteny plots using `xy` (`kaptor[viz]`)."""

    name = "viz"

    def __call__(
        self,
        input_path: Annotated[
            Path,
            Arg(
                positional=True,
                block_tty="stdin",
                help="Input `.bacz` (`comparisons`, `assemblies`, `calls`, `genomes`), `.gfa`, `.gbk`, or `-`.",
            ),
        ] = Path("-"),
        *,
        output: Annotated[
            Path | None,
            Arg(
                short="-o",
                group="Outputs",
                help="Write static/standalone `.html`, `.svg`, or `.png` instead of serving.",
            ),
        ] = None,
        db: Annotated[
            str | None,
            Arg(short="-d", group="Display", help="Scheme keyword to render when exporting a single `.svg`/`.png`."),
        ] = None,
        title: Annotated[str, Arg(group="Display", help="Optional title override for the rendered plot.")] = "",
        no_labels: Annotated[bool, Arg(group="Display", help="Hide gene symbol labels above arrows.")] = False,
        no_ribbons: Annotated[bool, Arg(group="Display", help="Hide pairwise synteny ribbons.")] = False,
        min_identity: Annotated[
            float, Arg(group="Display", help="Minimum `% AA identity` cutoff for displayed synteny ribbons.")
        ] = 40.0,
        theme: Annotated[
            Literal["auto", "light", "dark"],
            Arg(group="Display", help="Color theme (`auto`, `light`, or `dark`)."),
        ] = "auto",
        host: Annotated[str, Arg(group="Server", help="Bind address when serving interactively.")] = "127.0.0.1",
        port: Annotated[int, Arg(group="Server", help="Port for local viewer server (`0` picks a free port).")] = 0,
        no_open: Annotated[bool, Arg(group="Server", help="Do not launch the system web browser.")] = False,
    ) -> dict[str, Any]:
        r"""Render or serve interactive locus diagrams from `input_path`."""
        t0 = time.perf_counter()
        if ReadIngestor.is_stdin(input_path):
            self.guard_tty("stdin", "-", label="input_path")
        try:
            plot_mod = importlib.import_module("kaptor.viz.plot")
        except ImportError as exc:
            raise ImportError(
                "Visualization requires optional `xy` support. Install with: uv add 'kaptor[viz]' (or pip install 'kaptor[viz]')."
            ) from exc
        viz = plot_mod.Visualizer(
            title=title,
            show_labels=not no_labels,
            show_ribbons=not no_ribbons,
            min_identity=min_identity,
            theme=theme,
        )
        target = viz.load_target(input_path)
        if output is not None:
            summary = viz.export(target, output, db=db)
            summary["elapsed_s"] = ReadIngestor.active_elapsed_s(t0)
            _CliShared.emit_box(
                self.cli,
                "kaptor viz",
                [
                    ("Schemes", ", ".join(summary["schemes"])),
                    ("Output", f"{summary['output']} ({summary['size_bytes']:,} bytes)"),
                    ("Elapsed", f"{summary['elapsed_s']:.3f} s"),
                ],
            )
            return summary
        url, server = viz.serve(target, host=host, port=port, open_browser=not no_open)
        try:
            if self.cli is not None:
                self.cli.msg(f"Serving kaptor viz at {url} (press Ctrl+C to stop)")
            while True:
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
        return {"url": url, "elapsed_s": ReadIngestor.active_elapsed_s(t0)}


@final
class Tsv(Command):
    r"""Convert one or more `.bacz` result files into a TSV table."""

    name = "tsv"

    def __call__(
        self,
        inputs: Annotated[
            tuple[Path, ...] | list[Path],
            Arg(
                positional=True,
                block_tty="stdin",
                help="One or more `.bacz` files (`calls`, `screen`, `assemblies`, `comparisons`, `databases`), or `-`.",
            ),
        ] = (),
        *,
        output: Annotated[
            Path,
            Arg(
                short="-o",
                group="Outputs",
                help="Output TSV file (`.gz`/`.bz2`/`.xz`/`.zst` supported), or `-` to print to stdout.",
            ),
        ] = Path("-"),
        table: Annotated[
            str | None,
            Arg(
                short="-t",
                group="Table Selection",
                help="Table to export (`calls`, `hits`, `loci`, `unitigs`, `links`, `tracks`, `genes`, `edges`, `databases`).",
            ),
        ] = None,
        columns: Annotated[
            list[str] | None,
            Arg(
                short="-c", group="Formatting", help="Keep or reorder specific columns (repeatable or comma-separated)."
            ),
        ] = None,
        no_header: Annotated[bool, Arg(group="Formatting", help="Omit the header row.")] = False,
        precision: Annotated[
            int, Arg(group="Formatting", help="Decimal places for floating-point values (0 to 15).")
        ] = 6,
        na: Annotated[str, Arg(group="Formatting", help="Text written for missing or NaN values.")] = "NA",
    ) -> dict[str, Any]:
        r"""Convert one or more matching `.bacz` files into one TSV table."""
        eff_inputs = _CliShared.resolve_inputs(self, inputs, None)
        is_out_std = ReadIngestor.is_stdout(output)
        if is_out_std and (StreamIO.is_tty("stdout") or AgentResult.is_capturing()):
            return KaptorTsv.export(
                eff_inputs,
                "-",
                table=table,
                columns=columns,
                header=not no_header,
                na_rep=na,
                float_precision=precision,
            )
        dest: str | Path = "-" if is_out_std else output
        with _CliShared.live_status(self.cli, "tsv · exporting...", output=output, inputs=eff_inputs) as on_prog:
            summary = KaptorTsv.export(
                eff_inputs,
                dest,
                table=table,
                columns=columns,
                header=not no_header,
                na_rep=na,
                float_precision=precision,
            )
            if on_prog is not None:
                on_prog(
                    f"Exported {summary['batch_type']}.{summary['table']} ({summary['bytes_written']:,} B) -> {output}"
                )
        disp_out = "stdout" if is_out_std else summary["output"]
        _CliShared.emit_box(
            self.cli,
            "kaptor tsv",
            [
                ("Inputs", f"{summary['n_inputs']:,} archive(s)"),
                ("Table", f"{summary['batch_type']}.{summary['table']} ({len(summary['columns'])} cols)"),
                ("Output", f"{disp_out} ({summary['bytes_written']:,} B)"),
                ("Elapsed", f"{summary['elapsed_s']:.3f} s"),
            ],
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
        commands=[Db, Screen, Type, Assemble, Compare, Viz, Tsv, Info],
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
            "# Assemble the reads matching each detected locus, compare against references, and plot synteny\n"
            "kaptor assemble calls.bacz -o assemblies.bacz\n"
            "kaptor compare assemblies.bacz -o comparisons.bacz\n"
            "kaptor viz comparisons.bacz -o synteny.html\n"
            "```"
        ),
        sections={
            "notes": (
                "Commands (`screen`, `type`, `assemble`) accept FASTQ files (`R1 [R2]`), saved `.bacz` files, "
                "or piped input (`-`) and write compact `.bacz` results to `-o` (or stdout when piped, refusing to "
                "print binary data directly to a terminal). `kaptor tsv` converts one or more `.bacz` files into "
                "plain or compressed TSV tables."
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


if __name__ == "__main__":
    raise SystemExit(App.CLI())
