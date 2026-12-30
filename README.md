<div align="center">
  <img alt="kaptor" src="docs/assets/logo.svg" width="557" height="150">
  <p><b>Read-based <em>in silico</em> serotyping</b></p>
  <p>
    <a href="https://github.com/tomdstanton/kaptor/actions/workflows/ci.yml"><img
    src="https://img.shields.io/github/actions/workflow/status/tomdstanton/kaptor/ci.yml?label=CI" alt="CI"></a>
    <a href="https://pypi.org/project/kaptor/"><img src="https://img.shields.io/pypi/v/kaptor" alt="PyPI"></a>
    <a href="https://pypi.org/project/kaptor/"><img src="https://img.shields.io/pypi/pyversions/kaptor" alt="Python 3.14+"></a>
    <a href="https://tomdstanton.github.io/kaptor/"><img src="https://img.shields.io/badge/docs-online-blue" alt="Docs"></a>
    <a href="https://github.com/tomdstanton/kaptor/blob/main/LICENSE"><img
    src="https://img.shields.io/badge/license-GPL--3.0-blue" alt="License: GPL-3.0"></a>
  </p>
</div>

---

> [!CAUTION]
> kaptor is currently under alpha-phase development. The Python API and CLI flags may change before 1.0.

kaptor is a command-line tool and Python library for typing bacterial capsule (K) and lipopolysaccharide (O) antigen loci directly from [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) sequencing reads, without assembling the whole genome first. It works on single isolates as well as mixed samples containing multiple strains or species, and can optionally assemble just the detected loci afterwards.

## Why type from reads instead of assembling first?

Different serotypes and closely related species share conserved outer genes (`galF`, `ugd`, `gnd`, `rmlABCD`) around the serotype-specific genes in the middle of the locus (`wzy`, `wzx`). When a sample contains more than one strain, assembling the whole genome first causes three problems:

- **Low-abundance strains get dropped:** assemblers treat low-coverage reads from a minor strain as sequencing noise and discard them.
- **Shared flanking genes break contigs apart:** when two strains share the same outer genes but differ in the middle, the assembler splits the locus into disconnected fragments.
- **Strain proportions are lost:** assembled contigs cannot tell you whether two serotypes are present at 90% and 10% or 50% and 50%.

kaptor skips whole-genome assembly. It matches reads directly against all installed reference databases at once, works out which combination of loci and proportions best explains the reads, and only assembles the reads belonging to each detected locus if you ask for an assembly.

## Installation

kaptor requires **Python 3.14+**.

Install the standalone command-line tool globally with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install 'kaptor[cli]'
# Or include optional interactive xy visualization (`kaptor viz`)
uv tool install 'kaptor[all]'
```

Or add kaptor to an existing Python project or virtual environment with uv or [pip](https://pip.pypa.io/):

```bash
# Command-line tool and Python library
uv add 'kaptor[cli]'
# With interactive locus visualization (`kaptor viz`)
uv add 'kaptor[cli,viz]'
# OR
pip install 'kaptor[all]'

# Python library only
uv add kaptor
```

## Quickstart

### Download reference databases

Run `kaptor db add` once to download all official [Kaptive](https://github.com/klebgenomics/Kaptive) reference databases and save them into a single local file (`~/.kaptor/databases.bacz`). You can also install specific databases by name (such as `kpsc_k` and `kpsc_o`) and check what is installed with `kaptor db list`:

```bash
# Install all official reference databases
kaptor db add

# Or install only specific databases
kaptor db add kpsc_k kpsc_o

# Show installed databases
kaptor db list
```

### Type sequencing reads

Pass two files for paired-end short reads, or one file for single-end reads, interleaved paired-end reads, or [Oxford Nanopore](https://nanoporetech.com/) and [PacBio](https://www.pacb.com/) long reads. kaptor detects the read layout and read length automatically.

By default, kaptor searches all installed databases at once. Passing `-o calls.bacz` saves the full results (locus calls, per-gene coverage, and the reads matching each locus) to a compact [baclib](https://github.com/tomdstanton/baclib) `.bacz` file, and adding `--json` prints a readable [JSON](https://en.wikipedia.org/wiki/JSON) summary of the calls in your terminal:

```bash
# Paired-end short reads
kaptor type reads_R1.fastq.gz reads_R2.fastq.gz -o calls.bacz --json

# Single-file short reads or Nanopore/PacBio long reads (auto-detected)
kaptor type reads.fastq.gz -o calls.bacz --json

# Hybrid short + long reads from the same sample
kaptor type short_R1.fastq.gz short_R2.fastq.gz --long nanopore.fastq.gz -o calls.bacz --json

# Search only specific databases instead of all installed ones
kaptor type reads_R1.fastq.gz reads_R2.fastq.gz -d kpsc_k -d kpsc_o -o calls.bacz --json
```

### Export results to a table (TSV)

Convert any saved `.bacz` file (or an entire folder of sample `.bacz` files) into a clean [TSV](https://en.wikipedia.org/wiki/Tab-separated_values) table with `kaptor tsv`:

```bash
# Export one sample to TSV (plain or compressed .tsv.gz / .tsv.zst)
kaptor tsv calls.bacz -o calls.tsv

# Combine many samples into one cohort table with a single header
kaptor tsv runs/*.bacz -o cohort.tsv.zst

# Or stream typing straight into a TSV file without saving a .bacz file
kaptor type reads_R1.fastq.gz reads_R2.fastq.gz | kaptor tsv > calls.tsv
```

### Assemble the detected loci (optional)

Because `calls.bacz` keeps the reads that matched each called locus, `kaptor assemble` can assemble just those loci in less than a second without re-reading the original FASTQ files:

```bash
kaptor assemble calls.bacz -o assemblies.bacz
```

If you prefer not to save intermediate files, you can also connect commands directly with a shell pipe (`|`):

```bash
kaptor type reads_R1.fastq.gz reads_R2.fastq.gz | kaptor assemble -o assemblies.bacz
```

### Compare loci and plot synteny (optional)

Annotate assembled loci (combining matched reference genes with *de novo* ORF discovery) and compute pairwise protein synteny against reference loci with `kaptor compare`, then export or serve interactive [xy](https://github.com/reflex-dev/xy) gene diagrams with `kaptor viz` (requires `kaptor[viz]`):

```bash
# Compare assembled loci against their matched reference loci (and optional extra refs)
kaptor compare assemblies.bacz -o comparisons.bacz
kaptor tsv comparisons.bacz -t genes -o locus_genes.tsv

# Render standalone tabbed HTML or static SVG synteny diagrams
kaptor viz comparisons.bacz -o synteny.html
kaptor viz comparisons.bacz -d kpsc_k -o synteny.svg

# Or pipe the full workflow end-to-end
kaptor type reads_R1.fastq.gz reads_R2.fastq.gz | kaptor assemble | kaptor compare | kaptor viz -o synteny.html
```

### Load results and export sequences in Python

You can inspect saved `.bacz` files or run the pipeline directly in Python, and export assembled locus sequences to [FASTA](https://en.wikipedia.org/wiki/FASTA_format) (`.fna`) or assembly graphs to [GFA](https://gfa-spec.github.io/GFA-spec/) (`.gfa`):

```python
from baclib.io.auto import BioIO
from baclib.seq.assembly import Assemblies, WalkSpeller
from kaptor.typing import LocusCalls

# Read saved CLI results
calls = BioIO.read("calls.bacz", LocusCalls)
for call in calls:
    print(call.db_keyword, call.locus, call.type_name, round(call.depth, 1), round(call.scheme_proportion, 3))

# Export assembled locus contigs to FASTA and assembly graphs to GFA
assemblies = BioIO.read("assemblies.bacz", Assemblies)
BioIO.write("loci.fna", WalkSpeller()(assemblies), fmt="fasta")
BioIO.write("loci.gfa", assemblies, fmt="gfa")
```

To run typing and assembly directly from Python without calling the CLI first:

```python
from kaptor.db.manager import DatabaseManager
from kaptor.pipeline import KaptorPipeline

pipe = KaptorPipeline(dbs=DatabaseManager.resolve())
calls = pipe.run_type(["reads_R1.fastq.gz", "reads_R2.fastq.gz"])
assemblies = pipe.assembler(calls)
```

## Commands at a glance

- `kaptor db`: download, update, list, inspect, or remove reference databases in `~/.kaptor/databases.bacz`.
- `kaptor type`: type loci directly from FASTQ reads (short, long, or hybrid) and estimate each locus's depth and proportion in mixed samples.
- `kaptor assemble`: assemble the reads that matched each called locus into `.bacz` `Assemblies` graphs.
- `kaptor compare`: annotate assembled loci, calls, or genomes and compute pairwise protein synteny (`LocusComparisons` `.bacz`).
- `kaptor viz`: render interactive HTML, static SVG/PNG, or localhost locus gene and synteny diagrams (`kaptor[viz]`).
- `kaptor tsv`: export one or more `.bacz` files (`calls`, `screen`, `assemblies`, `comparisons`, or `databases`) into a clean TSV table.
- `kaptor screen`: fast pre-filter to check which reference loci appear in a read set before running full typing.
- `kaptor info`: show installed kaptor version and package details.

## Quality-control flags

Each locus call encodes structural and coding quality checks as `TypingProblem` bitflags (exported as pipe-joined `flags` in `kaptor tsv` and `kaptor type --json`):

| Flag | Meaning |
| :--- | :--- |
| `NONE` | All expected genes are intact, linked in one piece, and above the protein identity cutoff. |
| `FRAGMENTED` | Expected genes were detected, but reads do not link every adjacent gene into a single piece (`n_pieces > 1`). |
| `MISSING_GENES` | One or more expected genes in the reference locus are absent or poorly covered. |
| `NOVEL_GENES` | An expected gene is intact, but its translated protein falls below the database identity cutoff. |
| `TRUNCATED_GENES` | An expected gene carries a premature stop codon, frameshift, or internal truncation. |
| `BREAKPOINTS` | Soft-clipped alignments indicate an internal structural break or insertion (`n_breakpoints > 0`). |
| `UNEXPECTED_GENES` | Reserved flag for extra homologous genes detected inside the locus. |

## How kaptor differs from Kaptive

kaptor uses Kaptive's curated reference databases as its starting point, with a few practical differences:

- **Reads instead of genome assemblies:** Kaptive takes one pre-assembled FASTA genome and checks one database at a time. kaptor works straight from raw short, long, or hybrid reads across all installed databases at once, reporting sequencing depth and relative proportions when more than one serotype is present.
- **Built-in database manager:** `kaptor db add` downloads and updates all official Kaptive [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) databases in a single local file (`~/.kaptor/databases.bacz`), rather than creating separate Python [pickle](https://docs.python.org/3/library/pickle.html) cache files per database.
- **Current alpha limitations:** kaptor writes `.bacz` result files, TSV tables (`kaptor tsv`), and `--json` terminal summaries on the command line, with FASTA and GFA export through Python. PHA4GE summary tables and extra-gene phenotype rules are planned for a future release.

See the [online documentation](https://tomdstanton.github.io/kaptor/) for full CLI options, benchmarks, and technical details on how the algorithms work.
