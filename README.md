<div align="center">
  <img alt="kaptor" src="docs/assets/logo.svg" width="557" height="150">
  <p><b>Read-based surface-locus typing and mixture deconvolution</b></p>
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

kaptor is an API-first Python 3.14+ library and command-line tool built on [baclib](https://github.com/tomdstanton/baclib) for **read-based surface-locus typing, quantitative mixture deconvolution, and targeted locus assembly**. It handles single-isolate and mixed-strain samples across single-end, paired-end, auto-detected interleaved, long-read, and hybrid datasets without assembling the whole sample first.

## Why read-direct typing matters for mixtures

Surface polysaccharide loci share conserved flanking genes (`galF`, `ugd`, `gnd`, `rmlABCD`) across serotypes and closely related taxa. Whole-sample [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) assemblers struggle whenever a sample contains more than one strain:

- **Minor strains disappear:** low-depth alleles get clipped as tips or fall below solid [k-mer](https://en.wikipedia.org/wiki/K-mer) cutoffs before contigs are spelled.
- **Shared flanks shatter graphs:** bubbles at conserved genes break long-range linkage between flanking regions and serotype-specific core genes (`wzy`, `wzx`, glycosyltransferases).
- **Abundance is lost:** collapsed contigs cannot separate a 70/30 mixture of two serotypes or distinguish real mixed taxa from cross-mapping flanking genes.

kaptor avoids whole-genome assembly during typing. It screens and maps reads directly against co-indexed reference schemes in compiled [Rust](https://www.rust-lang.org/) kernels from baclib, resolves shared reads with competitive mixture deconvolution, and only runs targeted local assembly afterwards on the reads recruited to each called locus.

## How kaptor works

Every stage reads and writes self-contained `.bacz` archives (one stream in, one stream out) backed by [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) [NumPy](https://numpy.org/) columns and [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) compression, so stages compose over UNIX pipes or run directly from raw reads:

- **Single-archive reference store (`kaptor db`):** compiles [Kaptive](https://github.com/klebgenomics/Kaptive) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) and [TOML](https://toml.io/) repositories into one indexed `~/.kaptor/databases.bacz` archive (`BatchStore` with one Row Group per database). Metadata queries read only lightweight columns, and typing loads either selected schemes or every installed scheme together.
- **Bloom sieving and uncapped screening (`kaptor screen`):** streams [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) (`R1 [R2]`, auto-detected interleaved files, `--long`, or `stdin`) through a Rust [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) (`pair_mode="any"`) to discard off-target background reads before Python allocation, then runs uncapped minimizer equivalence-class deconvolution (`Pseudoaligner`) across all active databases and emits `ScreenHits` `.bacz`.
- **Competitive typing and physical QC (`kaptor type`):** maps sieved reads against shortlisted candidates, estimates exposure-normalized locus abundances via [expectation-maximization](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) or [variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) with [Bayesian information criterion](https://en.wikipedia.org/wiki/Bayesian_information_criterion) pruning to remove chimeric mosaics and flanking noise, evaluates per-CDS coverage, operon junctions, interior structural breakpoints, and phased bacterial coding consequences (`Variants.csq`), and emits `LocusCalls` `.bacz` carrying recruited template+mate `Reads`.
- **Targeted locus assembly (`kaptor assemble`):** builds per-locus bidirected compacted de Bruijn graphs from each call's recruited reads—base-space cDBG (`Assembler`) for short reads or homopolymer-compressed seed-space mDBG (`SeederAssembler`) for long reads, both with minor-depth bubble popping and safe omnitig walks—emitting [GFA](https://gfa-spec.github.io/GFA-spec/)-compatible `LocusAssemblies` `.bacz`.

## Quality-control problem flags

Each call reports a symbolic summary string matching Kaptive conventions:

| Symbol | Flag | Meaning |
| :---: | :--- | :--- |
| `?` / `?N` | `FRAGMENTED` | Adjacent covered genes lack bridging read/mate junction support (`N` linked pieces). |
| `-` | `MISSING_GENES` | One or more expected locus CDSs are absent or fall below minimum gene breadth. |
| `+` | `UNEXPECTED_GENES` | Reserved flag for unexpected in-locus homologous genes. |
| `*` | `NOVEL_GENES` | An intact expected gene translates below the database amino-acid identity threshold. |
| `!` | `TRUNCATED_GENES` | Premature stop codon, frameshift, length truncation, or interior insertion breakpoint inside a CDS. |
| `~` | `BREAKPOINTS` | High-fraction soft-clip or split-read breakpoint cluster inside the locus interior. |

## Comparison with Kaptive

kaptor uses Kaptive's curated `.gbk` and `.toml` reference repositories as its database blueprint, with a different execution model:

- **Direct read typing vs. assembly-first:** Kaptive types pre-assembled [FASTA](https://en.wikipedia.org/wiki/FASTA_format) genomes one database at a time. kaptor types directly from raw short, long, or hybrid reads across all installed databases simultaneously, quantifying mixed serotypes and mixed taxa while keeping targeted locus assembly as an optional downstream stage.
- **One `.bacz` archive vs. per-database pickles:** instead of separate Python [pickle](https://docs.python.org/3/library/pickle.html) caches per database, kaptor packs every installed scheme into `~/.kaptor/databases.bacz` with safe binary columns, $O(1)$ columnar metadata lookups, and atomic upserts.
- **Current alpha scope:** kaptor currently emits `.bacz` stage streams, `--json` summaries, and GFA/FASTA exports through `BioIO`. Context-dependent phenotype modification rules (`Extra genes:` cassettes and inactive-gene overrides) and tabular TSV/PHA4GE exporters are deferred to a later release so typing and mixture deconvolution stabilize first.

## Installation

kaptor requires **Python 3.14+**.

Install the standalone CLI tool globally with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install 'kaptor[cli]'
```

Or add kaptor to a Python project or virtual environment:

```bash
# Library only
uv add kaptor

# Library with CLI
uv add 'kaptor[cli]'
# OR
pip install 'kaptor[cli]'
```

## Quickstart

### Command-line interface

```bash
# Install curated reference databases into ~/.kaptor/databases.bacz
kaptor db add kpsc_k kpsc_o
kaptor db list

# Composable UNIX pipe (one .bacz stream in, one .bacz stream out)
kaptor screen reads_R1.fastq.gz reads_R2.fastq.gz \
  | tee screen.bacz \
  | kaptor type | tee calls.bacz \
  | kaptor assemble > assemblies.bacz

# Start at typing directly (interleaved pairs and long reads are auto-detected)
kaptor type SRR6307304.fastq.gz -o calls.bacz --json
kaptor type SRR6266393.fastq.gz -o long_calls.bacz --json
kaptor type SRR6307304.fastq.gz --long SRR6266393.fastq.gz -o hybrid_calls.bacz
kaptor assemble calls.bacz -o assemblies.bacz
```

### Python API

```python
from baclib.io.auto import BioIO
from kaptor.db import DatabaseManager
from kaptor.pipeline import KaptorPipeline

dbs = DatabaseManager.resolve()
pipe = KaptorPipeline(dbs=dbs)

calls = pipe.run_type(["reads_R1.fastq.gz", "reads_R2.fastq.gz"])
assemblies = pipe.assembler(calls)

for call in calls:
    print(call.db_keyword, call.locus, call.type_name, round(call.depth, 1), round(call.scheme_proportion, 3))

# Export assembled locus graphs to GFA or spelled contigs to FASTA
BioIO.write("loci.gfa", assemblies, fmt="gfa")
BioIO.write("loci.fna", assemblies.spelled_contigs(), fmt="fasta")
```
