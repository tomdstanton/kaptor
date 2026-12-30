---
title: Benchmarks
description: Ground-truth typing accuracy, depth titration, multi-strain mixture deconvolution, locus synteny visualization, and runtime microbenchmarks for kaptor.
author: Tom Stanton
icon: lucide/chart-bar
---

# Benchmarks

All benchmarks below evaluate kaptor simultaneously against all 7 official [Kaptive](https://github.com/klebgenomics/Kaptive) databases installed together in `~/.kaptor/databases.bacz` (`kpsc_k`, `kpsc_o`, `kosc_k`, `kosc_o`, `ab_k`, `ab_o`, and `ecoli_kps`). Every interactive [xy](https://github.com/reflex-dev/xy) chart and Markdown table below is rendered directly from committed `.tsv`, `.json`, and `.bacz` artifacts in `docs/assets/benchmarks/`.

```python exec="on" session="benchmarks"
import sys
from pathlib import Path

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))
from benchmarks.charts import BenchmarkCharts

print(BenchmarkCharts.environment_admonition_md())
```

## Multi-Platform Ground-Truth Accuracy (`truth.bacz`)

To benchmark kaptor deterministically across all 4 taxonomic groups (`kpsc` TaxID `573`, `kosc` TaxID `571`, `ab` TaxID `470`, and `ecoli_kps` TaxID `562`), `benchmarks/truth.py` selects 2 complete circular NCBI assemblies per group with distinct reference K and O ground-truth loci (`8` circular genomes total) and simulates `40x` Illumina paired-end reads and `30x` ONT long reads (`tests/data/sim/truth.bacz`). Below are the honest baseline single-isolate typing results across Illumina `40x`, ONT `30x`, and Hybrid `20x + 15x` runs against all 7 databases simultaneously.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.platform_accuracy_html(include_bundle=True))
```

```python exec="on" session="benchmarks"
print(BenchmarkCharts.render_tsv_md("single_isolate.tsv"))
```

## Illumina Depth Titration (`5x–40x`)

Downsampling all 8 circular ground-truth genomes from `40x` down to `5x` measures locus recall, locus precision, and mean expected-gene completeness across sequencing depths.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.depth_titration_html())
```

```python exec="on" session="benchmarks"
print(BenchmarkCharts.render_tsv_md("depth_titration.tsv"))
```

## Intra-Group and Cross-Group Two-Strain Mixtures

Intra-group mixtures combine the two distinct truth genomes within each group at `1:1` (`20x:20x`), `3:1` (`30x:10x`), and `9:1` (`36x:4x`) depths to stress shared-flank deconvolution (`galF`, `ugd`, `rmlABCD`). Cross-group mixtures combine two distinct taxonomic groups at `1:1` (`20x:20x`) across all 7 databases simultaneously.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.mixture_proportions_html())
```

```python exec="on" session="benchmarks"
print(BenchmarkCharts.render_tsv_md("mixtures.tsv"))
```

## Assembled vs Reference Locus Synteny (`kaptor.viz`)

Interactive locus synteny diagram produced directly by `kaptor assemble | kaptor compare | kaptor viz` on the two-strain `kpsc` mixture (`GCA_007955015.2` `KL64` + `GCA_061429195.1` `KL1` against `kpsc_k` references, loaded from committed `docs/assets/benchmarks/showcase_synteny.bacz`). Hover any gene arrow to inspect symbol, product, state, `% AA identity`, `% coverage`, and contig piece.

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.synteny_showcase_html())
```

## Real-WGS Throughput and Two-Strain Mixture

All real-WGS timings below were recorded against all 7 installed official databases (`832` loci) on Apple Silicon:

| Dataset | Sequencing Input | `sieve` | `screen` (candidates) | `type` | Total `kaptor type` | `kaptor assemble` | Verified Calls |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `SGH10` short (`SRR6307304.fastq.gz`) | 6.12M reads, 0.91 Gb interleaved MiSeq (~166x) | 4.13 s | 0.12 s (31) | 2.00 s | **6.32 s** | **0.045 s** (4 unitigs) | `kpsc_k:KL1` (K1), `kpsc_o:OL2α.2` (O2α) |
| `SGH10` long (`SRR6266393.fastq.gz`) | 300,767 reads, 2.40 Gb Nanopore R9.4 (~437x) | 9.36 s | 2.46 s (31) | 1.56 s | **13.52 s** | **0.179 s** (mDBG) | `kpsc_k:KL1` (K1), `kpsc_o:OL2α.2` (O2α) |
| `SGH10` hybrid (`kpsc_k`, `kpsc_o`) | MiSeq short + `--long` Nanopore R9.4 | 14.52 s | 7.09 s (16) | 3.98 s | **25.74 s** | — | `kpsc_k:KL1` (K1), `kpsc_o:OL2α.2` (O2α) |
| `ST792` (`SRR33236245.fastq.gz`) | 11.06M reads, 1.67 Gb interleaved NovaSeq (~230x) | 6.40 s | 0.15 s (28) | 3.28 s | **9.93 s** | **0.054 s** (10 unitigs) | `kpsc_k:KL25` (K25), `kpsc_o:OL3α/β` (O3αβ) |

> [!NOTE]
> On `SGH10` short reads (`SRR6307304.fastq.gz`), `KL1` carries a 1 bp poly-T insertion inside the homopolymer tract of `KL1_16_wcaJ1` (107 of 116 Q30 reads, AF = 0.922), flagged as `TRUNCATED_GENES` while keeping `Typeable` status and 100% completeness.

Streaming concatenated `SRR6307304.fastq.gz` (`SGH10`, 0.91 Gb) and `SRR33236245.fastq.gz` (`ST792`, 1.67 Gb) over `stdin` (`17.18M` reads, `2.58 Gb`) completed in **15.64 s** (`sieve` 10.31 s, `screen` 0.20 s, `type` 5.05 s) with zero false positives across all 7 schemes:

| Scheme | Locus | Type | Expected Depth (Single Run) | Pooled Depth | Expected Scheme Proportion | Called Scheme Proportion | Completeness | Identity |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kpsc_k` | `KL25` | `K25` | 230.37x | 230.56x | 63.23% | **63.62%** | 100.0% | 100.00% |
| `kpsc_k` | `KL1` | `K1` | 133.95x | 133.71x | 36.77% | **36.38%** | 100.0% | 96.17% |
| `kpsc_o` | `OL3α/β` | `O3αβ` | 167.38x | 173.00x | 58.71% | **59.19%** | 100.0% | 92.17% |
| `kpsc_o` | `OL2α.2` | `O2α` | 117.72x | 117.73x | 41.29% | **40.81%** | 100.0% | 99.42% |

## Core Engine Microbenchmarks

Synthetic in-memory step timings from [pytest-benchmark](https://pytest-benchmark.readthedocs.io/) (`benchmarks/test_benchmarks.py`):

```python exec="on" html="1" session="benchmarks"
print(BenchmarkCharts.step_runtime_html())
```

```python exec="on" session="benchmarks"
print(BenchmarkCharts.render_tsv_md("step_timings.tsv"))
```

## Reproducing Locally

```bash
# Regenerate circular ground-truth corpus (optional, requires `uv sync --group sim`)
just truth build --seed 42

# Run pytest-benchmark and refresh docs/assets/benchmarks/ TSV, JSON, and synteny showcase assets
just bench

# Preview this documentation site locally with live reload
just docs-serve
```
