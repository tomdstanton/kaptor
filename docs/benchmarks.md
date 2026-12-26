---
title: Benchmarks
description: Real-WGS typing timings, multi-strain mixture deconvolution accuracy, and microbenchmark latency for kaptor.
author: Tom Stanton
icon: lucide/chart-bar
---

# Benchmarks

All real-WGS benchmarks below were run against all 7 official [Kaptive](https://github.com/klebgenomics/Kaptive) databases installed together in `~/.kaptor/databases.bacz` (832 reference loci across `kpsc_k`, `kpsc_o`, `kosc_k`, `kosc_o`, `ab_k`, `ab_o`, and `ecoli_kps`) on Apple Silicon, with zero cross-species false positives and zero chimeric mosaic calls.

## Real-WGS Typing and Assembly Throughput

| Dataset | Sequencing Input | `sieve` | `screen` (candidates) | `type` | Total `kaptor type` | `kaptor assemble` | Verified Calls |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `SGH10` short (`SRR6307304.fastq.gz`) | 6.12M reads, 0.91 Gb interleaved MiSeq (~166x) | 4.13 s | 0.12 s (31) | 2.00 s | **6.32 s** | **0.045 s** (4 unitigs) | `kpsc_k:KL1` (K1), `kpsc_o:OL2α.2` (O2α) |
| `SGH10` long (`SRR6266393.fastq.gz`) | 300,767 reads, 2.40 Gb Nanopore R9.4 (~437x) | 9.36 s | 2.46 s (31) | 1.56 s | **13.52 s** | **0.179 s** (mDBG) | `kpsc_k:KL1` (K1), `kpsc_o:OL2α.2` (O2α) |
| `SGH10` hybrid (`kpsc_k`, `kpsc_o`) | MiSeq short + `--long` Nanopore R9.4 | 14.52 s | 7.09 s (16) | 3.98 s | **25.74 s** | — | `kpsc_k:KL1` (K1), `kpsc_o:OL2α.2` (O2α) |
| `ST792` (`SRR33236245.fastq.gz`) | 11.06M reads, 1.67 Gb interleaved NovaSeq (~230x) | 6.40 s | 0.15 s (28) | 3.28 s | **9.93 s** | **0.054 s** (10 unitigs) | `kpsc_k:KL25` (K25), `kpsc_o:OL3α/β` (O3αβ) |

> [!NOTE]
> On `SGH10` short reads (`SRR6307304.fastq.gz`), `KL1` carries a genuine 1 bp poly-T insertion inside the phase-variable homopolymer tract of `KL1_16_wcaJ1` (107 of 116 Q30 reads, AF = 0.922), which kaptor flags as `TRUNCATED_GENES` (`!`) while keeping `Typeable` status and 100% completeness.

## Real-WGS Two-Strain Mixture Deconvolution

To test competitive deconvolution on real sequencing noise without whole-genome assembly, `SRR6307304.fastq.gz` (`SGH10`, 0.91 Gb) and `SRR33236245.fastq.gz` (`ST792`, 1.67 Gb) were concatenated and streamed directly over `stdin` (`cat SRR6307304.fastq.gz SRR33236245.fastq.gz | kaptor type`) against all 832 reference loci simultaneously (17.18M reads, 2.58 Gb total).

Typing completed in **15.64 s** (`sieve` 10.31 s, `screen` 0.20 s with 34 candidates, `type` 5.05 s), calling all 4 true loci with 0 false positives across all 7 schemes:

| Scheme | Locus | Type | Expected Depth (Single Run) | Pooled Depth | Expected Scheme Proportion | Called Scheme Proportion | Completeness | Identity |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kpsc_k` | `KL25` | `K25` | 230.37x | 230.56x | 63.23% | **63.62%** | 100.0% | 100.00% |
| `kpsc_k` | `KL1` | `K1` | 133.95x | 133.71x | 36.77% | **36.38%** | 100.0% | 96.17% |
| `kpsc_o` | `OL3α/β` | `O3αβ` | 167.38x | 173.00x | 58.71% | **59.19%** | 100.0% | 92.17% |
| `kpsc_o` | `OL2α.2` | `O2α` | 117.72x | 117.73x | 41.29% | **40.81%** | 100.0% | 99.42% |

Every called scheme proportion landed within 0.5 percentage points of the single-isolate depth ratio, while preserving per-locus amino-acid identities and exact problem flags (`!` on `KL1` and `OL3α/β`).

## Core Engine Microbenchmarks

Synthetic in-memory stage timings from [pytest-benchmark](https://pytest-benchmark.readthedocs.io/) (`benchmarks/test_benchmarks.py`):

| Benchmark | Median | Mean | StdDev | Throughput (OPS) |
| :--- | ---: | ---: | ---: | ---: |
| `test_benchmark_assemble` | 1.01 ms | 1.02 ms | 0.04 ms | 985.1 |
| `test_benchmark_screen` | 1.52 ms | 1.57 ms | 0.31 ms | 637.8 |
| `test_benchmark_type_mixture` | 8.29 ms | 8.35 ms | 0.33 ms | 119.7 |

## Reproducing Locally

```bash
# Run the pytest-benchmark suite
just bench

# Profile stage-by-stage timing on any local FASTQ file
kaptor --verbose type sample_R1.fastq.gz sample_R2.fastq.gz -o calls.bacz --json
kaptor --verbose assemble calls.bacz -o assemblies.bacz --json

# Preview this documentation site locally
just docs-serve
```
