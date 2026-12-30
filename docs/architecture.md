---
title: Architecture
description: How kaptor's columnar databases, Bloom sieving, competitive mixture deconvolution, alignment-direct QC, and targeted locus assembly fit together.
author: Tom Stanton
icon: lucide/layers
---

# How kaptor Works Under the Hood

kaptor models every step of surface-locus typing as immutable [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) (SoA) [NumPy](https://numpy.org/) containers built on [baclib](https://github.com/tomdstanton/baclib). Heavy sequence loops—decompression, [Bloom filter](https://en.wikipedia.org/wiki/Bloom_filter) sieving, minimizer extraction, seed coloring, read mapping, mixture deconvolution, variant calling, and [de Bruijn graph](https://en.wikipedia.org/wiki/De_Bruijn_graph) compaction—run across CPU cores inside baclib's compiled [Rust](https://www.rust-lang.org/) [SIMD](https://en.wikipedia.org/wiki/Single_instruction,_multiple_data) and [Rayon](https://github.com/rayon-rs/rayon) kernels.

```mermaid
flowchart LR
    DB["~/.kaptor/databases.bacz\n(Databases, 1 Row Group / scheme)"]
    IN["FASTQ / FASTA / GFA / .bacz / stdin\n(SE, PE, interleaved, --long)"]
    S0["Read Sieving\n(ReadIngestor: sparse Bloom sieve + ReadTrimmer)"]
    S1["Candidate Screening\n(ReadScreener: uncapped Pseudoaligner)"]
    H1["ScreenHits .bacz\n(candidates + sieved Reads)"]
    S2["Locus Typing & Deconvolution\n(LocusTyper: ReadMapper + EM/VB + BIC + QC)"]
    H2["LocusCalls .bacz\n(GeneCalls + recruited Reads)"]
    S3["Targeted Locus Assembly\n(LocusAssembler: Short cDBG / Long HPC mDBG)"]
    H3["Assemblies .bacz\n(baclib GFA graphs + SafeWalker walks)"]
    S4["Annotation & Synteny\n(LocusComparator: Hybrid ref + GeneFinder + PairwiseAligner)"]
    H4["LocusComparisons .bacz\n(tracks, genes, homology families, SyntenyEdges)"]
    VIZ["Interactive Diagrams\n(Visualizer: xy HTML / SVG / PNG)"]
    TSV["Tabular Export\n(KaptorTsv / kaptor tsv)"]

    DB --> S0
    IN --> S0
    S0 --> S1
    DB --> S1
    S1 --> H1
    DB --> S2
    H1 --> S2
    S2 --> H2
    H2 --> S3
    S3 --> H3
    H3 --> S4
    H2 --> S4
    DB --> S4
    S4 --> H4
    H4 --> VIZ
    H1 --> TSV
    H2 --> TSV
    H3 --> TSV
    H4 --> TSV
    DB --> TSV
```

## Multi-Scheme Columnar Databases (`Databases` and `Loci`)

Reference schemes are compiled from [Kaptive](https://github.com/klebgenomics/Kaptive) [GenBank](https://www.ncbi.nlm.nih.gov/genbank/) and [TOML](https://toml.io/) files by [`DatabaseCompiler`][kaptor.db.compiler.DatabaseCompiler] (`Tool[AnnotatedSeqs, Databases]`) using baclib's Rust `GenBankReader`. Primary locus records are translated under [NCBI genetic code](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/taxonomy-processing/genetic-codes/) Table 11 (`GeneticCode.BACTERIAL`) and pre-indexed with canonical `NtHash2.DNA` minimizers into a ragged [`Loci`][kaptor.db.models.Loci] batch.

[`Databases`][kaptor.db.models.Databases] packs one or more schemes into a keyed `RaggedBatch` indexed by scheme keyword (`KeyedBase`, `_key_field = "keywords"`). [`DatabaseManager`][kaptor.db.manager.DatabaseManager] persists every installed scheme into a single [Seekable Zstandard](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md) archive at `~/.kaptor/databases.bacz` using `BatchStore(..., row_group_size=1)`:

- **Columnar metadata without unpacking sequences:** commands such as `kaptor db list` and `kaptor db info` read only metadata columns (`keywords`, `versions`, `taxa`, `lengths`) in $O(1)$ RAM.
- **Namespace-safe joint indexing:** active loci across selected schemes are qualified internally as `<keyword>:<locus_id>` so colliding locus names across different taxa (`KL1` in multiple schemes) never collide during pseudoalignment, deconvolution, or assembly.
- **Atomic store updates and schema validation:** installs, updates, and removals rewrite through a temporary sibling file and commit with `os.replace`, leaving the archive consistent on failure; `DatabaseManager` verifies `schema_meta` and physical `.bacz` stream layouts from the `BatchStore` header before loading Row Groups, salvages metadata columns for `"stale"` status reporting, and automatically rebuilds invalidated managed stores.

## Read Ingestion and Uncapped Screening (`ReadIngestor` and `ReadScreener`)

[`ReadIngestor`][kaptor.pipeline.ReadIngestor] unifies single-end, dual-file paired (`R1 R2`), auto-detected interleaved [FASTQ](https://en.wikipedia.org/wiki/FASTQ_format), standalone or hybrid `--long` inputs, `.bacz` result archives, and non-seekable `stdin` pipes:

- **Adaptive Rust FASTQ sieving:** local FASTQ files under the direct-read size ceiling load through baclib's native C `libz`/BGZF/Zstd + Rayon `FastqReader.load()` path, while larger multi-gigabyte files and live `stdin` pipes stream in 64 MiB chunks. Passing `seeder=dbs.seeder` probes only the canonical `(k, w)` minimizers stored in `Databases.bloom_filter()` rather than every dense rolling k-mer, cutting Bloom lookups and false-positive trials roughly 6-fold.
- **Error-model Bloom gating, chemistry stamping, and trimming:** a 64 KiB header peek checks whether an unpaired or `--long` FASTQ carries reads at least 1,000 bp long and derives divergence-tolerant hit floors from `ErrorModel.min_seed_hits` against `dbs.seeder`. `ReadInfo.IS_LONG` and default `ReadInfo.CHEMISTRY` (`ONT` vs `ILLUMINA` when `UNKNOWN`) are stamped automatically, and `ReadTrimmer` runs strictly on short reads (`~reads.is_long_mask`).
- **Uncapped equivalence-class screening:** [`ReadScreener`][kaptor.screen.ReadScreener] matches read minimizers against `Databases.colored_seeds` via `Pseudoaligner` with no secondary-hit cap, preventing conserved flanking genes (`galF`, `ugd`, `rmlABCD`) from starving higher-indexed loci. Exposure-normalized sparse deconvolution shortlists candidates using both rate and depth-invariant relative proportion thresholds, then prunes off-target long reads against candidate seeds via a parallel Rust `UInt64Index` while leaving Bloom-sieved short reads intact for downstream diverged-gene mapping and mate rescue.

The resulting [`ScreenHits`][kaptor.screen.ScreenHits] batch embeds the compact sieved `Reads` in `_shared_fields`, letting `kaptor screen | kaptor type` pass one `.bacz` stream without re-reading raw FASTQ files.

## Competitive Deconvolution and Alignment-Direct QC (`LocusTyper`)

[`LocusTyper`][kaptor.typing.LocusTyper] builds a targeted `MapIndex` over only the shortlisted candidate loci and runs `ReadMapper` with `max_secondary` scaled to the candidate count so multi-mapping reads across homologous flanks are never truncated.

- **Mixture deconvolution and mosaic pruning:** `ReadMappings.deconvolve` solves an exposure-normalized [expectation-maximization](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm) or [variational Bayes](https://en.wikipedia.org/wiki/Variational_Bayesian_methods) mixture model with block-local [Bayesian information criterion](https://en.wikipedia.org/wiki/Bayesian_information_criterion) backward pruning, eliminating chimeric mosaic ghosts while assigning fractional posterior weights to shared reads.
- **Physical and coding integrity directly from alignments:** using posterior-weighted alignments, kaptor evaluates per-CDS `IntervalCoverages`, adjacent-gene `JunctionSupports` (tiling wide non-coding promoters such as `cpsACP` to `wzi` in 150 bp windows), interior soft-clip `Breakpoints` (excluding reference boundary overhangs), and phased coding consequences (`Variants.csq` and `mutated_proteins` under bacterial Table 11). On single-platform runs, `LocusTyper` fits an empirical run `ErrorModel` (`ErrorModel.from_alignments(..., mask_variants=True)`) to calibrate homopolymer stutter and Phred likelihoods; on hybrid short+long runs, `error_model="auto"` applies per-read `ReadInfo.CHEMISTRY` likelihoods in Rust.
- **Noise suppression and competitive read recruitment:** 1–2 ORF mobile-element hitchhikers are rejected below the 25% partial completeness floor, incomplete intra-scheme allelic shadows sharing at least 60% amino-acid identity across every covered gene with a complete dominant call are pruned, and surviving calls recruit physical templates via competitive prior-free template alignment likelihood (`recruit_tie_ratio = 0.95` alongside `recruit_min_weight = 0.05`) with localized difference-array dropout rescue over recombinant mosaic patches, so SNP-informative pairs separate cleanly across co-occurring strains without introducing coverage holes on conserved flanks.

## Targeted Locus Assembly (`LocusAssembler` and `Assemblies`)

[`LocusAssembler`][kaptor.assemble.LocusAssembler] (`Tool[LocusCalls, Assemblies]`) operates per called locus on its recruited `Reads`, dispatching automatically from `ReadInfo.IS_LONG` or explicit `mode`:

- **Short-read cDBG (`Assembler`):** builds a canonical base-space compacted de Bruijn graph with depth-adaptive solid $k$-mer floors, odd-$k$ clamping for short reads, competing boundary-tip clipping (`max_tip_len = 1000`), and dominant-arm 2-path allelic bubble popping (`max_bubble_len = 1500`, `max_bubble_depth_ratio = 1.0`), followed by `< 200 bp` disconnected-island pruning via `Assemblies.subgraphs`.
- **Long-read mDBG (`SeederAssembler`) & hybrid polishing (`Polisher`):** builds a homopolymer-compressed seed-space de Bruijn graph over closed canonical DNA syncmers (`SyncmerSeeder`) with tip clipping and allelic bubble popping (`max_bubble_depth_ratio = 1.0`). On hybrid short+long runs, `LocusAssembler` builds long-first to span flanking repeats and polishes unitigs with recruited short reads via `Polisher(rounds=polisher_rounds, error_model="auto")` (falling back to short-read cDBG if needed); standalone long-read unitigs run 1 round of long-read `Polisher(k=13, w=7)`.
- **Omnitig walks and graph export:** each locus graph is populated with `SafeWalker` omnitig paths (falling back to `NonBranchingWalker` on very large tangled graphs) and concatenated into a standard `baclib` `Assemblies` batch keyed by `<sample>:<db>:<locus>` names (`LocusAssembler.format_name` / `parse_name`), directly writable to `.bacz` or [GFA](https://gfa-spec.github.io/GFA-spec/) and spellable into linear contigs via `WalkSpeller`.

## Locus Annotation, Synteny Comparison, and Visualization (`LocusComparator` and `Visualizer`)

Locus comparison and visualization are strictly decoupled into a headless compute engine and a zero-compute optional renderer:

- **[`LocusComparator`][kaptor.viz.compare.LocusComparator] (`kaptor compare`):** a `baclib` `Tool[tuple[Assemblies | LocusCalls | Genomes | AnnotatedSeqs, Databases], LocusComparisons]` with zero plotting dependencies. On assembled contigs (`WalkSpeller`), it maps reference database CDSs via `ReadMapper`, translates hits with `GeneticCode.BACTERIAL` to classify `NORMAL` / `PARTIAL` / `TRUNCATED` / `NOVEL` states, orients and orders contig pieces colinearly with the reference locus, and runs `GeneFinder(meta=True)` to recover inserted *de novo* ORFs (`TrackGeneState.DE_NOVO`). Cross-track `PairwiseAligner` protein alignments populate [`SyntenyEdges`][kaptor.viz.compare.SyntenyEdges], union-find homology family IDs, colinear horizontal track offsets, and a shared `Genomes` container inside `.bacz`-streamable [`LocusComparisons`][kaptor.viz.compare.LocusComparisons].
- **[`Visualizer`][kaptor.viz.plot.Visualizer] (`kaptor viz`, optional `kaptor[viz]`):** a pure zero-compute renderer powered by `xy` that plots `LocusComparisons` (stacked per-scheme directional gene arrows via `xy.triangle_mesh`, contig piece backbones via `xy.segments`, `% AA identity`-scaled synteny ribbons, and structured hover tooltips), `Genomes`, `AnnotatedSeqs`, `LocusCalls`, and `Assemblies` into interactive `xy.Chart` objects, embeddable `card_html`, standalone tabbed HTML viewers, static SVG/PNG exports, or a local preview server.

## Tabular Export (`KaptorTsv` and `TsvWriter` Subclasses)

Every kaptor `.bacz` container has a matching `TsvWriter` subclass in [`kaptor.tsv`][kaptor.tsv] backed by baclib's Rayon-parallel Rust columnar formatter:

- **[`LocusCallsTsvWriter`][kaptor.tsv.LocusCallsTsvWriter] (`calls`):** tidy 1-row-per-called-locus schema keyed on `(sample, db, locus)` with all bounded ratios (`scheme_proportion`, `sample_proportion`, `completeness`, `coverage`, `identity`) normalized to [0.0, 1.0], closed gene-state counts (`genes_found`, `genes_total`, `partial_genes`, `missing_genes`, `novel_genes`, `truncated_genes`), and pipe-joined `TypingProblem` `flags` (`NONE` when clean).
- **[`ScreenHitsTsvWriter`][kaptor.tsv.ScreenHitsTsvWriter] (`hits`):** candidate-locus screening table keyed on `(sample, db, locus)`.
- **[`AssembliesTsvWriter`][kaptor.tsv.AssembliesTsvWriter] (`loci`, `unitigs`, `links`):** multi-table `Assemblies` graph projections unpacking `(sample, db, locus)` from canonical `<sample>:<db>:<locus>` record names.
- **[`LocusComparisonsTsvWriter`][kaptor.tsv.LocusComparisonsTsvWriter] (`tracks`, `genes`, `edges`):** per-track layout, annotated gene coordinates/states/homology IDs, and pairwise synteny edges.
- **[`DatabasesTsvWriter`][kaptor.tsv.DatabasesTsvWriter] (`databases`, `loci`):** reference store metadata (keyed on `db` with [0.0, 1.0] `id_threshold`) and per-locus reference summary with SIMD-computed `gc`.
- **[`KaptorTsv`][kaptor.tsv.KaptorTsv] (`kaptor tsv`):** auto-detects the `.bacz` batch type, validates homogeneity across multi-archive cohort inputs (`kaptor tsv runs/*.bacz -o cohort.tsv.zst`), and streams Row Groups out of core under a single tab-delimited header.
