"""Deterministic synthetic multi-database GenBank fixtures and paired/long-read simulators."""

import gzip
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from baclib.seq.reads import PairOrientation, ReadChemistry, Reads

from kaptor.db import DatabaseCompiler, Databases

SENSE_CODONS: tuple[bytes, ...] = tuple(
    b"GCT GCC GCA GCG CGT CGC AAT AAC GAT GAC TGT TGC CAA CAG GAA GAG GGT GGC CAT CAC "
    b"ATT ATC CTG TTA AAA AAG ATG TTT TTC CCG TCT TCC ACT ACC TGG TAT TAC GTT GTC GTG".split()
)

RC_TABLE = bytes.maketrans(b"ACGTacgt", b"TGCAtgca")


def revcomp(seq: bytes) -> bytes:
    """Return reverse-complement of a DNA byte sequence."""
    return seq.translate(RC_TABLE)[::-1]


def make_dna(length: int, seed: int) -> bytes:
    """Generate deterministic random DNA of exact `length`."""
    rng = np.random.default_rng(seed)
    return np.frombuffer(b"ACGT", dtype=np.uint8)[rng.integers(0, 4, size=length)].tobytes()


def make_orf(length_aa: int, seed: int) -> bytes:
    """Generate a valid bacterial sense ORF (`ATG` + `length_aa - 1` sense codons + `TAA`)."""
    rng = np.random.default_rng(seed)
    body = b"".join(SENSE_CODONS[int(i)] for i in rng.integers(0, len(SENSE_CODONS), size=length_aa - 1))
    return b"ATG" + body + b"TAA"


def diverge_orf(dna: bytes, aa_frac: float, seed: int) -> bytes:
    """Introduce 1-nt non-synonymous missense substitutions across `aa_frac` of internal codons."""
    n_codons = len(dna) // 3
    rng = np.random.default_rng(seed)
    codons = [dna[i * 3 : (i + 1) * 3] for i in range(n_codons)]
    interior = list(range(2, n_codons - 2))
    n_mut = max(1, int(round(len(interior) * aa_frac)))
    picks = rng.choice(interior, size=min(n_mut, len(interior)), replace=False)
    stops = {b"TAA", b"TAG", b"TGA"}
    for pos in picks.tolist():
        cur = codons[pos]
        for base in b"ACGT":
            if base != cur[1]:
                cand = bytes((cur[0], base, cur[2]))
                if cand not in stops:
                    codons[pos] = cand
                    break
    return b"".join(codons)


def mutate_dna(dna: bytes, frac: float, seed: int) -> bytes:
    """Introduce deterministic single-nucleotide substitutions at fraction `frac` of positions."""
    rng = np.random.default_rng(seed)
    arr = bytearray(dna)
    n_mut = max(1, int(round(len(arr) * frac)))
    bases = b"ACGT"
    for pos in rng.choice(len(arr), size=min(n_mut, len(arr)), replace=False).tolist():
        arr[pos] = bases[(bases.index(arr[pos]) + 1) % 4]
    return bytes(arr)


def inject_stop(dna: bytes, codon_pos: int) -> bytes:
    """Replace `codon_pos` (0-based) inside a sense ORF with an amber stop codon (`TAG`)."""
    off = codon_pos * 3
    return dna[:off] + b"TAG" + dna[off + 3 :]


def inject_frameshift(dna: bytes, nt_pos: int) -> bytes:
    """Insert a single base inside a CDS to trigger a frameshift."""
    return dna[:nt_pos] + b"A" + dna[nt_pos:]


def inject_insertion(seq: bytes, pos: int, ins_len: int = 400, seed: int = 777) -> bytes:
    """Insert an exogenous mobile-element block at `pos` inside `seq`."""
    return seq[:pos] + make_dna(ins_len, seed=seed) + seq[pos:]


def assemble_locus(genes: Sequence[tuple[str, bytes]], spacer_seed: int) -> tuple[bytes, list[tuple[str, int, int]]]:
    """Concatenate `(gene_symbol, dna)` CDS blocks separated by 36 bp intergenic spacers."""
    parts: list[bytes] = []
    coords: list[tuple[str, int, int]] = []
    cursor = 0
    for idx, (sym, dna) in enumerate(genes):
        spacer = make_dna(36, seed=spacer_seed + idx * 17)
        parts.append(spacer)
        cursor += len(spacer)
        start = cursor
        parts.append(dna)
        cursor += len(dna)
        coords.append((sym, start, cursor))
    tail = make_dna(36, seed=spacer_seed + 999)
    parts.append(tail)
    return b"".join(parts), coords


def format_gbk_record(
    locus_id: str,
    seq: bytes,
    coords: Sequence[tuple[str, int, int]],
    *,
    serotype: str | None = None,
    extra: bool = False,
) -> str:
    """Render one synthetic Kaptive-style GenBank record."""
    lines = [
        f"LOCUS       {locus_id:<16}{len(seq)} bp    DNA     linear   BCT 01-JAN-2026",
        f"DEFINITION  Synthetic {locus_id} reference locus.",
        f"ACCESSION   {locus_id}",
        "FEATURES             Location/Qualifiers",
        f"     source          1..{len(seq)}",
    ]
    if extra:
        lines.append(f'                     /note="Extra genes: {locus_id}"')
    else:
        lines.append(f'                     /note="Synthetic locus: {locus_id}"')
        if serotype is not None:
            lines.append(f'                     /note="Synthetic type: {serotype}"')
    for sym, start, end in coords:
        lines.append(f"     CDS             {start + 1}..{end}")
        lines.append(f'                     /gene="{sym}"')
        lines.append(f'                     /product="synthetic {sym} enzyme"')
    lines.append("ORIGIN")
    seq_s = seq.decode("ascii").lower()
    for off in range(0, len(seq_s), 60):
        chunk = seq_s[off : off + 60]
        grouped = " ".join(chunk[i : i + 10] for i in range(0, len(chunk), 10))
        lines.append(f"{off + 1:>9} {grouped}")
    lines.append("//")
    return "\n".join(lines) + "\n"


def write_gbk_toml(
    out_dir: Path,
    keyword: str,
    taxon: int,
    records: Sequence[str],
    *,
    version: str = "1.0.0",
    id_threshold: float = 82.5,
    antigen: str = "K",
) -> tuple[Path, Path]:
    """Write paired `.gbk` and `.toml` Kaptive-schema database files into `out_dir`."""
    gbk = out_dir / f"{keyword}.gbk"
    toml = out_dir / f"{keyword}.toml"
    gbk.write_text("".join(records), encoding="utf-8")
    toml.write_text(
        f'name = "Synthetic {keyword} DB"\n'
        f'keyword = "{keyword}"\n'
        f'genbank = "{gbk.name}"\n'
        f'organism = "Taxon_{taxon}"\n'
        f"taxon = {taxon}\n"
        f'antigen = "{antigen}"\n'
        'pathway = "wzy-dependent"\n'
        f'version = "{version}"\n'
        f"id_threshold = {id_threshold}\n"
        'doi = ["10.0000/synthetic"]\n'
        'owner = "testorg"\n'
        'repo = "synthetic-db"\n'
        'branch = "main"\n'
        '\n[contact]\nname = "Test"\nemail = "test@example.org"\n',
        encoding="utf-8",
    )
    return gbk, toml


def simulate_paired_reads(
    templates: Sequence[tuple[bytes, float]],
    *,
    read_len: int = 150,
    insert_len: int = 320,
    seed: int = 11,
) -> Reads:
    """Simulate deterministic FR paired-end `Reads` at target fold-depth per template sequence."""
    rng = np.random.default_rng(seed)
    r1_ids: list[bytes] = []
    r2_ids: list[bytes] = []
    r1_seqs: list[bytes] = []
    r2_seqs: list[bytes] = []
    q_str = b"I" * read_len
    frag_idx = 0
    for seq, depth in templates:
        if depth <= 0.0 or len(seq) < read_len:
            continue
        eff_ins = min(insert_len, len(seq))
        n_pairs = max(1, int(round(len(seq) * depth / (2.0 * read_len))))
        max_start = max(1, len(seq) - eff_ins + 1)
        starts = np.linspace(0, max_start - 1, num=n_pairs, dtype=np.int32)
        jitter = rng.integers(-8, 9, size=n_pairs)
        starts = np.clip(starts + jitter, 0, max_start - 1)
        for st in starts.tolist():
            frag = seq[st : st + eff_ins]
            r1 = frag[:read_len]
            r2 = revcomp(frag[-read_len:])
            r1_ids.append(f"f{frag_idx}/1".encode())
            r2_ids.append(f"f{frag_idx}/2".encode())
            r1_seqs.append(r1)
            r2_seqs.append(r2)
            frag_idx += 1
    if not r1_ids:
        return Reads.empty()
    b1 = Reads.from_parts(r1_ids, r1_seqs, [q_str] * len(r1_ids), phred_offset=33)
    b2 = Reads.from_parts(r2_ids, r2_seqs, [q_str] * len(r2_ids), phred_offset=33)
    return Reads.from_paired(b1, b2, orientation=PairOrientation.FR, chemistry=ReadChemistry.ILLUMINA)


def write_paired_fastq(
    reads: Reads,
    r1_path: Path,
    r2_path: Path | None = None,
    *,
    gzip_out: bool = False,
) -> None:
    """Write paired `Reads` to dual R1/R2 FASTQ files or a single interleaved FASTQ file."""

    def _fmt(r: Any) -> bytes:
        q = bytes((r.qual.astype(np.uint8) + 33).tobytes())
        return b"@" + bytes(r.id) + b"\n" + bytes(r.seq) + b"\n+\n" + q + b"\n"

    if r2_path is None:
        payload = b"".join(_fmt(reads[i]) for i in range(len(reads)))
        r1_path.write_bytes(gzip.compress(payload) if gzip_out else payload)
        return
    p1 = b"".join(_fmt(reads[i]) for i in range(0, len(reads), 2))
    p2 = b"".join(_fmt(reads[i]) for i in range(1, len(reads), 2))
    r1_path.write_bytes(gzip.compress(p1) if gzip_out else p1)
    r2_path.write_bytes(gzip.compress(p2) if gzip_out else p2)


@pytest.fixture(scope="session")
def sim_panel(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build a 3-scheme synthetic multi-database panel (`sim_a_k`, `sim_a_o`, `sim_b_k`)."""
    root = tmp_path_factory.mktemp("kaptor_panel")
    galF_a = make_orf(200, seed=101)
    ugd_a = make_orf(200, seed=102)
    wzy_1, wzx_1 = make_orf(210, seed=103), make_orf(210, seed=104)
    wzy_2, wzx_2 = make_orf(210, seed=105), make_orf(210, seed=106)
    rmlA_a, rmlB_a = make_orf(200, seed=201), make_orf(200, seed=202)
    wbb_1, wzm_1 = make_orf(205, seed=203), make_orf(205, seed=204)
    wbb_2, wzm_2 = make_orf(205, seed=205), make_orf(205, seed=206)
    galF_b = mutate_dna(galF_a, 0.08, seed=301)
    ugd_b = make_orf(200, seed=302)
    wzy_b1, wzx_b1 = make_orf(210, seed=303), make_orf(210, seed=304)
    wzy_b9, wzx_b9 = make_orf(210, seed=305), make_orf(210, seed=306)
    extra_g = make_orf(180, seed=401)

    kl1_seq, kl1_c = assemble_locus([("galF", galF_a), ("wzy", wzy_1), ("wzx", wzx_1), ("ugd", ugd_a)], 10)
    kl2_seq, kl2_c = assemble_locus([("galF", galF_a), ("wzy", wzy_2), ("wzx", wzx_2), ("ugd", ugd_a)], 20)
    kl12_seq, kl12_c = assemble_locus([("galF", galF_a), ("wzy", wzy_1), ("wzx", wzx_2), ("ugd", ugd_a)], 30)
    ex_seq, ex_c = assemble_locus([("rmpA", extra_g)], 40)

    ol1_seq, ol1_c = assemble_locus([("rmlA", rmlA_a), ("wbb", wbb_1), ("wzm", wzm_1), ("rmlB", rmlB_a)], 50)
    ol2_seq, ol2_c = assemble_locus([("rmlA", rmlA_a), ("wbb", wbb_2), ("wzm", wzm_2), ("rmlB", rmlB_a)], 60)

    b_kl1_seq, b_kl1_c = assemble_locus([("galF", galF_b), ("wzy", wzy_b1), ("wzx", wzx_b1), ("ugd", ugd_b)], 70)
    b_kl9_seq, b_kl9_c = assemble_locus([("galF", galF_b), ("wzy", wzy_b9), ("wzx", wzx_b9), ("ugd", ugd_b)], 80)

    gbk_ak, _ = write_gbk_toml(
        root,
        "sim_a_k",
        1001,
        [
            format_gbk_record("KL1", kl1_seq, kl1_c, serotype="K1"),
            format_gbk_record("KL2", kl2_seq, kl2_c, serotype="K2"),
            format_gbk_record("KL_1_2", kl12_seq, kl12_c, serotype="unknown"),
            format_gbk_record("extra_0", ex_seq, ex_c, extra=True),
        ],
        antigen="K",
    )
    gbk_ao, _ = write_gbk_toml(
        root,
        "sim_a_o",
        1001,
        [
            format_gbk_record("OL101", ol1_seq, ol1_c, serotype="O1"),
            format_gbk_record("OL102", ol2_seq, ol2_c, serotype="O2"),
        ],
        antigen="O",
    )
    gbk_bk, _ = write_gbk_toml(
        root,
        "sim_b_k",
        2002,
        [
            format_gbk_record("KL1", b_kl1_seq, b_kl1_c, serotype="B_K1"),
            format_gbk_record("KL9", b_kl9_seq, b_kl9_c, serotype="B_K9"),
        ],
        antigen="K",
    )
    dbs = Databases.concat(
        [
            DatabaseCompiler.from_genbank(gbk_ak),
            DatabaseCompiler.from_genbank(gbk_ao),
            DatabaseCompiler.from_genbank(gbk_bk),
        ]
    )
    return {
        "root": root,
        "paths": {"sim_a_k": gbk_ak, "sim_a_o": gbk_ao, "sim_b_k": gbk_bk},
        "dbs": dbs,
        "seqs": {
            "sim_a_k:KL1": kl1_seq,
            "sim_a_k:KL2": kl2_seq,
            "sim_a_k:KL_1_2": kl12_seq,
            "sim_a_o:OL101": ol1_seq,
            "sim_a_o:OL102": ol2_seq,
            "sim_b_k:KL1": b_kl1_seq,
            "sim_b_k:KL9": b_kl9_seq,
        },
        "genes": {
            "galF_a": galF_a,
            "ugd_a": ugd_a,
            "wzy_1": wzy_1,
            "wzx_1": wzx_1,
            "galF_b": galF_b,
        },
        "coords": {"sim_a_k:KL1": kl1_c},
    }
