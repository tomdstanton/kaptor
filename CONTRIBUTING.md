# Contributing to kaptor

Contributions to kaptor are welcome, from bug reports and documentation refinements to deconvolution improvements, tests, and CLI usability.

## Local Development Setup

kaptor requires Python 3.14+, [uv](https://docs.astral.sh/uv/), [just](https://github.com/casey/just), and [ast-grep](https://ast-grep.github.io/).

```bash
git clone https://github.com/tomdstanton/kaptor.git
cd kaptor
uv sync
uv run prek install
```

## Quality Checks and Testing

Before opening a pull request, run the verification gates via just:

```bash
just lint
just arch
just docs-check
just test
```

Or run every gate in one command:

```bash
just ci
```

## Architectural Guidelines

- Keep every module in `src/kaptor/` 100% class-encapsulated (no floating functions, module-level globals, function-local imports, or `if TYPE_CHECKING:` blocks).
- Keep hot-path data in contiguous [Structure of Arrays](https://en.wikipedia.org/wiki/AoS_and_SoA) [NumPy](https://numpy.org/) buffers subclassing `Struct`, `Batch`, `RaggedBatch`, `Graphs`, and `View` from [baclib](https://github.com/tomdstanton/baclib).
- Keep all `__init__.py` files empty (0 bytes) and enforce file-size caps via `just arch` (`src/kaptor/**/*.py` <= 1,100 LOC, `tests/**/*.py` <= 350 LOC, and `ast-grep scan` via `sgconfig.yml`).
