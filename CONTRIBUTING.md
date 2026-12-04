# Contributing to Zero-Cloud RAG

We welcome contributions adhering to empirical reproducibility and pre-registration discipline under ACM TALLIP standards.

## 1. Local Development Setup

```bash
conda activate zerocloud
pip install -e ".[s0,scheduler,parser,generator]"
```

## 2. Running Tests, Linting, and Formatting

Before opening a pull request, ensure all automated checks pass:

```bash
# Run full unit test suite
pytest tests/

# Lint and check formatting with Ruff
ruff check src/ scripts/ tests/
ruff format --check src/ scripts/ tests/

# Auto-format code
ruff format src/ scripts/ tests/

# Optional static type checking
mypy src/
```

## 3. Commit Message Convention

All commits must follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:
- `feat(<scope>):` New implementation or capability
- `fix(<scope>):` Bug fix or correction pass
- `docs(<scope>):` Documentation, manuscript updates, or report templates
- `test(<scope>):` Unit tests or benchmark harnesses
- `chore(<scope>):` Repository hygiene, dependencies, or workflows
- `prereg(<scope>):` Pre-registration protocol updates or amendment records

## 4. Branching & Pull Request Workflow

1. Fork the repository and create a feature branch from `main` (`git checkout -b feat/<topic>`).
2. Make your changes cleanly with accompanying unit tests in `tests/`.
3. Verify `pytest tests/`, `ruff check`, and `ruff format --check` succeed cleanly.
4. Submit a Pull Request clearly describing the motivation and empirical impact.
5. **Pre-Registration Discipline:** Any PR modifying files in `docs/PREREGISTRATION.md` or `docs/METRICS_FREEZE.md` requires explicit sign-off by the lead researchers and MUST document the amendment in `docs/PREREG_AMENDMENTS.md`. Unsigned metric alterations will be rejected.
