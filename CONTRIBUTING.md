# Contributing to Zero-Cloud RAG

We welcome contributions adhering to pre-registration discipline under ACM TALLIP standards.

## 1. Commit Message Convention
All commits must follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:
- `feat(<scope>):` New implementation or capability
- `fix(<scope>):` Bug fix or correction pass
- `docs(<scope>):` Documentation, runbooks, or report templates
- `test(<scope>):` Unit tests or benchmark harnesses
- `chore(<scope>):` Repository hygiene, dependencies, or workflows
- `prereg(<scope>):` Pre-registration protocol updates or amendment records

## 2. Branching Strategy
- `main`: Production and locked pre-registration releases (protected branch).
- `dev`: Primary integration branch for active development.
- `feat/<sprint>-<topic>`: Topic branches branching from `dev` (e.g., `feat/s0-instrumentation`).

## 3. Pull Request Requirements
- Every PR must pass all CI checks (`ruff`, `ruff-format`, `mypy`, `pytest`).
- **Pre-Registration Discipline:** Any PR modifying files in `docs/PREREGISTRATION.md` or `docs/METRICS_FREEZE.md` requires explicit sign-off by the lead researcher and MUST increment the pre-registration revision tag in `docs/PREREG_AMENDMENTS.md`. Unsigned metric alterations will be rejected.
