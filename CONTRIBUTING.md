# Contributing to VoicePatch

VoicePatch is alpha software. Keep changes focused, preserve compatibility where
possible, and describe public behavior explicitly when compatibility must change.

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Node.js for browser checks
- Docker with Compose for reference environment changes

## Set up the project

Fork the repository, clone your fork, and create a short-lived branch from an
up-to-date `main`. Contributor access to the upstream repository is not required.

```console
git switch -c feat/short-description
make install
```

`make install` creates the locked development environment and installs the
pre-commit hooks.

## Make a change

- Keep one coherent outcome per pull request.
- Preserve the boundaries between contracts, ports, core runtime, adapters, and
  composition roots.
- Keep provider-specific types inside adapters.
- Prefer self-documenting code over explanatory comments and boilerplate
  docstrings.
- Add only tests that protect public behavior, state transitions, resource
  bounds, cleanup, compatibility, or a reproduced bug.
- Structure tests as Arrange, Act, Assert, using blank lines between phases when
  the separation is not already obvious.

Run the narrowest relevant test while iterating:

```console
uv run pytest tests/path/to/test_file.py
```

Format Python sources before the final check:

```console
make format
```

If a public wire model changes, regenerate and verify the checked-in schemas:

```console
make schemas
make schemas-check
```

If dependencies change, update `uv.lock` and keep it consistent with
`pyproject.toml`.

## Verify the change

Run the full local quality suite:

```console
make check
make pre-commit
```

`make check` runs the quality and test suite used by continuous integration.
`make pre-commit` additionally verifies every configured repository hook.

Run `make container-check` when changing Dockerfiles, Compose files, or the local
reference environment. Model downloads and real-provider benchmarks are opt-in
and do not belong in mandatory checks.

## Commits and pull requests

Use Conventional Commits for commit subjects and pull request titles:

```text
<type>[optional scope][!]: <description>
```

Supported types are `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`,
`ci`, and `chore`. Keep the description imperative, lowercase after the colon,
and free of a trailing period.

Use `!` and a `BREAKING CHANGE:` footer for incompatible public changes. Explain
the reason, verification, compatibility impact, and migration requirements in
the pull request body.

Pull requests are squash-merged into `main`. Treat the pull request title as the
future squash commit subject; it should describe the complete outcome rather
than the branch's individual steps.

Continuous integration runs the locked dependency check, Python quality and
test suite, browser checks, distribution validation, and reference container
build. A pull request is ready for review when its relevant checks pass and its
documentation matches the behavior it introduces.
