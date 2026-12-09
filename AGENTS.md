# VoicePatch Agent Guide

## Purpose

VoicePatch is an open-source, provider-neutral speech-session runtime. It can be
embedded as a Python library or run as a standalone server. The core coordinates
media, perception, STT, backend decisions, TTS, playback, interruption, and
ledger state through replaceable ports.

## Language

- Write code, identifiers, commit-facing text, configuration, tests, and root
  files in English only.

## Start Here

Before answering a codebase question or changing code:

1. Read this file and inspect the relevant public contracts and implementation.
2. Inspect the repository with `rg --files` and locate symbols with `rg`.
3. Check `git status` and preserve unrelated user changes.
4. Read the public contract and its tests before reading concrete adapters.
5. Identify the smallest coherent change and the narrowest useful verification.

## Architecture Boundaries

- `voicepatch.contracts` has no internal VoicePatch dependencies.
- `voicepatch.ports` depends only on contracts and the standard library.
- Core runtime modules depend on contracts and ports, never concrete adapters.
- Adapters implement public ports and do not import runtime internals.
- Composition roots choose adapters; domain code does not.
- Stateful integrations use shared providers plus lightweight session or
  generation handles.
- A session owns one supervised `asyncio.TaskGroup`, a sequential control actor,
  pure state reducers, and explicit asynchronous effects.
- PCM uses bounded data-plane queues and does not pass through the control actor.
- All queues, retries, buffers, and shutdown waits are bounded and observable.
- Blocking inference or provider work must not run on the event loop.
- Conversation policy belongs to the backend. VoicePatch enforces acoustic facts
  and technical invariants only.

If a requested change conflicts with these boundaries, explain the conflict and
update the architecture decision with the owner before implementing it.

## Code Style

- Prefer self-documenting names, small typed units, explicit state, and direct
  control flow.
- Add a docstring only for a genuinely non-obvious public contract or behavior
  that cannot be expressed by the type signature and name.
- Add a comment only for a non-obvious invariant, interoperability constraint,
  safety property, or unavoidable workaround.
- Do not put decision history, rejected alternatives, meeting notes, or design
  essays in source comments. Keep source code focused on executable behavior.
- Do not narrate obvious code or add boilerplate docstrings.
- Keep provider SDK types and NumPy/tensor types inside adapters.
- Preserve the small documented public API; avoid exporting implementation
  details accidentally.

## Git Workflow

- Use short-lived branches and merge pull requests into `main` with squash
  merge. Do not create merge commits or preserve incidental branch commits in
  `main`.
- Format commit subjects and pull request titles as Conventional Commits:
  `<type>[optional scope][!]: <description>`.
- Use `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`, or
  `chore` as the type. Add `!` and a `BREAKING CHANGE:` footer for an incompatible
  public change.
- Keep subjects concise, imperative, lowercase after the colon, and free of a
  trailing period.
- Treat the pull request title as the future squash commit subject. Before
  merging, make sure it describes the complete user-visible or technical
  outcome rather than the implementation steps or branch history.
- Prefer one coherent change per pull request. Put rationale, verification, and
  migration details in the pull request body, not in the title.

## Testing Policy

Tests must be sufficient, not exhaustive.

- Structure every test as Arrange, Act, Assert. Separate the phases with blank
  lines and keep each phase cohesive. Use explicit `# Arrange`, `# Act`, and
  `# Assert` comments only when the boundaries would otherwise be unclear; do
  not add them mechanically to self-evident tests.

Write tests when they protect at least one of the following:

- a public contract or compatibility rule;
- a state transition or technical invariant;
- cancellation, timeout, retry, cleanup, or overload behavior;
- an adapter conformance requirement;
- a bug regression with a stable observable outcome;
- one representative integration path across a real boundary.

Avoid tests that:

- mirror implementation line by line;
- test trivial assignments, constructors, or third-party library behavior;
- enumerate combinations with no distinct risk;
- assert private call order when public behavior is sufficient;
- require cloud secrets or large model downloads in mandatory CI.

Run the narrowest relevant tests first. Run broader contract or integration
suites when a public model, port, state machine, adapter boundary, or composition
root changes. Use virtual time and deterministic fakes instead of real sleeps.

## Observability and Security

- Add metrics and trace events with the behavior they describe.
- Never use session IDs, user IDs, conversation content, or other unbounded
  values as metric labels.
- Do not log raw tokens, arbitrary authentication headers, raw audio, or full
  conversation content by default.
- Keep verified identity separate from untrusted transport metadata.
- Never silently degrade an unsupported capability or replay already audible
  speech after a retry.

## Working With the Plan

- Work on the current phase unless the owner explicitly changes priority.
- Treat each task as an outcome, not a mandate to add abstractions prematurely.
- Do not implement future-phase infrastructure merely because a placeholder
  exists.
- At the end of every phase, before starting the next one:
  1. verify the phase acceptance gate;
  2. reconcile the entire plan with the implementation and test evidence;
  3. remove obsolete assumptions and record newly discovered risks;
  4. refine every task and acceptance check in the immediately following phase;
  5. report the updated plan to the owner.

## Definition of Done

A change is done when:

- the requested behavior works through the intended public boundary;
- architecture boundaries and bounded-resource rules remain intact;
- only risk-appropriate tests were added and relevant checks pass;
- errors, cleanup, metrics, and traces are handled where applicable;
- user-facing documentation or the staged plan is updated when behavior or
  scope changed;
- no unrelated files or user changes were modified.
