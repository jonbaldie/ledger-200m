Before changing code, read [the coding standards](CODING_STANDARDS.md).

For changes to [the CLI](ledger.c), check the [input and output formats](docs/USAGE.md) and run `make check`. With downloaded checkpoints, also run `make test-models`.
For model changes, follow the [reproduction guide](research/README.md).

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for `jonbaldie/ledger-200m` (managed with `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role triage vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` at the repo root and `docs/adr/`). See `docs/agents/domain.md`.
