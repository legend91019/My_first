# Contributing

This repository is prepared for anonymous review. Keep contributions anonymous:
do not add author names, private email addresses, SSH hostnames, personal cache
paths, machine names, or institution-specific paths to source, docs, configs,
logs, or issues.

Before submitting a change:

1. Run the smallest relevant tests first, then the release verification gate.
2. Confirm README commands are either executed locally or explicitly marked as
   dry-run/help commands.
3. Run a token and privacy scan for Hugging Face tokens, API keys, SSH private
   keys, remote hostnames, local absolute user paths, and environment dumps.
4. Do not commit checkpoints, downloaded model weights, predictions, result
   archives, `training_state.pt`, `.env`, or private deployment records.

Use placeholders such as `/path/to/cache` and `DEPLOYMENT.example.json` in
examples. Never paste real tokens into bug reports.
