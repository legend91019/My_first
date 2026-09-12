# Security And Artifact Policy

Report security or privacy issues by opening a private issue in the hosting
platform during anonymous review. Do not include live tokens, private keys, SSH
hosts, full environment dumps, or local user paths in the report.

Protected material that must stay outside Git:

- Hugging Face tokens and other API tokens.
- SSH private keys, SSH config, remote hostnames, and login commands.
- Downloaded datasets and gated model files.
- Checkpoints, adapters, `training_state.pt`, predictions, logs with
  environment variables, and compressed result bundles.
- Files that identify authors or institutions while the paper is under
  anonymous review.

Sanitize logs before sharing them. Replace sensitive paths with placeholders
such as `/path/to/runs` and tokens with `<HF_TOKEN>`.
