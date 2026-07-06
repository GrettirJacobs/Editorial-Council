# Security Policy

## Reporting a vulnerability

Please report security vulnerabilities **privately** — do not open a public issue
for a security problem.

Use GitHub's private vulnerability reporting: on this repository, open the
**Security** tab → **Report a vulnerability**. That creates a private advisory
visible only to the maintainers.

Please include:

- a description of the issue and its impact,
- steps to reproduce (a minimal proof-of-concept if possible), and
- any suggested remediation.

We aim to acknowledge a report within a few days and will keep you updated as we
investigate and prepare a fix.

## Scope

Council is a local-first tool: it runs on your own machine, and in `--local-only`
mode it makes no non-loopback network calls. The most relevant concerns are:

- handling of untrusted manuscript input,
- credential/secret handling — bring-your-own API keys and Discord tokens live in
  local `.env` / `bot_tokens.json` files that are never committed, and
- any command- or path-injection surface in the pipeline and clerks.

Out of scope: issues that require an attacker to already control the machine
Council runs on, or that depend on third-party model providers you choose to
configure.

## Supported versions

This project is published as point-in-time snapshots. Security fixes are applied
to the latest published snapshot; there are no long-term-support branches.
