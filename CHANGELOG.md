# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Initial public release preparation: multi-agent editorial pipeline
  (continuity, outline, style, voice, characters, themes, plot, worldbuilding,
  pacing) producing a consolidated `editorial_brief.md` from a manuscript.
- Fully local operation via Ollama (`--local-only`), or bring-your-own-key
  cloud backends.
- Offline test suite (`tools/run_all_tests.py`) and CI ladder (`council ci`).
- Public-domain sample manuscript and showcase briefs.
