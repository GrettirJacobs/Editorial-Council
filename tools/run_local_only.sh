#!/usr/bin/env bash
# run_local_only.sh — PD(3) OS-layer egress backstop for pipeline privacy runs.
#
# Two-layer local-only mode (Package D / CV-2):
#   Layer 1 (app): `pipeline.py run <id> --local-only` exports COUNCIL_LOCAL_ONLY=1;
#     every LLM call site in clerks/shared/llm_backends.py refuses non-loopback
#     hosts (LocalOnlyViolation — raise, never fall back).
#   Layer 2 (OS, this script): a root-launched transient systemd service with a
#     cgroup-eBPF firewall — ALL routable egress dropped, loopback preserved so
#     the 127.0.0.1:11435/:11436 local tunnels keep working.
#
# Why sudo/system scope ( recon, 2 families convergent + live-verified):
#   `systemd-run --user` IP firewalling is a SILENT NO-OP for non-root managers
#   (journal: "unit configures an IP firewall, but not running as root");
#   CAP_BPF+CAP_NET_ADMIN gate the cgroup filter regardless of
#   kernel.unprivileged_bpf_disabled, so weakening that sysctl would not help
#   (and this kernel ships CONFIG_BPF_UNPRIV_DEFAULT_OFF=y on purpose).
#
# Why 127.0.0.1/32 + ::1/128 and NOT IPAddressAllow=localhost: `localhost`
#   expands to the whole 127.0.0.0/8, which includes systemd-resolved's stubs
#   at 127.0.0.53/.54 — an open DNS-resolution (exfil) channel through the
#   lockdown. RES_OPTIONS below keeps any stray getaddrinfo() from hanging.
#
# Why the self-test: every systemd path here is warn-and-proceed, never
#   fail-closed. The probes convert that to wrapper-level fail-closed: abort
#   unless external egress is PROVABLY blocked and loopback PROVABLY works.
#
# Side effect (accepted, correct for a privacy mode): Discord notify() is
#   blocked under the firewall; discord_post catches the URLError and the run
#   continues (non-fatal, verified).
#
# Usage:  sudo tools/run_local_only.sh <manuscript_id> [extra pipeline args]
# Optional (the user decision): a narrow sudoers NOPASSWD entry for this exact
# script path so privacy runs can fire unattended.

set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "must run as root (sudo $0 ...) — user-scope IP firewalls do not enforce" >&2
    exit 1
fi
if [[ $# -lt 1 ]]; then
    echo "usage: sudo $0 <manuscript_id> [extra pipeline args]" >&2
    exit 1
fi

RUN_USER="${SUDO_USER:-user}"
RUN_GROUP="$(id -gn "$RUN_USER")"
ORCH_DIR="/home/$RUN_USER/council/clerks/pipeline-orchestrator"
OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11435}"

RUNNER=(systemd-run --quiet --collect --wait --pipe --service-type=exec
        --uid="$RUN_USER" --gid="$RUN_GROUP"
        --working-directory="$ORCH_DIR"
        -E RES_OPTIONS="timeout:1 attempts:1"
        -E OLLAMA_URL="$OLLAMA_URL"
        -p IPAddressDeny=any
        -p "IPAddressAllow=127.0.0.1/32 ::1/128"
        -p NoNewPrivileges=yes)

# --- self-test: the firewall must provably hold before a manuscript touches it
echo "[local-only] probe 1/2: external egress must be blocked..."
if "${RUNNER[@]}" curl -sS --max-time 5 -o /dev/null https://1.1.1.1/ 2>/dev/null; then
    echo "[local-only] ABORT: external egress NOT blocked — firewall is not enforcing" >&2
    exit 1
fi
echo "[local-only] probe 2/2: loopback must stay reachable..."
if ! "${RUNNER[@]}" curl -sS --max-time 5 -o /dev/null "$OLLAMA_URL/api/version"; then
    echo "[local-only] ABORT: loopback Ollama unreachable under the firewall (tunnel down?)" >&2
    exit 1
fi
echo "[local-only] self-test passed — egress locked, loopback alive."

# --- the real run: both layers active (OS firewall + app guard)
exec "${RUNNER[@]}" python3 pipeline.py run "$@" --local-only
