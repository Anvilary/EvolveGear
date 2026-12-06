#!/usr/bin/env bash
# Optional EvolveGear per-profile helper for Bash launchers.

TE_RUNTIME_ROOT="${TE_RUNTIME_ROOT:-${TE_INFRA_HOME:-$HOME}/.local/opt/evolvegear/current/runtime}"
TE_STATE_BASE="${TE_STATE_BASE:-${TE_INFRA_HOME:-$HOME}/.local/state/tokeneconomizer}"
TE_SHARED_DIR="${TE_SHARED_DIR:-${TE_STATE_BASE}/shared}"
TE_CODEX_SHIM_DIR="${TE_CODEX_SHIM_DIR:-}"

_te_is_truthy() {
    case "${1:-}" in
        1|true|TRUE|yes|YES|on|ON) return 0 ;;
        *) return 1 ;;
    esac
}

te_enable_profile() {
    local profile="${1:-}"
    local host="${2:-}"
    local profile_state="${TE_STATE_BASE}/${profile}"
    local default_shared="${TE_INFRA_HOME:-$HOME}/.tokeneconomizer"
    [[ "$profile" =~ ^[A-Za-z0-9_-]+$ ]] || return 2

    mkdir -p -- "$TE_STATE_BASE" "$profile_state" || return
    chmod 700 -- "$TE_STATE_BASE" "$profile_state" || return

    export TE_PROFILE="$profile"
    if [ -z "${TOKENECONOMIZER_HOME:-}" ] || [ "$TOKENECONOMIZER_HOME" = "$default_shared" ] || [ "$TOKENECONOMIZER_HOME" = "${HOME}/.tokeneconomizer" ]; then
        export TOKENECONOMIZER_HOME="$profile_state"
    fi

    if _te_is_truthy "${TE_ENABLE_SHARED:-}" && [ -z "${TE_SHARED_KNOWLEDGE_DIR+x}" ]; then
        mkdir -p -- "$TE_SHARED_DIR" || return
        chmod 700 -- "$TE_SHARED_DIR" || return
        export TE_SHARED_KNOWLEDGE_DIR="$TE_SHARED_DIR"
    fi

    if _te_is_truthy "${CODEX_DISABLE_TOKENECONOMIZER:-}" || _te_is_truthy "${TE_DISABLE:-}"; then
        export TE_DISABLE=1
    fi

    if [ -d "$TE_CODEX_SHIM_DIR" ]; then
        case ":${PATH}:" in
            *":${TE_CODEX_SHIM_DIR}:"*) ;;
            *) export PATH="${TE_CODEX_SHIM_DIR}:${PATH}" ;;
        esac
        if [ -z "${TE_CODEX_CLI:-}" ] && [ -x "${TE_CODEX_SHIM_DIR}/codex" ]; then
            export TE_CODEX_CLI="${TE_CODEX_SHIM_DIR}/codex"
        fi
    fi

    if [ "$host" = "antigravity" ]; then
        export TE_TOOLPRUNE="${TE_TOOLPRUNE:-off}"
        export TE_LOOPGUARD="${TE_LOOPGUARD:-off}"
    fi
}

te_codex_daemon_args() {
    TE_CODEX_DAEMON_ARGS=()
    local arg first_cmd=""
    for arg in "$@"; do
        case "$arg" in
            --no-daemon|--remote|--remote=*)
                return 0
                ;;
            -*)
                ;;
            *)
                if [ -z "$first_cmd" ]; then
                    first_cmd="$arg"
                fi
                ;;
        esac
    done

    case "$first_cmd" in
        app-server|remote-control)
            return 0
            ;;
    esac

    local pid_file="${CODEX_HOME:-$HOME/.codex}/app-server-daemon/daemon.pid"
    [ -r "$pid_file" ] || return 0

    local daemon_pid=""
    daemon_pid="$(sed -n 's/.*"pid":[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$pid_file" | head -n 1)"
    [ -n "$daemon_pid" ] || return 0
    kill -0 "$daemon_pid" 2>/dev/null || return 0
    [ -r "/proc/${daemon_pid}/environ" ] || return 0

    local env_dump
    env_dump="$(tr '\0' '\n' < "/proc/${daemon_pid}/environ" 2>/dev/null || true)"
    if ! printf '%s\n' "$env_dump" | grep -Fqx "TOKENECONOMIZER_HOME=${TOKENECONOMIZER_HOME}"; then
        TE_CODEX_DAEMON_ARGS=(--no-daemon)
        return 0
    fi
    if [ -n "$TE_CODEX_SHIM_DIR" ]; then
        local daemon_path
        daemon_path="$(printf '%s\n' "$env_dump" | sed -n 's/^PATH=//p')"
        case ":${daemon_path}:" in
            *":${TE_CODEX_SHIM_DIR}:"*) ;;
            *) TE_CODEX_DAEMON_ARGS=(--no-daemon) ;;
        esac
    fi
}
