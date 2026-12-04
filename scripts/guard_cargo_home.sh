# guard_cargo_home.sh — the CARGO_HOME a guard's container build uses.
#
# SOURCED library: option-neutral (no set -e here; a caller's shell is not changed).
#
#   guard_cargo_home JOB_HOME CARGO_HOME HOME
#
# Prints the first non-empty of JOB_HOME (the job's own GUARD_CARGO_HOME, which the
# guard job creates and heals), CARGO_HOME, then $HOME/.cargo. An empty value reads
# as unset, as cargo does. A runner-wide CARGO_HOME (/usr/local/cargo, root-owned)
# is never chosen while the job has its own. Case table: check_guard_cargo_home.sh.
guard_cargo_home() {
    if [ -n "${1:-}" ]; then
        printf '%s\n' "$1"
    elif [ -n "${2:-}" ]; then
        printf '%s\n' "$2"
    else
        printf '%s\n' "$3/.cargo"
    fi
}
