# guard_cargo_home.sh — the CARGO_HOME a guard's container build uses.
#
# SOURCED library: option-neutral (no set -e here; a caller's shell is not changed).
#
#   guard_cargo_home JOB_HOME CARGO_HOME HOME
#
# Prints the first non-empty of JOB_HOME (the job's own GUARD_CARGO_HOME, which the
# guard job creates and heals), CARGO_HOME, then $HOME/.cargo. An empty value reads
# as unset, as cargo does. A runner-wide CARGO_HOME (/usr/local/cargo, root-owned)
# is never chosen while the job has its own. All three arguments must be given, and
# HOME must be non-empty: otherwise it returns 1 and prints nothing, so a caller's
# "ch=$(...) || exit 1" stops the step. Case table: check_guard_cargo_home.sh.
guard_cargo_home() {
    if [ "$#" -lt 3 ]; then
        echo "guard_cargo_home: needs JOB_HOME CARGO_HOME HOME (got $#)" >&2
        return 1
    fi
    if [ -z "$3" ]; then
        echo "guard_cargo_home: HOME is empty; no cargo home can be chosen" >&2
        return 1
    fi
    if [ -n "$1" ]; then
        printf '%s\n' "$1"
    elif [ -n "$2" ]; then
        printf '%s\n' "$2"
    else
        printf '%s\n' "$3/.cargo"
    fi
}
