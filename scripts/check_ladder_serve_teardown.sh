#!/usr/bin/env bash
# guard-tree: serial
# (guard_tree.sh runs this guard after the pool, alone (#4046), isolating its subprocess teardowns.)
# check_ladder_serve_teardown.sh — `ladder_serve_teardown` must never print `clean`
# while a process it launched is alive (#3943).
#
# WHY. The teardown used to infer liveness from the PORT: kill the wrapper, and if
# /health does not answer, print `clean`. The health-wait timeout calls it for a
# server that never answered /health — a server still LOADING has not bound its port,
# so it "was gone" on the first poll while it kept loading. gx10's qwen35-27b-q4km log
# shows the server reach "listening" after the probe had given up and declared
# `clean`. Killing flock releases the GPU LOCK; it does not stop `apr serve`, which is
# re-parented to init and keeps its VRAM.
#
# WHAT THIS CHECKS, AND WHY IT IS NOT A GREP. It extracts the SHIPPED function from
# model_ladder.sh and runs it against real processes arranged the way the ladder
# arranges them — a backgrounded function whose `$!` is the wrapper, flock under it,
# the server under that — and asserts BOTH the printed verdict AND what is actually
# still running afterwards. A verdict test alone is the defect: the old code printed a
# plausible verdict.
#
# Every fake server binds kernel port 0 (unlistening while loading -> ECONNREFUSED, no port theft),
# writes pid and port atomically, self-ends after $FAKE_TTL_S s, and is ended by recorded pid
# (#5108) with wait for exit; $DEADLINE_S guards each case against a hang.
#   loading    waits for port/pid told (bound, not listening) -> `escalated`, DEAD
#   listening  waits for port/pid told and /health 200        -> `escalated`, DEAD
#   exits      $! is the server; waits for port/pid + /health -> `clean`, DEAD
#   foreign    listener from another cwd; waits for /health   -> `failed`, ALIVE (then ended)
#   orphaned   wrapper killed before teardown while marked server loads (case A), wrong-port/wrong-run
#              bystanders untouched -> `escalated`, DEAD; wrong-cwd marked server -> `failed`, ALIVE
#   late-fork  wrapper blocked on lock; lock freed on teardown turn 1 after tree walk (case B),
#              waits for late server pid/port                 -> `escalated`, server DEAD
#
# THE HEALTH WAIT (#3943 b) is checked the same way: the shipped
# `ladder_serve_wait_health` is driven per turn (overriding `sleep` in the case subshell):
#   slow-log   port told, per-turn log flush acks past stall, then listen+/health -> ready (>stall)
#   slow-cpu   same, SILENT: per-turn /proc/self/stat jiffy acks past stall       -> ready (>stall)
#   hung       port told (silent, idle sleep), then stall declared                -> stalled
#   dies       port told (alive turn 0), exit on turn 1 + waited dead             -> died (turn 1)
#   forever    port told, per-turn log flush acks without ever listening          -> ceiling (exact)
#
#   cleanup    this guard's own EXIT trap, called in a subshell -> leaves $TMP; called
#              in its own shell -> removes it (#5017)
#   leftover   checks every recorded $TMP/*.pid immediately after cases wait gone (#5108)
#
# --self-test plants five faults with exact exit/case checks: cleanup no-own-shell (rc 11),
# cleanup no-op (rc 12), teardown tree=() (rc 1, only loading), teardown no-mark-scan
# (rc 1, only orphaned and late-fork), and wait log-only (rc 1, only slow-cpu).
#
# Exit: 0 all cases as expected · 1 a case landed wrong · 2 could not check.
#       --self-test: 0 when every planted regression turns this RED, 1 otherwise.
set -euo pipefail

SCRIPT="scripts/model_ladder.sh"
SELF_TEST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --script) [ $# -ge 2 ] || { echo "--script needs a value" >&2; exit 2; }; SCRIPT="$2"; shift 2 ;;
    --self-test) SELF_TEST=1; shift ;;
    -h|--help) awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "check_ladder_serve_teardown: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

for tool in flock python3 curl pgrep ss; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "  cannot check: '$tool' is not installed" >&2
    exit 2
  fi
done

extract_teardown() {
  local src="$1" body
  [ -f "$src" ] || { echo "  cannot read $src" >&2; return 2; }
  body=$(awk '/^ladder_serve_teardown\(\) \{/{f=1} f{print} f && /^\}$/{exit}' "$src")
  # Anti-vacuity: an extraction that lost the function tests nothing.
  if ! grep -q 'printf .clean.' <<< "$body" || ! grep -q 'kill' <<< "$body"; then
    echo "  the extracted teardown does not print 'clean' or signal anything — this check no longer knows what it is running" >&2
    return 2
  fi
  printf '%s\n' "$body"
}

TMP=$(mktemp -d)
# Every fake process writes its own pid at start (*.pid under $TMP); cleanup signals those pids and nothing found by
# name (#5108). A pid is signalled only while its args still name this run's fake, so a recycled pid is left alone.
reap_pidfile() { # reap_pidfile <file> [sig]
  local p sig="${2:-KILL}"
  [ -s "$1" ] || return 0
  read -r -t 5 p < "$1" || return 0
  case "$p" in ''|*[!0-9]*) return 0 ;; esac
  case "$(ps -o args= -p "$p" 2>/dev/null)" in *"$TMP/fake_"*) { kill -s "$sig" "$p" || true; } 2>/dev/null ;; esac
}
# The EXIT trap acts in this guard's own shell and nowhere else (#5017). A child forked for
# `cmd &` keeps the trap until it execs, and `foreign` TERMs its `sleep 30 &` at once: a TERM
# that lands before the exec would run cleanup in the child, killing the foreign listener and
# removing $TMP under the cases still running (the #5012 race). In that child $$ is still this
# shell's pid and BASHPID is the child's own; a bash without BASHPID keeps the old behaviour.
cleanup() {
  [ "${BASHPID:-$$}" = "$$" ] || return 0
  local f; for f in "$TMP"/*.pid; do [ -f "$f" ] && reap_pidfile "$f"; done; rm -rf "$TMP"
}
trap cleanup EXIT

cat > "$TMP/fake_server.py" <<'PY'
import http.server, os, signal, socket, socketserver, sys, time
mode, pidf, portf, ttl = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sdir = sys.argv[5] if len(sys.argv) > 5 else ""
signal.alarm(ttl)
if mode.endswith("-dir"):
    os.chdir(sdir)
    mode = mode[:-4]
def put(p, s):
    with open(p + ".tmp", "w") as f:
        f.write(s + "\n")
    os.replace(p + ".tmp", p)
def jif():
    with open("/proc/self/stat") as f:
        v = f.read().rsplit(")", 1)[1].split()
    return int(v[11]) + int(v[12])
put(pidf, str(os.getpid()))
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
port = sock.getsockname()[1]
if mode in ("loading", "hung"):
    put(portf, str(port))
    time.sleep(ttl)
    sys.exit(0)
step = 0
if mode != "listening":
    put(portf, str(port))
    while True:
        step += 1
        req = os.path.join(sdir, "req.%d" % step)
        while not os.path.exists(req):
            time.sleep(0.01)
        with open(req) as f:
            cmd = f.read().strip()
        if cmd == "die":
            sys.exit(3)
        if cmd == "listen":
            break
        if mode in ("slow-log", "forever"):
            print("loading layer %d" % step, flush=True)
        elif mode == "slow-cpu":
            j0 = jif()
            while jif() <= j0:
                sum(pow(i, 2) for i in range(10000))
        put(os.path.join(sdir, "ack.%d" % step), "ok")
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
srv = socketserver.TCPServer(("127.0.0.1", port), H, bind_and_activate=False)
srv.socket.close()
srv.socket = sock
srv.server_activate()
put(portf if mode == "listening" else os.path.join(sdir, "ack.%d" % step), str(port))
with srv:
    srv.serve_forever()
PY

DEADLINE_S=60
FAKE_TTL_S=120
fake_locked() {
  flock -w "$DEADLINE_S" "$1" python3 "$TMP/fake_server.py" "$2" "$3" "$4" "$FAKE_TTL_S"
}
fake_locked_wait() {
  flock -w "$DEADLINE_S" "$1" python3 "$TMP/fake_server.py" "$2" "$3" "$4" "$FAKE_TTL_S"
  :
}
alive() { kill -0 "$1" 2>/dev/null; }
alive_yn() {
  if kill -0 "$1" 2>/dev/null; then REPLY=yes; else REPLY=no; fi
}
show_log() {
  local f="$1" line IFS
  line=""
  IFS=""
  [ -s "$f" ] || return 0
  while read -r -t 5 line || [ -n "$line" ]; do
    printf '    | %s\n' "$line"
  done < <(tail -n 10 < "$f" 2>/dev/null)
}
wait_file() { # <path> <owner-pid> [end-sec]
  local f="$1" own end
  own="$2"
  end="${3:-$((SECONDS+DEADLINE_S))}"
  while [ ! -s "$f" ]; do
    [ -z "$own" ] || alive "$own" || return 1
    [ "$SECONDS" -lt "$end" ] || return 1
    command sleep 0.05
  done
}
wait_health() { # <port> <owner-pid> [end-sec]
  local port="$1" own end
  own="$2"
  end="${3:-$((SECONDS+DEADLINE_S))}"
  while :; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      return 0
    fi
    [ -z "$own" ] || alive "$own" || return 1
    [ "$SECONDS" -lt "$end" ] || return 1
    command sleep 0.05
  done
}
is_gone() { # <pid>
  local st
  st=$(ps -o stat= -p "$1" 2>/dev/null; true)
  case "$st" in ''|Z*) return 0 ;; *) return 1 ;; esac
}
wait_gone() { # <pid>
  local p="$1" end
  end=$((SECONDS+DEADLINE_S))
  case "$p" in ''|*[!0-9]*) return 0 ;; esac
  while ! is_gone "$p"; do
    [ "$SECONDS" -lt "$end" ] || return 1
    command sleep 0.05
  done
}
end_fake() { # <pidfile> <wrapper-pid> [sig]
  local pf="$1" wp sig fp
  wp="$2"
  sig="${3:-KILL}"
  fp=""
  if [ -s "$pf" ]; then
    read -r -t 5 fp < "$pf" || true
  fi
  reap_pidfile "$pf" "$sig"
  if [[ "$sig" != "KILL" ]] && ! wait_gone "$fp"; then
    reap_pidfile "$pf" KILL
  fi
  wait_gone "$fp" || true
  if [ -n "$wp" ]; then
    if [[ "$wp" != "$fp" ]] && alive "$wp"; then
      { kill -s "$sig" "$wp" || true; } 2>/dev/null
    fi
    { wait "$wp" || true; } 2>/dev/null
    wait_gone "$wp" || true
  fi
}
await_server() { # <name> <portf> <errf> <owner-pid> <need-health:0|1> -> sets REPLY=port
  local name="$1" portf errf own needh
  portf="$2"
  errf="$3"
  own="$4"
  needh="$5"
  if ! wait_file "$portf" "$own"; then
    echo "  $name: fake server never reported its port" >&2
    show_log "$errf" >&2
    return 1
  fi
  read -r -t 5 REPLY < "$portf"
  if [ "$needh" -eq 1 ] && ! wait_health "$REPLY" "$own"; then
    echo "  $name: fake server never answered /health" >&2
    show_log "$errf" >&2
    return 1
  fi
}

run_locked_case() { # <mode> <tag> <need-health:0|1>
  local cname="$1" tag needh pid port spid td cend
  tag="$2"
  needh="$3"
  cend=$((SECONDS+DEADLINE_S))
  fake_locked "$TMP/$tag.lock" "$cname" "$TMP/$tag.pid" "$TMP/$tag.port" > "$TMP/$tag.err" 2>&1 &
  pid=$!
  if ! await_server "$cname" "$TMP/$tag.port" "$TMP/$tag.err" "$pid" "$needh"; then
    end_fake "$TMP/$tag.pid" "$pid"
    return 2
  fi
  port="$REPLY"
  read -r -t 5 spid < "$TMP/$tag.pid"
  td=$(
    # Skip the pre-escalation 1 s grace ticks once the wrapper is dead (the server is meant to survive them); keep turns after escalation TERM real.
    _escalated=0
    kill() {
      if [ $# -gt 0 ] && [[ "$1" != "-0" ]]; then
        if [ $# -gt 1 ] || [[ "$1" != "$pid" ]]; then
          _escalated=1
        fi
      fi
      command kill "$@"
    }
    sleep() {
      [ "$SECONDS" -lt "$cend" ] || exit 124
      if [ "$_escalated" -eq 0 ] && ! alive "$pid"; then
        command sleep 0.01
      else
        command sleep 1
      fi
    }
    ladder_serve_teardown "$pid" "$port"
  ) || true
  if [[ "$td" != "escalated" ]] || alive "$spid"; then
    alive_yn "$spid"
    echo "  FAIL $cname: teardown='$td', server alive=$REPLY — want 'escalated' and dead"
    show_log "$TMP/$tag.err"
    end_fake "$TMP/$tag.pid" "$pid"
    return 1
  fi
  echo "  ok   $cname: '$td', server dead"
  end_fake "$TMP/$tag.pid" "$pid"
}

run_orphaned_case() { # Case A: wrapper killed before teardown while marked server loads + wrong-port/run bystanders + wrong-cwd marked -> failed+alive
  local pfx="$TMP/$1-orphan" pid port wport b2port spid td td2 ppid wppid b1 b2 b3 b1p b2p b3p fdir=/tmp kp ok=1 cend
  local -a wkids
  cend=$((SECONDS+DEADLINE_S))
  if [[ "$PWD" = /tmp ]]; then
    fdir=/
  fi
  python3 "$TMP/fake_server.py" loading "$pfx-port.pid" "$pfx-port.port" "$FAKE_TTL_S" > "$pfx-port.err" 2>&1 &
  ppid=$!
  python3 "$TMP/fake_server.py" loading "$pfx-wport.pid" "$pfx-wport.port" "$FAKE_TTL_S" > "$pfx-wport.err" 2>&1 &
  wppid=$!
  if ! await_server orphaned "$pfx-port.port" "$pfx-port.err" "$ppid" 0 \
    || ! await_server orphaned-wport "$pfx-wport.port" "$pfx-wport.err" "$wppid" 0; then
    end_fake "$pfx-port.pid" "$ppid" TERM
    end_fake "$pfx-wport.pid" "$wppid" TERM
    return 2
  fi
  read -r -t 5 port < "$pfx-port.port"
  read -r -t 5 wport < "$pfx-wport.port"
  b2port=$((port+1))
  if [ "$b2port" -eq "$wport" ]; then
    b2port=$((port+2))
  fi

  # Primary marked server + wrong-cwd marked server (on wport) + wrong-port/wrong-run bystanders in parallel.
  export LADDER_SERVE_MARK="$$:$port"
  fake_locked_wait "$pfx.lock" loading "$pfx.pid" "$pfx.port" > "$pfx.err" 2>&1 &
  pid=$!
  export LADDER_SERVE_MARK="$$:$wport"
  python3 "$TMP/fake_server.py" loading-dir "$pfx-b1.pid" "$pfx-b1.port" "$FAKE_TTL_S" "$fdir" > "$pfx-b1.err" 2>&1 &
  b1=$!
  export LADDER_SERVE_MARK="$$:$b2port"
  python3 "$TMP/fake_server.py" loading "$pfx-b2.pid" "$pfx-b2.port" "$FAKE_TTL_S" > "$pfx-b2.err" 2>&1 &
  b2=$!
  export LADDER_SERVE_MARK="0:$port"
  python3 "$TMP/fake_server.py" loading "$pfx-b3.pid" "$pfx-b3.port" "$FAKE_TTL_S" > "$pfx-b3.err" 2>&1 &
  b3=$!
  unset LADDER_SERVE_MARK
  if ! await_server orphaned "$pfx.port" "$pfx.err" "$pid" 0 \
    || ! await_server orphaned-b1 "$pfx-b1.port" "$pfx-b1.err" "$b1" 0 \
    || ! await_server orphaned-b2 "$pfx-b2.port" "$pfx-b2.err" "$b2" 0 \
    || ! await_server orphaned-b3 "$pfx-b3.port" "$pfx-b3.err" "$b3" 0; then
    end_fake "$pfx-b1.pid" "$b1" TERM
    end_fake "$pfx-b2.pid" "$b2" TERM
    end_fake "$pfx-b3.pid" "$b3" TERM
    end_fake "$pfx.pid" "$pid"
    end_fake "$pfx-port.pid" "$ppid" TERM
    end_fake "$pfx-wport.pid" "$wppid" TERM
    return 2
  fi
  read -r -t 5 spid < "$pfx.pid"
  read -r -t 5 b1p < "$pfx-b1.pid"
  read -r -t 5 b2p < "$pfx-b2.pid"
  read -r -t 5 b3p < "$pfx-b3.pid"

  # Kill flock so wrapper exits and primary server is re-parented to init while still loading.
  mapfile -t wkids < <(pgrep -P "$pid" 2>/dev/null)
  for kp in "${wkids[@]}"; do
    if [[ "$kp" != "$spid" ]]; then
      { kill -9 "$kp" || true; } 2>/dev/null
      wait_gone "$kp" || true
    fi
  done
  { wait "$pid" || true; } 2>/dev/null
  wait_gone "$pid" || true
  if ! alive "$spid"; then
    echo "  orphaned: primary server died with wrapper" >&2
    show_log "$pfx.err" >&2
    end_fake "$pfx-b1.pid" "$b1" TERM
    end_fake "$pfx-b2.pid" "$b2" TERM
    end_fake "$pfx-b3.pid" "$b3" TERM
    end_fake "$pfx-port.pid" "$ppid" TERM
    end_fake "$pfx-wport.pid" "$wppid" TERM
    return 2
  fi

  td=$(
    sleep() {
      [ "$SECONDS" -lt "$cend" ] || exit 124
      command sleep 1
    }
    ladder_serve_teardown "$pid" "$port"
  ) || true

  if [[ "$td" != "escalated" ]] || alive "$spid"; then
    alive_yn "$spid"
    echo "  FAIL orphaned: teardown='$td', server alive=$REPLY — want 'escalated' and dead"
    show_log "$pfx.err"
    ok=0
  elif ! alive "$b2p" || ! alive "$b3p"; then
    echo "  FAIL orphaned: teardown signalled a bystander (wrong-port/wrong-run)"
    ok=0
  else
    td2=$(
      sleep() {
        [ "$SECONDS" -lt "$cend" ] || exit 124
        command sleep 1
      }
      ladder_serve_teardown "$pid" "$wport"
    ) || true
    if [[ "$td2" != "failed" ]] || ! alive "$b1p"; then
      alive_yn "$b1p"
      echo "  FAIL orphaned: wrong-cwd marked teardown='$td2', alive=$REPLY — want 'failed' and alive"
      show_log "$pfx-b1.err"
      ok=0
    else
      echo "  ok   orphaned: '$td', server dead, bystanders untouched, wrong-cwd '$td2'+alive"
    fi
  fi
  end_fake "$pfx.pid" "$pid"
  end_fake "$pfx-b1.pid" "$b1" TERM
  end_fake "$pfx-b2.pid" "$b2" TERM
  end_fake "$pfx-b3.pid" "$b3" TERM
  end_fake "$pfx-port.pid" "$ppid" TERM
  end_fake "$pfx-wport.pid" "$wppid" TERM
  [ "$ok" -eq 1 ]
}

run_late_fork_case() { # Case B: lock frees on turn 1 of teardown sleep, after initial tree walk
  local pfx="$TMP/$1-late" pid port spid td hpid ppid flpid hdir cend
  local -a wkids
  hdir="$pfx.steps"
  cend=$((SECONDS+DEADLINE_S))
  flpid=""
  mkdir -p "$hdir"

  python3 "$TMP/fake_server.py" loading "$pfx-port.pid" "$pfx-port.port" "$FAKE_TTL_S" > "$pfx-port.err" 2>&1 &
  ppid=$!
  flock -w "$DEADLINE_S" "$pfx.lock" python3 "$TMP/fake_server.py" dies "$pfx-hold.pid" "$pfx-hold.port" "$FAKE_TTL_S" "$hdir" > "$pfx-hold.err" 2>&1 &
  hpid=$!
  if ! await_server late-fork "$pfx-port.port" "$pfx-port.err" "$ppid" 0 \
    || ! await_server late-fork "$pfx-hold.port" "$pfx-hold.err" "$hpid" 0; then
    end_fake "$pfx-hold.pid" "$hpid"
    end_fake "$pfx-port.pid" "$ppid" TERM
    return 2
  fi
  read -r -t 5 port < "$pfx-port.port"

  export LADDER_SERVE_MARK="$$:$port"
  fake_locked_wait "$pfx.lock" loading "$pfx.pid" "$pfx.port" > "$pfx.err" 2>&1 &
  pid=$!
  unset LADDER_SERVE_MARK

  while :; do
    mapfile -t wkids < <(pgrep -P "$pid" 2>/dev/null)
    if [ "${#wkids[@]}" -gt 0 ]; then
      flpid="${wkids[0]}"
      break
    fi
    alive "$pid" || break
    [ "$SECONDS" -lt "$cend" ] || break
    command sleep 0.05
  done
  if [ -z "$flpid" ] || [ -e "$pfx.pid" ]; then
    echo "  late-fork: wrapper did not block on lock before teardown" >&2
    show_log "$pfx.err" >&2
    if [ -n "$flpid" ]; then
      { kill -9 "$flpid" || true; } 2>/dev/null
      wait_gone "$flpid" || true
    fi
    end_fake "$pfx-hold.pid" "$hpid"
    end_fake "$pfx.pid" "$pid"
    end_fake "$pfx-port.pid" "$ppid" TERM
    return 2
  fi

  td=$(
    _turn=0
    _escalated=0
    release_lock() {
      [ ! -f "$hdir/req.1" ] || return 0
      printf 'die\n' > "$hdir/req.1.tmp"
      mv -f "$hdir/req.1.tmp" "$hdir/req.1"
      wait_gone "$hpid" || true
      wait_file "$pfx.port" "$flpid" "$cend" || true
    }
    kill() {
      if [ $# -gt 0 ] && [[ "$1" != "-0" ]]; then
        if [ $# -gt 1 ] || [[ "$1" != "$pid" ]]; then
          _escalated=1
        fi
      fi
      command kill "$@"
    }
    sleep() {
      _turn=$((_turn+1))
      [ "$SECONDS" -lt "$cend" ] || exit 124
      if [ "$_turn" -eq 1 ]; then
        release_lock
      elif [ "$_escalated" -eq 0 ] && ! alive "$pid"; then
        command sleep 0.01
      else
        command sleep 1
      fi
    }
    # Under the tree=() plant the grace loop exits without sleeping, so free the lock before the mark scan instead.
    grep() {
      release_lock
      command grep "$@"
    }
    ladder_serve_teardown "$pid" "$port"
  ) || true

  if [ ! -s "$pfx.pid" ]; then
    echo "  late-fork: late server never started after lock release" >&2
    show_log "$pfx.err" >&2
    end_fake "$pfx-hold.pid" "$hpid"
    end_fake "$pfx.pid" "$pid"
    end_fake "$pfx-port.pid" "$ppid" TERM
    return 2
  fi
  read -r -t 5 spid < "$pfx.pid"
  if [[ "$td" != "escalated" ]] || alive "$spid"; then
    alive_yn "$spid"
    echo "  FAIL late-fork: teardown='$td', server alive=$REPLY — want 'escalated' and dead"
    show_log "$pfx.err"
    end_fake "$pfx-hold.pid" "$hpid"
    end_fake "$pfx.pid" "$pid"
    end_fake "$pfx-port.pid" "$ppid" TERM
    return 1
  fi
  echo "  ok   late-fork: '$td', server dead"
  end_fake "$pfx-hold.pid" "$hpid"
  end_fake "$pfx.pid" "$pid"
  end_fake "$pfx-port.pid" "$ppid" TERM
}

run_cases() { # <teardown-function-body> -> 0 all landed, 1 wrong verdict, 2 could not check
  local body="$1" fails=0 r port pid td fpid fdir=/tmp cname rtag
  rtag="${BASHPID:-$$}"
  # bashrs SEC001: evals a function body extracted by awk from this repo's own scripts/model_ladder.sh, so the real function is under test; no external input.
  # bashrs disable-next-line=SEC001
  eval "$body"

  for cname in loading listening; do
    r=0
    if [[ "$cname" = loading ]]; then
      run_locked_case loading "$rtag-load" 0 || r=$?
    else
      run_locked_case listening "$rtag-listen" 1 || r=$?
    fi
    if [ "$r" -eq 2 ]; then return 2; fi
    if [ "$r" -ne 0 ]; then fails=1; fi
  done

  # exits
  python3 "$TMP/fake_server.py" listening "$TMP/$rtag-exit.pid" "$TMP/$rtag-exit.port" "$FAKE_TTL_S" > "$TMP/$rtag-exit.err" 2>&1 &
  pid=$!
  if ! await_server exits "$TMP/$rtag-exit.port" "$TMP/$rtag-exit.err" "$pid" 1; then
    end_fake "$TMP/$rtag-exit.pid" "$pid"
    return 2
  fi
  port="$REPLY"
  td=$(ladder_serve_teardown "$pid" "$port") || true
  if [[ "$td" != "clean" ]] || alive "$pid"; then
    alive_yn "$pid"
    echo "  FAIL exits: teardown='$td', server alive=$REPLY — want 'clean' and dead"
    show_log "$TMP/$rtag-exit.err"
    fails=1
  else
    echo "  ok   exits: '$td', server dead"
  fi
  end_fake "$TMP/$rtag-exit.pid" "$pid"

  # foreign
  if [[ "$PWD" = /tmp ]]; then
    fdir=/
  fi
  python3 "$TMP/fake_server.py" listening-dir "$TMP/$rtag-foreign.pid" "$TMP/$rtag-foreign.port" "$FAKE_TTL_S" "$fdir" > "$TMP/$rtag-foreign.err" 2>&1 &
  fpid=$!
  if ! await_server foreign "$TMP/$rtag-foreign.port" "$TMP/$rtag-foreign.err" "$fpid" 1; then
    end_fake "$TMP/$rtag-foreign.pid" "$fpid" TERM
    return 2
  fi
  port="$REPLY"
  sleep "$DEADLINE_S" >/dev/null 2>&1 &
  pid=$!
  td=$(ladder_serve_teardown "$pid" "$port") || true
  if [[ "$td" != "failed" ]] || ! alive "$fpid"; then
    alive_yn "$fpid"
    echo "  FAIL foreign: teardown='$td', foreign alive=$REPLY — want 'failed' and the foreign listener untouched"
    show_log "$TMP/$rtag-foreign.err"
    fails=1
  else
    echo "  ok   foreign: '$td', foreign listener untouched"
  fi
  end_fake "" "$pid"
  end_fake "$TMP/$rtag-foreign.pid" "$fpid" TERM

  for cname in orphaned late-fork; do
    r=0
    if [[ "$cname" = orphaned ]]; then
      run_orphaned_case "$rtag" || r=$?
    else
      run_late_fork_case "$rtag" || r=$?
    fi
    if [ "$r" -eq 2 ]; then return 2; fi
    if [ "$r" -ne 0 ]; then fails=1; fi
  done

  return "$fails"
}

extract_cleanup() { # <guard file> -> its cleanup(), so the row below runs the shipped trap
  local body
  body=$(awk '/^cleanup\(\) \{/{f=1} f{print} f && /^\}$/{exit}' "$1")
  if ! grep -qE 'rm +-rf +"\$TMP"' <<< "$body"; then
    echo "  the extracted cleanup removes nothing — this check no longer knows what it is running" >&2
    return 2
  fi
  printf '%s\n' "$body"
}

# THE CLEANUP ROW (#5017) neither forks nor TERMs, so it cannot race the scheduler. It loads
# cleanup into a fresh shell whose $TMP is a scratch dir under /tmp, calls it in a subshell,
# where $$ is still that shell's pid exactly as in the forked child, and needs the dir kept;
# then calls it in that shell and needs the dir gone. Exit 11: the subshell removed it.
# 12: the shell's own call left it. 13: the body defined no cleanup. 14: scratch dir failed.
cleanup_case() { # <cleanup-function-body> -> 0 if it acts in its own shell only
  local d rc=0
  d=$(mktemp -d /tmp/ladder-cleanup.XXXXXX) || return 14
  TMP="$d" bash -c '. <(printf "%s\n" "$1"); declare -F cleanup > /dev/null || exit 13
    ( cleanup ); [ -d "$TMP" ] || exit 11; cleanup; [ ! -d "$TMP" ] || exit 12' cleanup-case "$1" > /dev/null 2>&1 || rc=$?
  case "$d" in /tmp/ladder-cleanup.?*) rm -rf -- "${d:?}" ;; esac
  return "$rc"
}

extract_wait() {
  local src="$1" body
  body=$(awk '/^ladder_tree_jiffies\(\) \{/{f=1} /^ladder_serve_wait_health\(\) \{/{f=1} f{print} f && /^\}$/{f=0}' "$src")
  if ! grep -q 'printf .ready' <<< "$body" || ! grep -q 'ladder_tree_jiffies()' <<< "$body"; then
    echo "  the extracted health wait is missing its verdicts or its progress probe — this check no longer knows what it is running" >&2
    return 2
  fi
  printf '%s\n' "$body"
}

# Step-driven hook for ladder_serve_wait_health: overrides only `sleep` inside the case subshell.
step_hang() {
  printf '%s\n' "$2" > "$1/hang"
  exit 124
}

wait_case() { # <mode> <stall> <ceiling> <want-verdict>
  local mode="$1" stall ceil want pf ptf sdir log port pid out verdict took extra hang
  local rc=0 lstep cend
  stall="$2"
  ceil="$3"
  want="$4"
  pf="$TMP/$mode.loader.pid"
  ptf="$TMP/$mode.loader.port"
  sdir="$TMP/$mode.steps"
  log="$TMP/$mode.log"
  lstep=$((stall+1))
  cend=$((SECONDS+DEADLINE_S))
  mkdir -p "$sdir"
  flock -w "$DEADLINE_S" "$TMP/$mode.lock" python3 "$TMP/fake_server.py" "$mode" "$pf" "$ptf" "$FAKE_TTL_S" "$sdir" > "$log" 2>&1 &
  pid=$!
  if ! wait_file "$ptf" "$pid" "$cend"; then
    echo "  $mode: fake loader never reported its port" >&2
    show_log "$log" >&2
    end_fake "$pf" "$pid"
    return 2
  fi
  read -r -t 5 port < "$ptf"
  out=$(
    _turn=0
    # shellcheck disable=SC2329
    sleep() {
      local req ack cmd
      _turn=$((_turn+1))
      req="$sdir/req.$_turn"
      ack="$sdir/ack.$_turn"
      cmd="step"
      [ "$SECONDS" -lt "$cend" ] || step_hang "$sdir" "timed out after ${DEADLINE_S}s"
      [ "$_turn" -le "$ceil" ] || step_hang "$sdir" "exceeded ceiling=$ceil without returning"
      case "$mode" in
        hung)
          command sleep 0.05
          return 0
          ;;
        dies)
          if [ "$_turn" -ne 1 ]; then
            command sleep 0.05
            return 0
          fi
          printf 'die\n' > "$req.tmp"
          mv -f "$req.tmp" "$req"
          while kill -0 "$pid" 2>/dev/null; do
            [ "$SECONDS" -lt "$cend" ] || step_hang "$sdir" "timed out after ${DEADLINE_S}s waiting for loader exit"
            command sleep 0.05
          done
          return 0
          ;;
        slow-log|slow-cpu)
          if [ "$_turn" -gt "$lstep" ]; then
            command sleep 0.05
            return 0
          fi
          [ "$_turn" -ne "$lstep" ] || cmd="listen"
          ;;
        *) ;;
      esac
      printf '%s\n' "$cmd" > "$req.tmp"
      mv -f "$req.tmp" "$req"
      if ! wait_file "$ack" "$pid" "$cend"; then
        ! alive "$pid" || step_hang "$sdir" "timed out after ${DEADLINE_S}s waiting for step $_turn ack"
        return 0
      fi
      if [[ "$cmd" = "listen" ]] && ! wait_health "$port" "$pid" "$cend"; then
        ! alive "$pid" || step_hang "$sdir" "timed out after ${DEADLINE_S}s waiting for /health"
      fi
    }
    ladder_serve_wait_health "$pid" "$port" "$log" "$stall" "$ceil"
  ) || true
  end_fake "$pf" "$pid"
  if [ -s "$sdir/hang" ]; then
    read -r -t 5 hang < "$sdir/hang" || hang="timed out"
    echo "  FAIL $mode: wait did not return: $hang"
    show_log "$log"
    return 1
  fi
  verdict=""
  took=""
  extra=""
  read -r -t 5 verdict took extra <<< "$out" || true
  case "$took" in
    ''|*[!0-9]*)
      echo "  FAIL $mode: malformed verdict '$out'"
      show_log "$log"
      return 1
      ;;
    *) ;;
  esac
  if [ -n "$extra" ] || [[ "$verdict" != "$want" ]]; then
    rc=1
  else
    case "$mode" in
      slow-log) if [ "$took" -le "$stall" ] || [ "$took" -ge "$ceil" ] || [ ! -s "$log" ]; then rc=1; fi ;;
      slow-cpu) if [ "$took" -le "$stall" ] || [ "$took" -ge "$ceil" ] || [ -s "$log" ]; then rc=1; fi ;;
      hung)     if [ "$took" -lt "$stall" ] || [ "$took" -ge "$ceil" ]; then rc=1; fi ;;
      dies)     if [ "$took" -ne 1 ]; then rc=1; fi ;;
      forever)  if [ "$took" -ne "$ceil" ]; then rc=1; fi ;;
      *)        rc=1 ;;
    esac
  fi
  if [ "$rc" -ne 0 ]; then
    echo "  FAIL $mode: '$out' — want '$want', stall=$stall ceil=$ceil"
    show_log "$log"
    return 1
  fi
  echo "  ok   $mode: '$out'"
}

run_wait_cases() { # <wait-function-bodies> -> 0 all landed, 1 wrong verdict, 2 could not check
  local body="$1" fails=0 r mode
  # bashrs SEC001: evals function bodies extracted by awk from this repo's own scripts/model_ladder.sh; no external input.
  # bashrs disable-next-line=SEC001
  eval "$body"
  for mode in slow-log slow-cpu hung dies forever; do
    r=0
    case "$mode" in
      slow-log|slow-cpu) wait_case "$mode" 3 30 ready || r=$? ;;
      hung)              wait_case hung 3 30 stalled || r=$? ;;
      dies)              wait_case dies 5 30 died || r=$? ;;
      forever)           wait_case forever 3 6 ceiling || r=$? ;;
      *)                 return 2 ;;
    esac
    if [ "$r" -eq 2 ]; then
      return 2
    elif [ "$r" -ne 0 ]; then
      fails=1
    fi
  done
  return "$fails"
}

check_leftover() {
  local f p left="" checked=0
  for f in "$TMP"/*.pid; do
    [ -f "$f" ] || continue
    checked=$((checked+1))
    read -r -t 5 p < "$f" || true
    if ! is_gone "$p"; then
      left="$left ${f##*/}=$p"
    fi
  done
  if [ "$checked" -eq 0 ]; then
    echo "  FAIL leftover: no pid files recorded under $TMP"
    return 1
  fi
  if [ -n "$left" ]; then
    echo "  FAIL leftover: a fake process outlived its case:$left"
    return 1
  fi
  echo "  ok   leftover: no fake process outlives its case (each ended by its recorded pid)"
}

check_cleanup_plant() { # <want-rc> <replacement-line>
  local want_rc="$1" plant cplanted crc=0
  plant="$2"
  cplanted=$(awk -v a="$CLEANUP_ANCHOR" -v p="$plant" '$0 == a {print p; next} {print}' <<< "$cbody")
  grep -q 'PLANTED' <<< "$cplanted" || { echo "  self-test: could not plant the cleanup regression — the anchor moved" >&2; exit 2; }
  bash -n <(printf '%s\n' "$cplanted") || { echo "  self-test: the planted cleanup does not parse — a syntax error is not a regression" >&2; exit 2; }
  cleanup_case "$cplanted" || crc=$?
  if [ "$crc" -ne "$want_rc" ]; then
    echo "SELF-TEST FAIL: cleanup plant '$plant' exited $crc, want $want_rc"
    exit 1
  fi
}

body=$(extract_teardown "$SCRIPT") || exit 2
wbody=$(extract_wait "$SCRIPT") || exit 2
cbody=$(extract_cleanup "${BASH_SOURCE[0]}") || exit 2

if [ "$SELF_TEST" -eq 1 ]; then
  # Plant cleanup regressions (#5017): no own-shell check (rc 11) and no-op cleanup (rc 12).
  CLEANUP_ANCHOR='  [ "${BASHPID:-$$}" = "$$" ] || return 0'
  check_cleanup_plant 11 '  :  # PLANTED: cleans up in a forked child too'
  check_cleanup_plant 12 '  return 0  # PLANTED: never cleans up'
  # Plant teardown regression (tree=()): must exit 1 with ONLY loading red as clean/alive.
  planted=$(awk '{print} /^    frontier=\("\$pid"\)$/{p=1} p && /^    done$/ && !d{print "    tree=()  # PLANTED: self-test regression"; d=1}' <<< "$body")
  grep -q 'PLANTED' <<< "$planted" || { echo "  self-test: could not plant the regression — the anchor moved" >&2; exit 2; }
  bash -n <(printf '%s\n' "$planted") || { echo "  self-test: the planted teardown does not parse — a syntax error is not a regression" >&2; exit 2; }
  if tout=$(run_cases "$planted" 2>&1); then
    trc=0
  else
    trc=$?
  fi
  tf=$(grep -c '^  FAIL ' <<< "$tout" || true)
  to=$(grep -c '^  ok   ' <<< "$tout" || true)
  if [ "$trc" -ne 1 ] || ! grep -q "^  FAIL loading: teardown='clean', server alive=yes" <<< "$tout" || [ "$tf" -ne 1 ] || [ "$to" -ne 5 ]; then
    printf '%s\n' "$tout"
    echo "SELF-TEST FAIL: dropped-tree plant must exit 1 and turn ONLY loading red, got rc=$trc fail=$tf ok=$to"
    exit 1
  fi
  # Plant teardown regression (no mark scan): must exit 1 with ONLY orphaned (clean/alive)
  # and late-fork (escalated/alive) red, all four existing cases ok.
  mplanted=$(awk '/grep -alszxF "LADDER_SERVE_MARK=/{print "            c=()  # PLANTED: no mark scan"; next} {print}' <<< "$body")
  if ! grep -q 'PLANTED' <<< "$mplanted"; then
    echo "  self-test: could not plant the no-mark-scan regression — the anchor moved" >&2
    exit 2
  fi
  if ! bash -n <(printf '%s\n' "$mplanted"); then
    echo "  self-test: the planted no-mark-scan teardown does not parse — a syntax error is not a regression" >&2
    exit 2
  fi
  if mout=$(run_cases "$mplanted" 2>&1); then
    mrc=0
  else
    mrc=$?
  fi
  mf=$(grep -c '^  FAIL ' <<< "$mout" || true)
  mo=$(grep -c '^  ok   ' <<< "$mout" || true)
  mok=1
  if [ "$mrc" -ne 1 ] || [ "$mf" -ne 2 ] || [ "$mo" -ne 4 ]; then
    mok=0
  elif ! grep -q "^  FAIL orphaned: teardown='clean', server alive=yes" <<< "$mout"; then
    mok=0
  elif ! grep -q "^  FAIL late-fork: teardown='escalated', server alive=yes" <<< "$mout"; then
    mok=0
  fi
  if [ "$mok" -ne 1 ]; then
    printf '%s\n' "$mout"
    echo "SELF-TEST FAIL: no-mark-scan plant must exit 1 and turn ONLY orphaned and late-fork red, got rc=$mrc fail=$mf ok=$mo"
    exit 1
  fi
  # Plant health-wait regression (log-only): must exit 1 with ONLY slow-cpu red as stalled.
  wplanted=$(sed 's/ || \[ "\$jif" != "\$last_jif" \]; then/; then  # PLANTED: log-only progress/' <<< "$wbody")
  grep -q 'PLANTED' <<< "$wplanted" || { echo "  self-test: could not plant the log-only regression — the anchor moved" >&2; exit 2; }
  bash -n <(printf '%s\n' "$wplanted") || { echo "  self-test: the planted regression does not parse — a syntax error is not a regression" >&2; exit 2; }
  if wout=$(run_wait_cases "$wplanted" 2>&1); then
    wrc=0
  else
    wrc=$?
  fi
  wf=$(grep -c '^  FAIL ' <<< "$wout" || true)
  wo=$(grep -c '^  ok   ' <<< "$wout" || true)
  if [ "$wrc" -ne 1 ] || ! grep -q "^  FAIL slow-cpu: 'stalled " <<< "$wout" || [ "$wf" -ne 1 ] || [ "$wo" -ne 4 ]; then
    printf '%s\n' "$wout"
    echo "SELF-TEST FAIL: log-only plant must exit 1 and turn ONLY slow-cpu red with stalled, got rc=$wrc fail=$wf ok=$wo"
    exit 1
  fi
  check_leftover || exit 1
  echo "SELF-TEST OK: all five planted regressions turned their exact cases RED"
  exit 0
fi

rc=0
crc=0
cleanup_case "$cbody" || crc=$?
case "$crc" in
  0) echo "  ok   cleanup: the EXIT trap cleans up in this guard's own shell and never in a child" ;;
  11|12|13)
    echo "  FAIL cleanup: the EXIT trap ran in a child, or did not clean up in this guard's own shell (#5017)"
    rc=1
    ;;
  *)
    echo "  cleanup: could not check (exit $crc)" >&2
    rc=2
    ;;
esac
r=0
run_cases "$body" || r=$?
if [ "$r" -eq 2 ]; then
  rc=2
elif [ "$r" -ne 0 ] && [ "$rc" -eq 0 ]; then
  rc=1
fi
r=0
run_wait_cases "$wbody" || r=$?
if [ "$r" -eq 2 ]; then
  rc=2
elif [ "$r" -ne 0 ] && [ "$rc" -eq 0 ]; then
  rc=1
fi
if [ "$rc" -ne 2 ] && ! check_leftover; then
  rc=1
fi
if [ "$rc" -eq 0 ]; then
  echo "PASS: teardown never reports clean while a launched process lives; the health wait ends on the server's state, not a clock"
  exit 0
fi
if [ "$rc" -eq 2 ]; then
  echo "ERROR: could not check" >&2
  exit 2
fi
echo "FAIL"
exit 1
