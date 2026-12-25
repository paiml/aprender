#!/usr/bin/env bash
# guard-tree: serial
# (guard_tree.sh runs this guard after the pool, alone: its rows count short quiet windows of a fake process; under the 8-way pool on a clean-room runner they missed (#4046))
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
#   loading    server sleeps before it listens, teardown called while it loads
#              -> must be `escalated`, and the server must be DEAD
#   listening  server bound and answering /health        -> `escalated`, DEAD
#   exits      $! is the server itself, dies with the kill -> `clean`, DEAD
#   foreign    a listener on the port that is NOT in the tree, started from another
#              cwd -> `failed`, and it must be left ALIVE (never signal what is not ours)
#
# THE HEALTH WAIT (#3943 b) is checked the same way: the shipped
# `ladder_serve_wait_health` is extracted and run against a fake loader.
#   slow-log   listens after more probes than the stall window, log advancing -> ready
#   slow-cpu   same, but SILENT: only its CPU time advances              -> ready
#              (the 27B log is three lines; a log-only rule would kill a healthy load)
#   hung       alive, no log, no CPU                                      -> stalled
#   dies       exits mid-load                  -> died, BEFORE the stall window
#   forever    advancing but never binds                                  -> ceiling
#
#   cleanup    this guard's own EXIT trap, called in a subshell -> leaves $TMP; called
#              in its own shell -> removes it (#5017)
#
# --self-test plants the regression (the parentage tree is discarded, which is the old
# port-only behaviour) and requires `loading` to turn this RED. It also plants a cleanup
# with no own-shell check and one that never cleans up; the cleanup row must turn RED on
# each. Three plants are about time: a teardown that looks for marked processes only once,
# 1 s after its first signal (`late-fork`), and two health waits whose ticks are not seconds.
#
# The cases mostly sleep, so up to four of them run at once (SLOTS), each in its own directory
# with its own lock and ports. What they print comes in the order of the table, after all ended.
# No case picks a port number. A server that will listen binds port 0 and writes the number it got.
# A case that needs a number before any server is there holds one, bound and not listening, until
# it ends. So two cases, or two runs on one machine, never meet on a port.
# A slow load does not end after a time: it ends at a probe of the wait. Time still counts here:
#   - `foreign` needs its listener to answer the shipped teardown's request within that request's 1 s: a later
#     answer turns it red, never green.
#   - `listening`, `exits` and `foreign` first wait for one answer within 1 s, tried for 60 s (then: could not check).
#   - a ready row needs one probe answered within the shipped wait's 2 s.
#   - `late-fork`'s lock stays shut for 2 s after the teardown's first signal.
#   - two probes of the health wait must be 0.95 s apart or more, by the fake's monotonic clock.
# The guard's own waits for its fakes count bash SECONDS, which follows the wall clock: a jump of the clock counts.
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
  command -v "$tool" >/dev/null 2>&1 || { echo "  cannot check: '$tool' is not installed" >&2; exit 2; }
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
reap_pidfile() { # reap_pidfile <file>
  local p; p=$(cat "$1" 2>/dev/null) || return 0
  case "$p" in ''|*[!0-9]*) return 0 ;; esac
  case "$(ps -o args= -p "$p" 2>/dev/null)" in *"$TMP/"*fake_*) kill -9 "$p" 2>/dev/null || true ;; esac
}
# The EXIT trap acts in this guard's own shell and nowhere else (#5017). A child forked for
# `cmd &` keeps the trap until it execs, and `foreign` TERMs its `sleep 30 &` at once: a TERM
# that lands before the exec would run cleanup in the child, killing the foreign listener and
# removing $TMP under the cases still running (the #5012 race). In that child $$ is still this
# shell's pid and BASHPID is the child's own; a bash without BASHPID keeps the old behaviour.
cleanup() {
  [ "${BASHPID:-$$}" = "$$" ] || return 0
  local f; for f in "$TMP"/*.pid "$TMP"/*/*.pid; do [ -f "$f" ] && reap_pidfile "$f"; done; rm -rf "$TMP"
}
trap cleanup EXIT

cat > "$TMP/fake_server.py" <<'PY'
import http.server, os, socketserver, sys, time
port, load, pidfile = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
s = socketserver.TCPServer(("127.0.0.1", port), H, bind_and_activate=False)
if port == 0:  # bind now: the kernel gives a number nobody else has, and nothing listens on it yet
    s.server_bind(); open(pidfile + ".port", "w").write(str(s.server_address[1]))
open(pidfile, "w").write(str(os.getpid()))
time.sleep(load)  # "loading the model": not listening yet
if port:
    s.server_bind()
s.server_activate()
s.serve_forever()
PY

cat > "$TMP/fake_hold.py" <<'PY'
import os, socket, sys, time
s = socket.socket(); s.bind(("127.0.0.1", 0))  # never listens: the number is taken and nobody answers on it
open(sys.argv[1] + ".port", "w").write(str(s.getsockname()[1]))
open(sys.argv[1], "w").write(str(os.getpid()))
time.sleep(900)
PY

cat > "$TMP/fake_loader.py" <<'PY'
import http.server, os, signal, socketserver, sys, time
port, mode, after, pidfile = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGUSR1])  # one before each probe of the wait, kept until taken
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
srv = socketserver.TCPServer(("127.0.0.1", port), H, bind_and_activate=False)
srv.server_bind(); open(pidfile + ".port", "w").write(str(srv.server_address[1]))  # bound, not listening until loaded
open(pidfile, "w").write(str(os.getpid()))
seen, last = 0, None
while True:
    signal.sigwait([signal.SIGUSR1]); seen += 1    # idle until the wait is about to probe
    now = time.monotonic()  # a tick of the wait is a second, and no machine makes that less
    if last is not None and now - last < 0.95: open(pidfile + ".quick", "w").write("%.2f" % (now - last))
    last = now
    if mode == "dies" and seen == after: sys.exit(3)
    if mode in ("slow-log", "forever"):
        print("loading layer", flush=True)
    elif mode == "slow-cpu":
        t = time.process_time()
        while time.process_time() - t < 0.05: pass  # busy: CPU time advances, log does not
    if mode in ("slow-log", "slow-cpu") and seen == after: break  # loaded
    open(pidfile + ".ack", "w").write(str(seen))
srv.server_activate()
open(pidfile + ".ack", "w").write(str(seen))
srv.serve_forever()
PY

LOCK="$TMP/gpu.lock"
fake_locked() { flock -w 5 "$LOCK" python3 "$TMP/fake_server.py" "$@"; }

# A fake that starts late on a busy machine is waited for, 60 s by the clock; one that is there costs nothing.
wait_health() { local port="$1" end=$((SECONDS + 60)); while [ "$SECONDS" -lt "$end" ]; do curl -fsS --max-time 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && return 0; sleep 0.2; done; return 1; }
wait_pidfile() { local f="$1" end=$((SECONDS + 60)); while [ "$SECONDS" -lt "$end" ]; do [ -s "$f" ] && return 0; sleep 0.1; done; return 1; }
# port_of <pidfile> -> once a fake has written that file, the port it got (or holds)
port_of() { wait_pidfile "$1" && cat "$1.port"; }
alive() { kill -0 "$1" 2>/dev/null; }
# hold_port <name> -> a port for this case alone, held by hold-<name>.pid; queue() ends the holder after the case.
hold_port() {
  python3 "$TMP/fake_hold.py" "$TMP/hold-$1.pid" >/dev/null 2>&1 &
  port_of "$TMP/hold-$1.pid"
}

# THE TEARDOWN CASES, one function each, so that they can run side by side. Each returns 0 (landed),
# 1 (landed wrong) or 2 (could not check). ladder_serve_teardown is the body under test.
case_loading() {
  local fails=0 port pid spid td
  fake_locked 0 600 "$TMP/load.pid" & pid=$!  # still loading whenever the teardown comes: it ends this one
  port=$(port_of "$TMP/load.pid") || { echo "  loading: fake server never started" >&2; return 2; }
  spid=$(cat "$TMP/load.pid")
  td=$(ladder_serve_teardown "$pid" "$port") || true
  if [ "$td" != "escalated" ] || alive "$spid"; then
    echo "  FAIL loading: teardown='$td', server alive=$(alive "$spid" && echo yes || echo no) — want 'escalated' and dead"; fails=1
  else echo "  ok   loading: '$td', server dead"; fi
  kill -9 "$spid" 2>/dev/null || true
  return "$fails"
}

case_listening() {
  local fails=0 port pid spid td
  fake_locked 0 0 "$TMP/listen.pid" & pid=$!
  port=$(port_of "$TMP/listen.pid") && wait_health "$port" || { echo "  listening: fake server never answered" >&2; return 2; }
  spid=$(cat "$TMP/listen.pid")
  td=$(ladder_serve_teardown "$pid" "$port") || true
  if [ "$td" != "escalated" ] || alive "$spid"; then
    echo "  FAIL listening: teardown='$td', server alive=$(alive "$spid" && echo yes || echo no) — want 'escalated' and dead"; fails=1
  else echo "  ok   listening: '$td', server dead"; fi
  kill -9 "$spid" 2>/dev/null || true
  return "$fails"
}

case_exits() {
  local fails=0 port pid td
  python3 "$TMP/fake_server.py" 0 0 "$TMP/exit.pid" & pid=$!
  port=$(port_of "$TMP/exit.pid") && wait_health "$port" || { echo "  exits: fake server never answered" >&2; return 2; }
  td=$(ladder_serve_teardown "$pid" "$port") || true
  if [ "$td" != "clean" ] || alive "$pid"; then
    echo "  FAIL exits: teardown='$td', server alive=$(alive "$pid" && echo yes || echo no) — want 'clean' and dead"; fails=1
  else echo "  ok   exits: '$td', server dead"; fi
  return "$fails"
}

case_foreign() {
  local fails=0 port pid td fpid
  (cd /tmp && exec python3 "$TMP/fake_server.py" 0 0 "$TMP/foreign.pid") & fpid=$!
  port=$(port_of "$TMP/foreign.pid") && wait_health "$port" || { echo "  foreign: listener never answered" >&2; return 2; }
  sleep 30 & pid=$!
  td=$(ladder_serve_teardown "$pid" "$port") || true
  if [ "$td" != "failed" ] || ! alive "$fpid"; then
    echo "  FAIL foreign: teardown='$td', foreign alive=$(alive "$fpid" && echo yes || echo no) — want 'failed' and the foreign listener untouched"; fails=1
  else echo "  ok   foreign: '$td', foreign listener untouched"; fi
  kill -9 "$fpid" 2>/dev/null || true
  return "$fails"
}

# orphaned: wrapper dies before teardown while marked server loads; wrong-cwd marked server -> failed+alive
case_orphaned() {
  local fails=0 port pid spid td
  port=$(hold_port a) || { echo "  orphaned: no port held" >&2; return 2; }
  LADDER_SERVE_MARK="$$:$port" flock -w 5 "$LOCK" python3 "$TMP/fake_server.py" "$port" 600 "$TMP/orphan.pid" & pid=$!
  wait_pidfile "$TMP/orphan.pid" || { echo "  orphaned: fake server never started" >&2; kill -9 "$pid" 2>/dev/null || true; return 2; }
  spid=$(cat "$TMP/orphan.pid")
  kill -9 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  td=$(ladder_serve_teardown "$pid" "$port") || true
  local port2 fpid2 pid2 td2
  port2=$(hold_port b) || { echo "  orphaned: no second port held" >&2; kill -9 "$spid" 2>/dev/null || true; return 2; }
  (cd /tmp && LADDER_SERVE_MARK="$$:$port2" exec python3 "$TMP/fake_server.py" "$port2" 600 "$TMP/orphan-wcwd.pid") & fpid2=$!
  wait_pidfile "$TMP/orphan-wcwd.pid" || { echo "  orphaned: wrong-cwd fake never started" >&2; kill -9 "$spid" "$fpid2" 2>/dev/null || true; return 2; }
  sleep 30 & pid2=$!; kill -9 "$pid2" 2>/dev/null || true; wait "$pid2" 2>/dev/null || true
  td2=$(ladder_serve_teardown "$pid2" "$port2") || true
  if [ "$td" != "escalated" ] || alive "$spid" || [ "$td2" != "failed" ] || ! alive "$fpid2"; then
    echo "  FAIL orphaned: teardown='$td' alive=$(alive "$spid" && echo yes || echo no), wrong-cwd='$td2' alive=$(alive "$fpid2" && echo yes || echo no)"; fails=1
  else echo "  ok   orphaned: '$td', server dead; wrong-cwd '$td2'+alive"; fi
  kill -9 "$spid" "$fpid2" 2>/dev/null || true; wait "$fpid2" 2>/dev/null || true
  return "$fails"
}

# late-fork: wrapper blocked on lock while tree walk runs, spawns marked server after lock releases
case_late_fork() {
  local fails=0 port pid spid td hpid lflock="$TMP/lf.lock"
  port=$(hold_port a) || { echo "  late-fork: no port held" >&2; return 2; }
  # The lock is freed 2 s after the teardown's first signal: after its walk of the tree, however slow that was, and
  # late enough that one more look 1 s after the signal does not see the late server.
  flock -w 5 "$lflock" bash -c "echo \$\$ > '$TMP/lf-hold.pid'; while [ ! -e '$TMP/lf.walked' ] && [ \$SECONDS -lt 60 ]; do sleep 0.1; done; sleep 2" & hpid=$!
  wait_pidfile "$TMP/lf-hold.pid" || { echo "  late-fork: lock holder never started" >&2; kill -9 "$hpid" 2>/dev/null || true; return 2; }
  LADDER_SERVE_MARK="$$:$port" bash -c "trap '' TERM; echo \$\$ > '$TMP/lf-ready.pid'; exec flock -w 90 '$lflock' python3 '$TMP/fake_server.py' '$port' 600 '$TMP/lf.pid'" & pid=$!
  wait_pidfile "$TMP/lf-ready.pid" || { echo "  late-fork: wrapper never armed trap" >&2; kill -9 "$pid" "$hpid" 2>/dev/null || true; return 2; }
  kill() { [ "$1" = -0 ] || : > "$TMP/lf.walked"; builtin kill "$@"; }
  command() { if [ "$1" = kill ]; then shift; kill "$@"; else builtin command "$@"; fi; }  # spelled `command kill`
  td=$(ladder_serve_teardown "$pid" "$port") || true
  wait "$hpid" 2>/dev/null || true
  wait_pidfile "$TMP/lf.pid" || true
  if [ ! -s "$TMP/lf.pid" ]; then
    echo "  FAIL late-fork: late server never started (teardown='$td')"; fails=1
  else
    spid=$(cat "$TMP/lf.pid")
    if [ "$td" != "escalated" ] || alive "$spid"; then
      echo "  FAIL late-fork: teardown='$td', server alive=$(alive "$spid" && echo yes || echo no) — want 'escalated' and dead"; fails=1
    else echo "  ok   late-fork: '$td', server dead"; fi
    kill -9 "$spid" 2>/dev/null || true
  fi
  kill -9 "$pid" "$hpid" 2>/dev/null || true
  return "$fails"
}

# nondump: execute-only server with unreadable /proc/<pid>/cwd must fail, never report clean
# Keep basename `sleep` so multicall coreutils (e.g. Ubuntu 25.10 uutils) dispatches on argv[0],
# while keeping `$TMP/fake_` in the path so `reap_pidfile` still matches.
case_nondump() {
  local fails=0 port pid spid td
  if [ ! -x "$TMP/fake_nondump/sleep" ]; then mkdir -p "$TMP/fake_nondump" && cp -L "$(command -v sleep)" "$TMP/fake_nondump/sleep" && chmod 111 "$TMP/fake_nondump/sleep"; fi
  port=$(hold_port a) || { echo "  nondump: no port held" >&2; return 2; }
  LADDER_SERVE_MARK="$$:$port" flock -w 5 "$LOCK" "$TMP/fake_nondump/sleep" 60 & pid=$!
  spid=""
  local end=$((SECONDS + 60))
  while [ -z "$spid" ] && [ "$SECONDS" -lt "$end" ]; do spid=$(pgrep -P "$pid" 2>/dev/null | head -1) || true; [ -n "$spid" ] || sleep 0.1; done
  if [ -z "$spid" ]; then
    echo "  nondump: server never started" >&2; kill -9 "$pid" 2>/dev/null || true; return 2
  fi
  printf '%s' "$spid" > "$TMP/nondump.pid"
  if readlink -f "/proc/$spid/cwd" >/dev/null 2>&1; then
    echo "  skip nondump: could not check (/proc/$spid/cwd is readable, e.g. running as root)"
  else
    td=$(ladder_serve_teardown "$pid" "$port") || true
    if [ "$td" != "failed" ] || ! alive "$spid"; then
      echo "  FAIL nondump: teardown='$td', server alive=$(alive "$spid" && echo yes || echo no) — want 'failed' and alive"; fails=1
    else echo "  ok   nondump: '$td', unreadable-proc server not misreported clean"; fi
  fi
  kill -9 "$spid" "$pid" 2>/dev/null || true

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
# then calls it in that shell and needs the dir gone. Exit 1: the subshell removed it.
# 2: the shell's own call left it. 3: the body defined no cleanup.
cleanup_case() { # <cleanup-function-body> -> 0 if it acts in its own shell only
  local d rc=0
  d=$(mktemp -d /tmp/ladder-cleanup.XXXXXX) || return 1
  TMP="$d" bash -c '. <(printf "%s\n" "$1"); declare -F cleanup > /dev/null || exit 3
    ( cleanup ); [ -d "$TMP" ] || exit 1; cleanup; [ ! -d "$TMP" ] || exit 2' cleanup-case "$1" > /dev/null 2>&1 || rc=$?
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

# <took> is the health wait's own tick count (one tick per loop turn), not wall time. For `hung` it is NOT
# a fixed number: the quiet counter restarts on any CPU-jiffy the tree burns, and a loaded host burns a few
# (python start-up, scheduler wake-ups), so 3 quiet ticks took 3..7 turns (9 of 40 runs read 4 under load, #5798).
# The contract is the EVENT: verdict `stalled` (not ceiling, not ready, not died) after at least <stall> quiet
# ticks (never early) and before the ceiling. The bound for `hung` is therefore the ceiling, not stall+3.
#
# A load ends at a probe of the wait, not after a time: before each probe the fake loader is told, makes its
# progress and answers, and only then does curl run. A slow machine cannot end a load early.
# A tick is also a second: the loader writes down two probes closer than that, and the row is red. A wait that
# polls faster would shrink its stall window and its ceiling, which are seconds, to a part of themselves.
# tell_loader reads wait_case's spid, seen, missed, ready_at, end and name, and the wait's own pid.
tell_loader() {
  [ "$missed" -eq 0 ] || return 0  # said once below: the later probes do not wait again
  [ "$ready_at" -eq 0 ] || [ "$seen" -lt "$ready_at" ] || return 0  # loaded: the fake only serves now
  seen=$((seen + 1)); kill -USR1 "$spid" 2>/dev/null || true
  while [ "$SECONDS" -lt "$end" ]; do  # end: one for the whole case, only a broken fake reaches it
    [ "$(cat "$TMP/$name.loader.pid.ack" 2>/dev/null)" != "$seen" ] || return 0
    kill -0 "$pid" 2>/dev/null || return 0  # the loader left: the wait finds that out by itself
    sleep 0.1
  done
  missed=1; echo "$seen" > "$TMP/$name.missed"
}
wait_case() { # <name> <mode> <probes> <stall> <ceiling> <want-verdict> <max-ticks> [<min-ticks>]
  local name="$1" mode="$2" after="$3" stall="$4" ceil="$5" want="$6" maxs="$7" mins="${8:-0}" port pid spid seen=0 missed=0 ready_at=0 end out verdict took
  end=$((SECONDS + 120))
  case "$mode" in slow-*) ready_at=$after ;; esac
  flock -w 5 "$LOCK" python3 "$TMP/fake_loader.py" 0 "$mode" "$after" "$TMP/$name.loader.pid" > "$TMP/$name.log" 2>&1 & pid=$!
  port=$(port_of "$TMP/$name.loader.pid") || { echo "  $name: fake loader never started" >&2; kill -9 "$pid" 2>/dev/null || true; return 2; }
  spid=$(cat "$TMP/$name.loader.pid")
  curl() { tell_loader; command curl "$@"; }
  out=$(ladder_serve_wait_health "$pid" "$port" "$TMP/$name.log" "$stall" "$ceil") || true
  verdict=${out%% *}; took=${out##* }
  reap_pidfile "$TMP/$name.loader.pid"; kill -9 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  [ ! -e "$TMP/$name.missed" ] || { echo "  $name: the fake loader did not answer probe $(< "$TMP/$name.missed") within the case's 120 s" >&2; return 2; }
  [ ! -e "$TMP/$name.loader.pid.quick" ] || { echo "  FAIL $name: two probes came $(< "$TMP/$name.loader.pid.quick") s apart — a tick of the wait is a second"; return 1; }
  if [ "$verdict" != "$want" ] || [ "$took" -gt "$maxs" ] || [ "$took" -lt "$mins" ]; then
    echo "  FAIL $name: '$out' — want '$want' in ${mins}..${maxs} ticks"; return 1
  fi
  echo "  ok   $name: '$out'"
}

# SIDE BY SIDE: one queue for every table of cases, at most SLOTS cases running. Each case has its
# own directory under $TMP (pid files, log, lock).
SLOTS=4
QUEUED=()
queue() { # queue <table> <case-name> <function-bodies> <command>...: starts when a slot is free
  local id="$1-$2" body="$3"; shift 3
  while [ "$(jobs -rp | wc -l)" -ge "$SLOTS" ]; do wait -n || true; done
  mkdir "$TMP/$id"; ln -s ../fake_server.py ../fake_loader.py ../fake_hold.py "$TMP/$id/"
  QUEUED+=("$id")
  (
    TMP="$TMP/$id"; LOCK="$TMP/gpu.lock"; rc=0
    # bashrs SEC001: evals function bodies extracted by awk from this repo's own scripts/model_ladder.sh, so the real functions are under test; no external input.
    # bashrs disable-next-line=SEC001
    eval "$body"
    "$@" > "$TMP/out" 2> "$TMP/err" || rc=$?
    for f in "$TMP"/hold-*.pid; do [ ! -f "$f" ] || reap_pidfile "$f"; done  # give back the ports the case held
    printf '%s\n' "$rc" > "$TMP/rc"
  ) &
}

queue_cases() { # <table> <teardown-function-body> [...]: late-fork, by far the longest, of every table first
  local c i t=("$@")
  for c in late_fork loading listening exits foreign orphaned nondump; do
    for ((i = 0; i < ${#t[@]}; i += 2)); do queue "${t[i]}" "$c" "${t[i + 1]}" "case_$c"; done
  done
}

queue_wait_cases() { # <table> <wait-function-bodies>
  local spec a
  # <name> <mode> <probes> <stall> <ceiling> <want-verdict> <max-ticks> [<min-ticks>]
  # <probes>: at that probe a slow load listens (more probes than the stall window has ticks) or `dies` exits.
  for spec in 'slow-log slow-log 6 3 30 ready 10 4' 'slow-cpu slow-cpu 6 3 30 ready 10 4' \
    'hung hung 0 3 30 stalled 29 3' 'dies dies 3 5 30 died 4' 'forever forever 0 3 6 ceiling 9'; do
    read -r -a a <<< "$spec"
    queue "$1" "${a[0]}" "$2" wait_case "${a[@]}"
  done
}

finish() { # waits for every queued case; one that did not end cannot be judged
  local id
  wait
  for id in "${QUEUED[@]}"; do
    [ -s "$TMP/$id/rc" ] || { echo "  cannot check: case $id did not finish" >&2; cat "$TMP/$id/err" >&2 || true; exit 2; }
  done
}

show() { # show <table>: what its cases said, in the order queued -> the worst of their results
  local id rc worst=0
  for id in "${QUEUED[@]}"; do
    case "$id" in "$1"-*) ;; *) continue ;; esac
    cat "$TMP/$id/out"; cat "$TMP/$id/err" >&2
    rc=$(cat "$TMP/$id/rc"); [ "$rc" -le "$worst" ] || worst="$rc"
  done
  return "$worst"
}

body=$(extract_teardown "$SCRIPT") || exit 2
wbody=$(extract_wait "$SCRIPT") || exit 2
cbody=$(extract_cleanup "${BASH_SOURCE[0]}") || exit 2

if [ "$SELF_TEST" -eq 1 ]; then
  # Plant the cleanup regressions (#5017): no own-shell check (the race), and a cleanup that
  # never cleans up (the over-fix). The cleanup row must catch both.
  CLEANUP_ANCHOR='  [ "${BASHPID:-$$}" = "$$" ] || return 0'
  for plant in '  :  # PLANTED: cleans up in a forked child too' '  return 0  # PLANTED: never cleans up'; do
    cplanted=$(awk -v a="$CLEANUP_ANCHOR" -v p="$plant" '$0 == a {print p; next} {print}' <<< "$cbody")
    grep -q 'PLANTED' <<< "$cplanted" || { echo "  self-test: could not plant the cleanup regression — the anchor moved" >&2; exit 2; }
    bash -n <(printf '%s\n' "$cplanted") || { echo "  self-test: the planted cleanup does not parse — a syntax error is not a regression" >&2; exit 2; }
    if cleanup_case "$cplanted"; then
      echo "SELF-TEST FAIL: the cleanup row passed '${plant#  }' — this check cannot see the defect"; exit 1
    fi
  done
  # Plant the regression: discard the tree right after it is resolved, which is the old
  # port-only behaviour. The `loading` case must catch it.
  planted=$(awk '{print} /^    frontier=\("\$pid"\)$/{p=1} p && /^    done$/ && !d{print "    tree=()  # PLANTED: self-test regression"; d=1}' <<< "$body")
  grep -q 'PLANTED' <<< "$planted" || { echo "  self-test: could not plant the regression — the anchor moved" >&2; exit 2; }
  # Plant no-mark-scan regression: EXACTLY orphaned (clean+alive) and late-fork (escalated+alive) must turn red.
  mplanted=$(awk '/grep -alszxF "LADDER_SERVE_MARK=/{print "            c=()  # PLANTED: no mark scan"; next} {print}' <<< "$body")
  grep -q 'PLANTED' <<< "$mplanted" || { echo "  self-test: could not plant the no-mark-scan regression — the anchor moved" >&2; exit 2; }
  # Plant unreadable-cwd regression (the eb69999f bug): EXACTLY nondump (clean/alive) must turn red.
  uplanted=$(awk '/elif kill -0 "\$p"/{print "            elif false; then  # PLANTED: ignore unreadable cwd"; next} {print}' <<< "$body")
  grep -q 'PLANTED' <<< "$uplanted" || { echo "  self-test: could not plant the unreadable-cwd regression — the anchor moved" >&2; exit 2; }
  # Second plant: progress judged by the LOG ONLY. A silent-but-busy load must then be
  # called hung, which is exactly why the CPU leg exists.
  wplanted=$(sed 's/ || \[ "\$jif" != "\$last_jif" \]; then/; then  # PLANTED: log-only progress/' <<< "$wbody")
  grep -q 'PLANTED' <<< "$wplanted" || { echo "  self-test: could not plant the log-only regression — the anchor moved" >&2; exit 2; }
  # The plant must be VALID code, or a syntax error "turns this RED" for the wrong reason
  # (it did, on the first attempt: every case printed '' because nothing was defined).
  bash -n <(printf '%s\n' "$wplanted") || { echo "  self-test: the planted regression does not parse — a syntax error is not a regression" >&2; exit 2; }
  # Plant a teardown that looks for marked processes once, 1 s after its first signal, and never again:
  # `late-fork`, whose server comes later than that, must turn red.
  lplanted=$(awk '
    !a && $0 == "    kill \"$pid\" 2>/dev/null" {
      print
      print "    sleep 1  # PLANTED: one look for marked processes, 1 s after the first signal"
      print "    for p in $(grep -alszxF \"LADDER_SERVE_MARK=$$:$port\" /proc/[0-9]*/environ 2>/dev/null); do p=\"${p:6}\"; p=\"${p%/environ}\"; [ \"$p\" = \"$$\" ] || [ \"$p\" = \"${BASHPID:-$$}\" ] || [ \"$p\" = \"$pid\" ] || tree+=(\"$p\"); done"; a=1; next }
    /grep -alszxF "LADDER_SERVE_MARK=/ { print "            c=()  # PLANTED: no other look"; b=1; next }
    {print}' <<< "$body")
  [ "$(grep -c 'PLANTED' <<< "$lplanted")" -eq 2 ] || { echo "  self-test: could not plant the one-look regression — the anchor moved" >&2; exit 2; }
  bash -n <(printf '%s\n' "$lplanted") || { echo "  self-test: the planted one look does not parse — a syntax error is not a regression" >&2; exit 2; }
  # Plant two health waits whose ticks are not seconds: one polls every 0.1 s, one never sleeps.
  tplanted=$(sed 's/^        sleep 1; waited=/        sleep 0.1; waited=/' <<< "$wbody")
  nplanted=$(sed 's/^        sleep 1; waited=/        waited=/' <<< "$wbody")
  [ "$tplanted" != "$wbody" ] && [ "$nplanted" != "$wbody" ] || { echo "  self-test: could not plant the tick faults — the anchor moved" >&2; exit 2; }
  bash -n <(printf '%s\n' "$tplanted") && bash -n <(printf '%s\n' "$nplanted") || { echo "  self-test: a planted tick fault does not parse — a syntax error is not a regression" >&2; exit 2; }
  # The one look and the tick faults run the one case that sees them, the other plants a whole table. All share
  # the queue and are judged one by one, after all ended. A case that could not check (result 2) is not a red row.
  queue late late_fork "$lplanted" case_late_fork
  queue_cases tree "$planted" mark "$mplanted" cwd "$uplanted"
  queue_wait_cases logonly "$wplanted"
  queue tick forever "$tplanted" wait_case forever forever 0 3 6 ceiling 9
  queue nosleep forever "$nplanted" wait_case forever forever 0 3 6 ceiling 9
  finish
  trc=0; tout=$(show tree 2>&1) || trc=$?
  printf '%s\n' "$tout"
  if [ "$trc" -ne 1 ] || ! grep -q '^  FAIL loading:' <<< "$tout"; then
    echo "SELF-TEST FAIL: the planted teardown regression passed — this check cannot see the defect"; exit 1
  fi
  mrc=0; mout=$(show mark 2>&1) || mrc=$?
  printf '%s\n' "$mout"
  if [ "$mrc" -ne 1 ] || ! grep -q "^  FAIL orphaned: teardown='clean' alive=yes" <<< "$mout" \
    || ! grep -q "^  FAIL late-fork: teardown='escalated', server alive=yes" <<< "$mout" \
    || [ "$(grep -c '^  FAIL' <<< "$mout")" -ne 2 ]; then
    echo "SELF-TEST FAIL: no-mark-scan plant must turn EXACTLY orphaned (clean/alive) and late-fork (escalated/alive) red"; exit 1
  fi
  urc=0; uout=$(show cwd 2>&1) || urc=$?
  printf '%s\n' "$uout"
  [ "$urc" -ne 2 ] || { echo "SELF-TEST FAIL: a case of the unreadable-cwd table could not check"; exit 1; }
  if grep -q '^  skip nondump: could not check' <<< "$uout"; then
    if [ "$(grep -c '^  FAIL' <<< "$uout")" -ne 0 ]; then
      echo "SELF-TEST FAIL: unexpected FAIL row while nondump was skipped"; exit 1
    fi
    echo "  skip self-test nondump: could not check (/proc/<pid>/cwd is readable)"
  elif ! grep -q "^  FAIL nondump: teardown='clean', server alive=yes" <<< "$uout" \
    || [ "$(grep -c '^  FAIL' <<< "$uout")" -ne 1 ]; then
    echo "SELF-TEST FAIL: unreadable-cwd plant must turn EXACTLY nondump red with clean/alive"; exit 1
  fi
  lrc=0; wout=$(show logonly 2>&1) || lrc=$?
  printf '%s\n' "$wout"
  if [ "$lrc" -ne 1 ] || ! grep -q "FAIL slow-cpu" <<< "$wout" || [ "$(grep -c '^  FAIL' <<< "$wout")" -ne 1 ]; then
    echo "SELF-TEST FAIL: the log-only plant must turn EXACTLY slow-cpu red — anything else means the check is not measuring the CPU leg"; exit 1
  fi
  src=0; sout=$(show late 2>&1) || src=$?
  printf '%s\n' "$sout"
  if [ "$src" -ne 1 ] || ! grep -q "^  FAIL late-fork: teardown='escalated', server alive=yes" <<< "$sout"; then
    echo "SELF-TEST FAIL: a teardown that looks for marked processes only once passed late-fork"; exit 1
  fi
  for t in tick nosleep; do
    krc=0; kout=$(show "$t" 2>&1) || krc=$?
    printf '%s\n' "$kout"
    if [ "$krc" -ne 1 ] || ! grep -q "^  FAIL .*: two probes came .* s apart" <<< "$kout"; then
      echo "SELF-TEST FAIL: a health wait whose ticks are not seconds ($t) passed"; exit 1
    fi
  done
  echo "SELF-TEST OK: all nine planted regressions turned this RED"; exit 0
fi

rc=0
if cleanup_case "$cbody"; then echo "  ok   cleanup: the EXIT trap cleans up in this guard's own shell and never in a child"
else echo "  FAIL cleanup: the EXIT trap ran in a child, or did not clean up in this guard's own shell (#5017)"; rc=1; fi
queue_cases teardown "$body"
queue_wait_cases wait "$wbody"
finish
show teardown || rc=1
show wait || rc=1
# #5108: each case ends what it started, by the pid that process recorded; none outlives its case.
sleep 0.5; left=""
for f in "$TMP"/*.pid "$TMP"/*/*.pid; do
  [ -f "$f" ] || continue; p=$(cat "$f")
  case "$(ps -o stat= -p "$p" 2>/dev/null)" in ''|Z*) ;; *) left="$left ${f##*/}=$p" ;; esac
done
if [ -n "$left" ]; then echo "  FAIL leftover: a fake process outlived its case:$left"; rc=1
else echo "  ok   leftover: no fake process outlives its case (each ended by its recorded pid)"; fi
if [ "$rc" -eq 0 ]; then echo "PASS: teardown never reports clean while a launched process lives; the health wait ends on the server's state, not a clock"; exit 0; fi
echo "FAIL"; exit 1
