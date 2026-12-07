# workflow_env_scan.awk -- the scanner behind check_workflow_env_defined.sh.
#
# Reads ONE GitHub Actions workflow and prints a row for every `$VAR` a `run:`
# block interpolates that its job does not define. Exits 1 if it printed any.
#
#   awk -v src_root=<repo root> -v wf=<label> -f workflow_env_scan.awk <file.yml>
#
# `src_root` resolves the relative paths a run: block `source`s, so a variable a
# sourced library exports counts as defined.
#
# It lives in its own file rather than inside the guard's single quotes because
# bashrs lints scripts/*.sh and parses an embedded awk program as shell: this
# program produced 122 diagnostics (90 of them SC1028) purely as a quoting
# artifact, against a shrink-only repo-wide error ratchet.


    function indent(s,   i) { i = match(s, /[^ ]/); return (i == 0) ? -1 : i - 1 }

    # Record every NAME= / export NAME= / local NAME= assignment on a line,
    # wherever it sits: a `case` branch puts one after `)`, a pipeline after
    # `|`. Anchoring to start-of-line missed STRIP= in binary-release.yml.
    function harvest_assignments(s, scope,   rest, pre, name) {
        rest = s
        while (match(rest, /[A-Za-z_][A-Za-z0-9_]*\+?=/)) {
            name = substr(rest, RSTART, RLENGTH)
            sub(/\+?=$/, "", name)
            pre = (RSTART == 1) ? "" : substr(rest, RSTART - 1, 1)
            # A token start, not the tail of `--flag=x` or `$FOO=`.
            if (RSTART == 1 || pre ~ /[ \t;&|(){}]/) defined[scope "\t" name] = 1
            rest = substr(rest, RSTART + RLENGTH)
        }
        # `for NAME in ...`
        if (match(s, /(^|[ \t;])for[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]+in([ \t]|$)/)) {
            name = substr(s, RSTART, RLENGTH)
            sub(/^[ \t;]*for[ \t]+/, "", name); sub(/[ \t]+in[ \t]*$/, "", name)
            defined[scope "\t" name] = 1
        }
        # `read [-r] [-d x] NAME...`, with or without a leading `while IFS= `.
        if (match(s, /(^|[ \t;|])read[ \t]+/)) {
            rest = substr(s, RSTART + RLENGTH)
            n = split(rest, parts, /[ \t]+/)
            for (i = 1; i <= n; i++) {
                tok = parts[i]
                sub(/[;&|<>)].*$/, "", tok)      # `read -r line; do` -> `line`
                if (tok == "") break
                if (tok ~ /^-/) continue
                if (tok ~ /^[A-Za-z_][A-Za-z0-9_]*$/) defined[scope "\t" tok] = 1
                else break
            }
        }
    }

    # A line that appends to $GITHUB_ENV defines, for later steps, every NAME it
    # writes as `NAME=value` or `NAME<<DELIM`.
    function writes_github_env(s) { return s ~ /(>>?|tee[ \t]+(-a[ \t]+)?)[ \t]*"?\$\{?GITHUB_ENV([^A-Za-z0-9_]|$)/ }

    # `echo 'FOO=bar' >> "$GITHUB_ENV"`: the name sits inside quotes, which the
    # stripped text blanks, so read it from the raw line.
    function harvest_env_echo(s, scope,   rest, name) {
        rest = s
        while (match(rest, /(^|[ \t;&|{(])(echo|printf)([ \t]+-[A-Za-z]+)*[ \t]+["']?[A-Za-z_][A-Za-z0-9_]*(=|<<)/)) {
            name = substr(rest, RSTART, RLENGTH)
            sub(/(=|<<)$/, "", name); sub(/^.*[ \t"']/, "", name)
            defined[scope "\t" name] = 1
            rest = substr(rest, RSTART + RLENGTH)
        }
    }

    # A YAML-quoted inline `run:` value is unquoted by YAML before bash sees it.
    function yaml_unquote(s,   i, n, ch, out) {
        if (match(s, /^'([^']|'')*'/) && substr(s, RLENGTH + 1) ~ /^([ \t]+#.*)?[ \t]*$/) {
            s = substr(s, 2, RLENGTH - 2); gsub(/''/, "'", s)
            return s
        }
        if (substr(s, 1, 1) != "\"") return s
        n = length(s); out = ""
        for (i = 2; i <= n; i++) {
            ch = substr(s, i, 1)
            if (ch == "\"") return out
            if (ch == "\\" && i < n) {
                ch = substr(s, ++i, 1)
                if (ch == "t") ch = "\t"
                else if (ch !~ /["\\\/]/) ch = "\\" ch
            }
            out = out ch
        }
        return s                          # unterminated: not a one-line scalar
    }

    function reset_run_state() {
        r_in_sq = 0; r_in_dq = 0; r_in_ansic = 0; r_sp = 0
        r_heredoc = 0; r_hd_delim = ""; r_hd_quoted = 0; r_hd_strip = 0; r_hd_env = 0
        r_hd_q_head = 1; r_hd_q_tail = 0
    }

    function dequeue_heredoc() {
        if (r_hd_q_head <= r_hd_q_tail) {
            r_heredoc = 1
            r_hd_delim = r_hd_q_delim[r_hd_q_head]; r_hd_quoted = r_hd_q_quoted[r_hd_q_head]; r_hd_strip = r_hd_q_strip[r_hd_q_head]
            r_hd_env = r_hd_q_env[r_hd_q_head]
            r_hd_q_head++
        } else {
            r_heredoc = 0; r_hd_delim = ""; r_hd_quoted = 0; r_hd_strip = 0; r_hd_env = 0
        }
    }

    function push_sub(dq, arith) {
        r_dq_stack[++r_sp] = dq; r_pdepth[r_sp] = arith ? 2 : 1; r_arith[r_sp] = arith
        r_case[r_sp] = 0; r_in_dq = 0
    }

    # Parse `<<[-][ \t]*(['"]?DELIM['"]?|\DELIM)` starting after `<<`.
    # Enqueues onto the FIFO heredoc queue and returns chars consumed after `<<`.
    function parse_heredoc_delim(raw,   rest, strip, q, d, lead) {
        rest = raw; strip = 0; q = 0; d = ""
        if (substr(rest, 1, 1) == "-") { strip = 1; rest = substr(rest, 2) }
        sub(/^[ \t]+/, "", rest)
        lead = length(raw) - length(rest)
        if (match(rest, /^'[^']+'/))                  { q = 1; d = substr(rest, 2, RLENGTH - 2) }
        else if (match(rest, /^"[^"]+"/))             { q = 1; d = substr(rest, 2, RLENGTH - 2) }
        else if (match(rest, /^\\[^ \t;&|<>()'"#]+/)) { q = 1; d = substr(rest, 2, RLENGTH - 1) }
        else if (match(rest, /^[^ \t;&|<>()'"#]+/))   { q = 0; d = substr(rest, 1, RLENGTH) }
        if (d == "") return 0
        r_hd_q_tail++
        r_hd_q_delim[r_hd_q_tail] = d; r_hd_q_quoted[r_hd_q_tail] = q; r_hd_q_strip[r_hd_q_tail] = strip
        r_hd_q_env[r_hd_q_tail] = 0
        return lead + RLENGTH
    }

    # Strip shell regions where POSIX sh performs NO parameter expansion.
    # Quote, ANSI-C, nested `$(...)`/`$((...))`/`((...))` (with `case` pattern
    # `)` tracking), and FIFO heredoc state persists across lines of a `run:`
    # block. `s` keeps any indentation beyond the YAML block indent, so a heredoc
    # delimiter must match exactly (after leading tabs, for `<<-`), as in bash.
    function strip_non_expanding(s,   i, n, ch, prev, nextc, hd_check, adv, is_a, tail, out) {
        n = length(s)
        if (r_heredoc) {
            hd_check = s
            if (r_hd_strip) sub(/^\t+/, "", hd_check)
            if (hd_check == r_hd_delim) { dequeue_heredoc(); return "" }
            if (r_hd_quoted) return ""
            out = ""
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                if (ch == "\\" && i < n && substr(s, i + 1, 1) ~ /[$\\`]/) { i++; out = out "  "; continue }
                out = out ch
            }
            return out
        }
        out = ""; prev = ""
        for (i = 1; i <= n; i++) {
            ch = substr(s, i, 1)
            if (r_in_sq) { if (ch == "'") r_in_sq = 0; out = out " " }
            else if (r_in_ansic) {
                if (ch == "\\" && i < n) { i++; out = out "  " }
                else { if (ch == "'") r_in_ansic = 0; out = out " " }
            } else if (r_in_dq) {
                if (ch == "\\" && i < n && substr(s, i + 1, 1) ~ /["\\$`]/) { i++; out = out "  " }
                else if (ch == "$" && i < n && substr(s, i + 1, 1) == "(") {
                    is_a = (i + 2 <= n && substr(s, i + 2, 1) == "(") ? 1 : 0
                    push_sub(1, is_a); i += 1 + is_a; out = out (is_a ? "$((" : "$("); prev = "("; continue
                } else { if (ch == "\"") r_in_dq = 0; out = out ch }
            } else {
                if (r_sp > 0 && !r_arith[r_sp] && (i == 1 || prev ~ /[ \t;&|()]/)) {
                    tail = substr(s, i)
                    if (tail ~ /^case([ \t]|$)/) { r_case[r_sp]++; r_case_st[r_sp ":" r_case[r_sp]] = 1 }
                    else if (r_case[r_sp] > 0 && r_case_st[r_sp ":" r_case[r_sp]] == 1 && tail ~ /^in([ \t;#]|$)/) r_case_st[r_sp ":" r_case[r_sp]] = 2
                    else if (r_case[r_sp] > 0 && tail ~ /^esac([ \t;&|)]|$)/) r_case[r_sp]--
                }
                if (ch == "#" && (i == 1 || prev ~ /[ \t;&|()]/)) break
                else if (ch == "\\" && i < n) { i++; out = out "  " }
                else if (ch == "$" && i < n && substr(s, i + 1, 1) == "'") { r_in_ansic = 1; i++; out = out "  " }
                else if (ch == "$" && i < n && substr(s, i + 1, 1) == "(") {
                    is_a = (i + 2 <= n && substr(s, i + 2, 1) == "(") ? 1 : 0
                    push_sub(0, is_a); i += 1 + is_a; out = out (is_a ? "$((" : "$("); prev = "("; continue
                } else if (ch == "(" && i < n && substr(s, i + 1, 1) == "(" && (i == 1 || prev ~ /[ \t;&|(]/)) {
                    # `(( x << 2 ))` / `for ((...))`: arithmetic, where << is a shift.
                    push_sub(0, 1); i++; out = out "(("; prev = "("; continue
                } else if (ch == "<" && prev != "<" && i < n && substr(s, i + 1, 1) == "<" && (i + 2 > n || substr(s, i + 2, 1) != "<") && !(r_sp > 0 && r_arith[r_sp])) {
                    out = out "<<"
                    adv = parse_heredoc_delim(substr(s, i + 2))
                    if (adv > 0) { i += 1 + adv; prev = substr(s, i, 1); continue }
                    i++; prev = "<"; continue
                } else if (ch == ";" && r_sp > 0 && r_case[r_sp] > 0 && i < n && substr(s, i + 1, 1) ~ /[;&]/) {
                    r_case_st[r_sp ":" r_case[r_sp]] = 2; out = out ch
                } else if (ch == "(" && r_sp > 0) {
                    if (!(r_case[r_sp] > 0 && r_case_st[r_sp ":" r_case[r_sp]] == 2)) r_pdepth[r_sp]++
                    out = out ch
                } else if (ch == ")" && r_sp > 0) {
                    if (r_case[r_sp] > 0 && r_case_st[r_sp ":" r_case[r_sp]] == 2) r_case_st[r_sp ":" r_case[r_sp]] = 0
                    else { r_pdepth[r_sp]--; if (r_pdepth[r_sp] == 0) r_in_dq = r_dq_stack[r_sp--] }
                    out = out ch
                } else if (ch == "'") { r_in_sq = 1; out = out " " }
                else if (ch == "\"") { r_in_dq = 1; out = out ch }
                else out = out ch
            }
            prev = ch
        }
        return out
    }

    # One physical line of shell inside a run: block.
    function process_run_line(body, scope,   scan, rest, v, was_heredoc, q_before, k) {
        if (skip_block) return
        was_heredoc = r_heredoc
        if (was_heredoc && r_hd_env && match(body, /^[ \t]*[A-Za-z_][A-Za-z0-9_]*(=|<<)/)) {
            v = substr(body, RSTART, RLENGTH); gsub(/^[ \t]+|(=|<<)$/, "", v)
            defined[scope "\t" v] = 1
        }
        if (!was_heredoc && !r_in_sq && !r_in_ansic) harvest_source(body, scope)
        # `${{ ... }}` is a GitHub expression, substituted before bash ever sees
        # the line. Blank it out so its innards are not read as shell variables.
        scan = body
        while (match(scan, /\$\{\{[^}]*\}\}/)) {
            scan = substr(scan, 1, RSTART - 1) "X" substr(scan, RSTART + RLENGTH)
        }
        q_before = r_hd_q_tail
        scan = strip_non_expanding(scan)
        if (!was_heredoc) {
            harvest_assignments(scan, scope)
            if (writes_github_env(scan)) {
                harvest_env_echo(body, scope)
                for (k = q_before + 1; k <= r_hd_q_tail; k++) r_hd_q_env[k] = 1
            }
            if (r_hd_q_head <= r_hd_q_tail) dequeue_heredoc()
        }
        rest = scan
        while (match(rest, /\$\{[A-Za-z_][A-Za-z0-9_]*[}:#%\/]/)) {
            v = substr(rest, RSTART + 2, RLENGTH - 3)
            refs[++nref] = scope "\t" v "\t" NR
            rest = substr(rest, RSTART + RLENGTH)
        }
        rest = scan
        while (match(rest, /\$[A-Za-z_][A-Za-z0-9_]*/)) {
            v = substr(rest, RSTART + 1, RLENGTH - 1)
            refs[++nref] = scope "\t" v "\t" NR
            rest = substr(rest, RSTART + RLENGTH)
        }
    }

    # `. path` / `source path` -- take what the file exports as defined here.
    function harvest_source(s, scope,   rest, path, l) {
        if (!match(s, /(^|[ \t;&|])(\.|source)[ \t]+[^ \t;&|)]+/)) return
        rest = substr(s, RSTART, RLENGTH)
        sub(/^[ \t;&|]*(\.|source)[ \t]+/, "", rest)
        gsub(/["']/, "", rest)
        if (rest ~ /\$/) return          # dynamic path: cannot resolve, do not guess
        path = (rest ~ /^\//) ? rest : src_root "/" rest
        while ((getline l < path) > 0) harvest_assignments(l, scope)
        close(path)
    }

    BEGIN { job = ""; in_jobs = 0; env_ind = -1; run_ind = -1; blk_ind = -1; step_shell = ""; reset_run_state() }
    {
        line = $0; sub(/\r$/, "", line)
        if (line ~ /^[ \t]*$/) next
        ind = indent(line)
        body = line; sub(/^[ ]*/, "", body)

        # ---- inside a run: block scalar ----------------------------------
        if (run_ind >= 0) {
            if (ind > run_ind) {
                # Strip only the YAML block indent; deeper indentation is shell text.
                if (blk_ind < 0) blk_ind = ind
                process_run_line((ind >= blk_ind) ? substr(line, blk_ind + 1) : body, job)
                next
            }
            run_ind = -1
            reset_run_state()
        }

        # ---- inside an env: mapping --------------------------------------
        if (env_ind >= 0) {
            if (ind > env_ind) {
                if (match(body, /^[A-Za-z_][A-Za-z0-9_]*[ ]*:/)) {
                    v = substr(body, RSTART, RLENGTH); sub(/[ ]*:$/, "", v)
                    defined[env_scope "\t" v] = 1
                    if (env_scope == "\001WF") wf_env[v] = 1
                }
                next
            }
            env_ind = -1
        }

        if (ind == 0 && body ~ /^jobs[ ]*:/) { in_jobs = 1; job = ""; next }
        if (ind == 0 && body ~ /^env[ ]*:/)  { env_ind = 0; env_scope = "\001WF"; next }
        if (ind == 0) { in_jobs = 0; next }
        if (!in_jobs) next

        if (ind == 2 && match(body, /^[A-Za-z0-9_-]+[ ]*:[ ]*$/)) {
            job = substr(body, 1, index(body, ":") - 1); sub(/[ ]+$/, "", job)
            step_shell = ""
            next
        }
        if (job == "") next

        # A new step resets the declared shell.
        if (body ~ /^-[ ]+/) step_shell = ""
        if (match(body, /^-?[ ]*shell[ ]*:[ ]*/)) {
            step_shell = substr(body, RSTART + RLENGTH)
            gsub(/["']/, "", step_shell)
        }
        if (body ~ /^env[ ]*:/)      { env_ind = ind;     env_scope = job; next }
        if (body ~ /^-[ ]+env[ ]*:/) { env_ind = ind + 2; env_scope = job; next }
        if (match(body, /^-?[ ]*run[ ]*:/)) {
            run_ind = ind; blk_ind = -1
            reset_run_state()
            # pwsh/powershell/python/cmd have their own variable scoping; a
            # `$archive` there is not a shell variable at all.
            skip_block = (step_shell != "" && step_shell !~ /^(bash|sh)([ \t]|$)/)
            # `run: echo "$X"` puts the whole command on this line. Scanning
            # only the indented continuation missed every single-line step --
            # which is most of them.
            inline = substr(body, RSTART + RLENGTH)
            sub(/^[ \t]*/, "", inline)
            if (inline != "" && inline !~ /^[|>][-+0-9]*[ \t]*(#.*)?$/) {
                process_run_line(yaml_unquote(inline), job)
                reset_run_state()
            }
            next
        }
    }

    END {
        allow = "^(GITHUB_|RUNNER_|ACTIONS_|INPUT_|CI$|HOME$|PATH$|PWD$|OLDPWD$|USER$|LOGNAME$|SHELL$|TERM$|TMPDIR$|LANG$|LC_|HOSTNAME$|IFS$|PIPESTATUS$|BASH|FUNCNAME$|LINENO$|RANDOM$|SECONDS$|REPLY$|OSTYPE$|UID$|EUID$|PS[0-9]$)"
        bad = 0
        for (k = 1; k <= nref; k++) {
            split(refs[k], p, "\t"); j = p[1]; v = p[2]; ln = p[3]
            if (v ~ allow)        continue
            if (wf_env[v])        continue
            if (defined[j "\t" v]) continue
            printf "%s:%s: job `%s` interpolates $%s, which nothing in that job defines\n", wf, ln, j, v
            bad++
        }
        exit (bad > 0) ? 1 : 0
    }
