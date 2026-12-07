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

    # A command whose stdout reaches $GITHUB_ENV defines, for later steps, every
    # NAME it writes as `NAME=value` or `NAME<<DELIM`. Applied to ONE command
    # segment (see seg_end), never to a whole physical line.
    function writes_github_env(s) { return s ~ /(>>?|tee[ \t]+((-a|--append)[ \t]+)?)[ \t]*"?\$\{?GITHUB_ENV([^A-Za-z0-9_]|$)/ }

    # Does this segment send its stdout somewhere of its own (`> f`, `>> f`,
    # `>&2`)? Then it cannot also reach an enclosing `{ ... } >> "$GITHUB_ENV"`.
    # `2>...` and `>&1` leave stdout alone.
    function redirects_stdout(s) { return s ~ /(^|[^0-9>&])1?>>?[ \t]*([^&> \t]|&[ \t]*[02-9])/ }

    # `echo 'FOO=bar' >> "$GITHUB_ENV"`: the name sits inside quotes, which the
    # stripped text blanks, so read it from the raw segment. Returns " N1 N2".
    function env_echo_names(s,   rest, name, out) {
        rest = s; out = ""
        while (match(rest, /(^|[ \t;&|{(])(echo|printf)([ \t]+-[A-Za-z]+)*[ \t]+["']?[A-Za-z_][A-Za-z0-9_]*(=|<<)/)) {
            name = substr(rest, RSTART, RLENGTH)
            sub(/(=|<<)$/, "", name); sub(/^.*[ \t"']/, "", name)
            out = out " " name
            rest = substr(rest, RSTART + RLENGTH)
        }
        return out
    }

    function commit_names(names, scope,   n, i, parts) {
        n = split(names, parts, " ")
        for (i = 1; i <= n; i++) defined[scope "\t" parts[i]] = 1
    }

    # A YAML-quoted inline `run:` value is unquoted by YAML before bash sees it.
    # Sets yq_ok = 0 when the scalar is not closed (it continues on the next
    # line, or is malformed) and returns `s` untouched as the raw fallback.
    function yaml_unquote(s,   i, n, ch, out, q) {
        yq_ok = 1
        q = substr(s, 1, 1)
        if (q != "'" && q != "\"") return s
        n = length(s); out = ""
        for (i = 2; i <= n; i++) {
            ch = substr(s, i, 1)
            if (q == "'") {
                if (ch == "'") {
                    if (substr(s, i + 1, 1) == "'") { out = out "'"; i++; continue }
                    return out
                }
            } else {
                if (ch == "\"") return out
                if (ch == "\\" && i < n) {
                    ch = substr(s, ++i, 1)
                    if (ch == "t") ch = "\t"
                    else if (ch !~ /["\\\/]/) ch = "\\" ch
                }
            }
            out = out ch
        }
        yq_ok = 0
        return s
    }

    # A quoted inline `run:` scalar may span lines; YAML folds them with spaces.
    # Unquote once it closes, or (force) fall back to the raw text.
    function flush_yaml_quoted(force,   u) {
        u = yaml_unquote(yq_pend)
        if (!yq_ok && !force) return
        yq_pend = ""
        process_run_line(u, yq_job)
    }

    function blanks(k,   o) { o = ""; while (k-- > 0) o = o " "; return o }

    function reset_run_state() {
        r_in_sq = 0; r_in_dq = 0; r_in_ansic = 0; r_sp = 0; r_cont = 0; r_nev = 0
        r_heredoc = 0; r_hd_delim = ""; r_hd_quoted = 0; r_hd_strip = 0; r_hd_env = 0; r_hd_grp = 0; r_hd_cur = 0
        r_hd_q_head = 1; r_hd_q_tail = 0
        r_gdepth = 0
        seg_raw = ""; seg_strip = ""; seg_hd_lo = 0; seg_hd_hi = 0; seg_close = 0
    }

    function dequeue_heredoc() {
        if (r_hd_q_head <= r_hd_q_tail) {
            r_heredoc = 1; r_hd_cur = r_hd_q_head
            r_hd_delim = r_hd_q_delim[r_hd_q_head]; r_hd_quoted = r_hd_q_quoted[r_hd_q_head]; r_hd_strip = r_hd_q_strip[r_hd_q_head]
            r_hd_env = r_hd_q_env[r_hd_q_head]; r_hd_grp = r_hd_q_grp[r_hd_q_head]
            r_hd_q_head++
        } else {
            r_heredoc = 0; r_hd_delim = ""; r_hd_quoted = 0; r_hd_strip = 0; r_hd_env = 0; r_hd_grp = 0; r_hd_cur = 0
        }
    }

    # Route heredoc k's NAME= body lines: v < 0 -> $GITHUB_ENV, v > 0 -> the
    # pending buffer of brace group v, v == 0 -> nowhere.
    function tag_heredoc(k, v) {
        if (v < 0) { r_hd_q_env[k] = 1; r_hd_q_grp[k] = 0 } else { r_hd_q_grp[k] = v }
        if (r_heredoc && k == r_hd_cur) { r_hd_env = r_hd_q_env[k]; r_hd_grp = r_hd_q_grp[k] }
    }

    # ---- command segments ------------------------------------------------
    # A segment is one top-level command (pipeline) between `;`, `&&`, `||`,
    # `&`, `{`, `}` and the end of the logical line. GITHUB_ENV names are
    # harvested per segment, so `echo "A=1"; echo x >> "$GITHUB_ENV"` does not
    # define A. Inside `{ ... }` a segment's names wait in a per-depth buffer
    # until the closing `}` says where the group's stdout goes.
    function seg_add(raw, scan, a, b, qb,   k) {
        if (b <= a) return
        seg_raw = seg_raw " " substr(raw, a, b - a)
        seg_strip = seg_strip " " substr(scan, a, b - a)
        for (k = qb + 1; k <= r_hd_q_tail; k++)
            if (r_hd_q_pos[k] >= a && r_hd_q_pos[k] < b) { if (!seg_hd_lo) seg_hd_lo = k; seg_hd_hi = k }
    }

    function seg_end(scope,   d, k, dest) {
        dest = 0
        if (writes_github_env(seg_strip)) dest = -1
        else if (r_gdepth - seg_close > 0 && !redirects_stdout(seg_strip)) dest = r_gdepth - seg_close
        if (seg_close) {
            # `} >> "$GITHUB_ENV"`: commit the group; `}` alone: hand it to the
            # enclosing group; `} > /tmp/x`: discard it.
            d = r_gdepth--
            if (dest < 0) commit_names(r_gbuf[d], scope)
            else if (dest > 0) r_gbuf[dest] = r_gbuf[dest] r_gbuf[d]
            for (k = r_hd_q_head; k <= r_hd_q_tail; k++) if (r_hd_q_grp[k] == d) tag_heredoc(k, dest)
            if (r_heredoc && r_hd_grp == d) tag_heredoc(r_hd_cur, dest)
            r_gbuf[d] = ""
        } else if (dest < 0) commit_names(env_echo_names(seg_raw), scope)
        else if (dest > 0) r_gbuf[dest] = r_gbuf[dest] env_echo_names(seg_raw)
        if (dest != 0) for (k = seg_hd_lo; k && k <= seg_hd_hi; k++) tag_heredoc(k, dest)
        seg_raw = ""; seg_strip = ""; seg_hd_lo = 0; seg_hd_hi = 0; seg_close = 0
    }

    function add_ev(t, p, l) { r_nev++; r_ev_t[r_nev] = t; r_ev_p[r_nev] = p; r_ev_l[r_nev] = l }

    # Text of the current line since the last segment event: `{` / `}` are
    # reserved words only in command position.
    function since_ev(out) { return (r_nev > 0) ? substr(out, r_ev_p[r_nev] + r_ev_l[r_nev]) : out }

    function push_sub(dq, arith) {
        r_dq_stack[++r_sp] = dq; r_pdepth[r_sp] = arith ? 2 : 1; r_arith[r_sp] = arith
        r_case[r_sp] = 0; r_in_dq = 0
    }

    # Parse `<<[-][ \t]*(['"]?DELIM['"]?|\DELIM)` starting after `<<`.
    # Enqueues onto the FIFO heredoc queue and returns chars consumed after `<<`.
    # `pos` is the column of the `<<`, used to attribute it to a segment.
    function parse_heredoc_delim(raw, pos,   rest, strip, q, d, lead) {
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
        r_hd_q_env[r_hd_q_tail] = 0; r_hd_q_grp[r_hd_q_tail] = 0; r_hd_q_pos[r_hd_q_tail] = pos
        return lead + RLENGTH
    }

    # Strip shell regions where POSIX sh performs NO parameter expansion.
    # Quote, ANSI-C, nested `$(...)`/`$((...))`/`((...))` (with `case` pattern
    # `)` tracking), and FIFO heredoc state persists across lines of a `run:`
    # block. `s` keeps any indentation beyond the YAML block indent, so a heredoc
    # delimiter must match exactly (after leading tabs, for `<<-`), as in bash.
    # The result is column-aligned with `s` (every consumed char yields one
    # output char, up to a comment) so segment cuts apply to both. Top-level
    # `;` `&&` `||` `&` `{` `}` are recorded as segment events, and an unquoted
    # trailing `\` sets r_cont (the logical line continues).
    function strip_non_expanding(s,   i, n, ch, prev, nextc, hd_check, adv, is_a, tail, out) {
        n = length(s); r_nev = 0; r_cont = 0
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
                else if (ch == "\\") { r_cont = 1; out = out ch }
                else if (ch == "$" && i < n && substr(s, i + 1, 1) == "'") { r_in_ansic = 1; i++; out = out "  " }
                else if (ch == "$" && i < n && substr(s, i + 1, 1) == "(") {
                    is_a = (i + 2 <= n && substr(s, i + 2, 1) == "(") ? 1 : 0
                    push_sub(0, is_a); i += 1 + is_a; out = out (is_a ? "$((" : "$("); prev = "("; continue
                } else if (ch == "(" && i < n && substr(s, i + 1, 1) == "(" && (i == 1 || prev ~ /[ \t;&|(]/)) {
                    # `(( x << 2 ))` / `for ((...))`: arithmetic, where << is a shift.
                    push_sub(0, 1); i++; out = out "(("; prev = "("; continue
                } else if (ch == "<" && prev != "<" && i < n && substr(s, i + 1, 1) == "<" && (i + 2 > n || substr(s, i + 2, 1) != "<") && !(r_sp > 0 && r_arith[r_sp])) {
                    # Emit `<<` plus one blank per delimiter char, keeping columns.
                    adv = parse_heredoc_delim(substr(s, i + 2), i)
                    out = out "<<" blanks(adv)
                    # Both `<`s (and the delimiter) are consumed here; the loop's
                    # own i++ steps past the last of them.
                    i += 1 + adv; prev = (adv > 0) ? substr(s, i, 1) : "<"; continue
                } else if (ch == ";" && r_sp > 0 && r_case[r_sp] > 0 && i < n && substr(s, i + 1, 1) ~ /[;&]/) {
                    r_case_st[r_sp ":" r_case[r_sp]] = 2; out = out ch
                } else if (ch == "(" && r_sp > 0) {
                    if (!(r_case[r_sp] > 0 && r_case_st[r_sp ":" r_case[r_sp]] == 2)) r_pdepth[r_sp]++
                    out = out ch
                } else if (ch == ")" && r_sp > 0) {
                    if (r_case[r_sp] > 0 && r_case_st[r_sp ":" r_case[r_sp]] == 2) r_case_st[r_sp ":" r_case[r_sp]] = 0
                    else { r_pdepth[r_sp]--; if (r_pdepth[r_sp] == 0) r_in_dq = r_dq_stack[r_sp--] }
                    out = out ch
                } else if (r_sp == 0 && (ch == "&" || ch == "|") && i < n && substr(s, i + 1, 1) == ch) {
                    add_ev("S", i, 2); i++; out = out ch ch; prev = ch; continue
                } else if (r_sp == 0 && (ch == ";" || (ch == "&" && prev !~ /[<>|]/ && (i == n || substr(s, i + 1, 1) != ">")))) {
                    add_ev("S", i, 1); out = out ch
                } else if (r_sp == 0 && ch == "{" && (i == n || substr(s, i + 1, 1) ~ /[ \t]/) \
                           && since_ev(out) ~ /^[ \t]*(((then|do|else|!)[ \t]+))*$/) {
                    add_ev("O", i, 1); out = out ch
                } else if (r_sp == 0 && ch == "}" && (i == n || substr(s, i + 1, 1) ~ /[ \t;&|<>)]/) \
                           && since_ev(out) ~ /^[ \t]*$/) {
                    add_ev("C", i, 1); out = out ch
                } else if (ch == "'") { r_in_sq = 1; out = out " " }
                else if (ch == "\"") { r_in_dq = 1; out = out ch }
                else out = out ch
            }
            prev = ch
        }
        return out
    }

    # One physical line of shell inside a run: block.
    function process_run_line(body, scope,   scan, raw, rest, v, was_heredoc, q_before, e, start) {
        if (skip_block) return
        was_heredoc = r_heredoc
        if (was_heredoc && (r_hd_env || r_hd_grp > 0) && match(body, /^[ \t]*[A-Za-z_][A-Za-z0-9_]*(=|<<)/)) {
            v = substr(body, RSTART, RLENGTH); gsub(/^[ \t]+|(=|<<)$/, "", v)
            if (r_hd_env) defined[scope "\t" v] = 1
            else r_gbuf[r_hd_grp] = r_gbuf[r_hd_grp] " " v
        }
        if (!was_heredoc && !r_in_sq && !r_in_ansic) harvest_source(body, scope)
        # `${{ ... }}` is a GitHub expression, substituted before bash ever sees
        # the line. Blank it out so its innards are not read as shell variables.
        scan = body
        while (match(scan, /\$\{\{[^}]*\}\}/)) {
            scan = substr(scan, 1, RSTART - 1) "X" substr(scan, RSTART + RLENGTH)
        }
        raw = scan
        q_before = r_hd_q_tail
        scan = strip_non_expanding(scan)
        if (!was_heredoc) {
            harvest_assignments(scan, scope)
            # Cut the line into command segments at the events the stripper saw.
            start = 1
            for (e = 1; e <= r_nev; e++) {
                seg_add(raw, scan, start, r_ev_p[e], q_before)
                seg_end(scope)
                if (r_ev_t[e] == "O") { r_gdepth++; r_gbuf[r_gdepth] = "" }
                else if (r_ev_t[e] == "C" && r_gdepth > 0) seg_close = 1
                start = r_ev_p[e] + r_ev_l[e]
            }
            seg_add(raw, scan, start, length(scan) + 1, q_before)
            # A trailing `\`, an open quote or an open `$(` continues the logical
            # line: the segment carries on, and (bar `$(`) so does any heredoc
            # body, which bash starts reading only after the logical line ends.
            if (!(r_cont || r_in_sq || r_in_dq || r_in_ansic || r_sp > 0)) seg_end(scope)
            if (r_hd_q_head <= r_hd_q_tail && !(r_cont || r_in_sq || r_in_dq || r_in_ansic)) dequeue_heredoc()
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

        # ---- inside a run: value (block scalar or inline continuation) ----
        # run_ind is the column of the `run` key itself: anything deeper is
        # still the value; a sibling key (`env:`) at that column ends it.
        if (run_ind >= 0) {
            if (ind > run_ind) {
                if (yq_pend != "") { yq_pend = yq_pend " " body; flush_yaml_quoted(0); next }
                # Strip only the YAML block indent; deeper indentation is shell text.
                if (blk_ind < 0) blk_ind = ind
                process_run_line((ind >= blk_ind) ? substr(line, blk_ind + 1) : body, job)
                next
            }
            if (yq_pend != "") flush_yaml_quoted(1)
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
            run_ind = ind + index(body, "run") - 1; blk_ind = -1
            reset_run_state()
            # pwsh/powershell/python/cmd have their own variable scoping; a
            # `$archive` there is not a shell variable at all.
            skip_block = (step_shell != "" && step_shell !~ /^(bash|sh)([ \t]|$)/)
            # `run: echo "$X"` puts the whole command on this line. Scanning
            # only the indented continuation missed every single-line step --
            # which is most of them.
            inline = substr(body, RSTART + RLENGTH)
            sub(/^[ \t]*/, "", inline)
            # Quote state is NOT reset after the inline part: a plain scalar
            # continues on deeper-indented lines (`run: jq '` / `.a` / `'`), and
            # a quoted one is buffered in yq_pend until it closes.
            if (inline != "" && inline !~ /^[|>][-+0-9]*[ \t]*(#.*)?$/) {
                if (inline ~ /^["']/) { yq_pend = inline; yq_job = job; flush_yaml_quoted(0) }
                else process_run_line(inline, job)
            }
            next
        }
    }

    END {
        if (yq_pend != "") flush_yaml_quoted(1)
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
