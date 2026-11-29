# subcommand-rows.awk — verb rows of one clap `--help` Commands block (U-08,
# aprender#7485). Prints "name<TAB>rest-of-row" for each verb row.
#
# The grouped root help prints unindented headings ("Models:", "Lint checks:")
# inside the Commands block. Only a line that is not such a heading, and not
# the Options/Arguments/Usage section, ends the block. Run: awk -f this file.
/^[Cc]ommands:/ { inb=1; next }
/^(Options|Arguments|Usage):/ { inb=0 }
/^[A-Za-z]/ && !/^[A-Za-z][A-Za-z -]*:$/ { inb=0 }
inb && /^  [a-z][a-z0-9._-]*([[:space:]]|$)/ {
    n=$1; sub(/^  [^ ]+[ ]*/, ""); print n "\t" $0 }
