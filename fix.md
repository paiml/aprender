FIX at a977b292a for Haiku-adv FAIL 7397975332 (and #7861 7398128914 finding 1):
- accessibility.rs: void, pair, tag and label regexes capture attrs with `(?:"[^"]*"|'[^']*'|[^'">])*`, so a quoted `>` no longer ends the tag. Test `markup_gt_inside_quoted_value_is_not_tag_end` (img, input, a, label rows + one true refusal).
- role=presentation|none and aria-hidden=true images exempt from 1.1.1; test `markup_decorative_images_exempt` (+ aria-hidden=false still refused).
Nits 2-3 (unreachable "image" skip entry, per-control regex compile) not changed. Not compiled locally; rustfmt --check clean.
