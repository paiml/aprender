//! Integration tests for FETCH FIRST/NEXT n ROWS ONLY and CTE body refusals

use trueno_db::query::{QueryEngine, QueryPlan};
use trueno_db::Error;

fn parse_ok(sql: &str) -> QueryPlan {
    QueryEngine::new().parse(sql).expect("query should parse")
}

fn is_parse_error(sql: &str) -> bool {
    matches!(QueryEngine::new().parse(sql), Err(Error::ParseError(_)))
}

fn assert_cte_refused(sql: &str, needle: &str) {
    match QueryEngine::new().parse(sql) {
        Err(Error::ParseError(msg)) => assert!(msg.contains(needle), "{msg}"),
        other => panic!("expected a WITH parse refusal for {sql}, got {other:?}"),
    }
}

#[test]
fn fetch_first_n_rows_only_sets_limit() {
    assert_eq!(parse_ok("SELECT a FROM t FETCH FIRST 3 ROWS ONLY").limit, Some(3));
}

#[test]
fn fetch_next_is_accepted_like_fetch_first() {
    assert_eq!(parse_ok("SELECT a FROM t FETCH NEXT 2 ROWS ONLY").limit, Some(2));
}

#[test]
fn fetch_singular_row_keyword_is_accepted() {
    assert_eq!(parse_ok("SELECT a FROM t FETCH FIRST ROW ONLY").limit, Some(1));
    assert_eq!(parse_ok("SELECT a FROM t FETCH FIRST 1 ROW ONLY").limit, Some(1));
}

#[test]
fn fetch_plan_matches_limit_plan_with_order_by() {
    let fetch = parse_ok("SELECT a FROM t ORDER BY a FETCH FIRST 3 ROWS ONLY");
    let limit = parse_ok("SELECT a FROM t ORDER BY a LIMIT 3");
    assert_eq!(fetch, limit);
}

#[test]
fn fetch_with_ties_is_refused() {
    assert!(is_parse_error("SELECT a FROM t ORDER BY a FETCH FIRST 3 ROWS WITH TIES"));
}

#[test]
fn fetch_percent_is_refused() {
    assert!(is_parse_error("SELECT a FROM t FETCH FIRST 10 PERCENT ROWS ONLY"));
}

#[test]
fn fetch_non_integer_count_is_refused() {
    assert!(is_parse_error("SELECT a FROM t FETCH FIRST 1.5 ROWS ONLY"));
}

#[test]
fn limit_and_fetch_together_is_refused() {
    assert!(is_parse_error("SELECT a FROM t LIMIT 2 FETCH FIRST 3 ROWS ONLY"));
}

#[test]
fn cte_with_fetch_is_refused_not_dropped() {
    let sql = "WITH t AS (SELECT a FROM src FETCH FIRST 3 ROWS ONLY) SELECT a FROM t";
    match QueryEngine::new().parse(sql) {
        Err(Error::ParseError(msg)) => assert!(msg.contains("WITH"), "{msg}"),
        other => panic!("CTE FETCH must be a WITH parse error, got {other:?}"),
    }
}

#[test]
fn cte_without_fetch_or_limit_parses_unchanged() {
    let with_cte = parse_ok("WITH t AS (SELECT a FROM src) SELECT a FROM t");
    assert_eq!(with_cte, parse_ok("SELECT a FROM t"));
    assert_eq!(with_cte.limit, None);
}

#[test]
fn top_level_fetch_still_works_alongside_a_cte() {
    let plan = parse_ok("WITH t AS (SELECT a FROM src) SELECT a FROM t FETCH FIRST 3 ROWS ONLY");
    assert_eq!(plan.limit, Some(3));
}

#[test]
fn cte_union_body_with_fetch_is_refused() {
    let sql = "WITH t AS ((SELECT a FROM s FETCH FIRST 3 ROWS ONLY) UNION ALL (SELECT a FROM u)) SELECT a FROM t";
    assert!(is_parse_error(sql));
}

#[test]
fn cte_parenthesised_body_with_limit_is_refused() {
    assert!(is_parse_error("WITH t AS ((SELECT a FROM s LIMIT 3)) SELECT a FROM t"));
}

#[test]
fn cte_nested_with_limit_is_refused() {
    let sql = "WITH a AS (WITH b AS (SELECT x FROM s LIMIT 3) SELECT x FROM b) SELECT x FROM a";
    assert!(is_parse_error(sql));
}

#[test]
fn cte_data_modifying_bodies_are_refused() {
    assert_cte_refused("WITH t AS (INSERT INTO s (a) SELECT a FROM u) SELECT a FROM t", "INSERT");
    assert_cte_refused(
        "WITH t AS (INSERT INTO s (a) SELECT a FROM u LIMIT 3) SELECT a FROM t",
        "INSERT",
    );
    assert_cte_refused("WITH t AS (UPDATE s SET a = 1 RETURNING a) SELECT a FROM t", "UPDATE");
}

#[test]
fn cte_values_and_select_bodies_still_parse() {
    assert_eq!(parse_ok("WITH t AS (VALUES (1), (2)) SELECT column1 FROM t").limit, None);
    assert_eq!(parse_ok("WITH t AS (SELECT a FROM s) SELECT a FROM t").limit, None);
}

#[test]
fn cte_union_body_without_limit_parses() {
    let sql = "WITH t AS ((SELECT a FROM s) UNION ALL (SELECT a FROM u)) SELECT a FROM t";
    assert_eq!(parse_ok(sql).limit, None);
}

#[test]
fn cte_where_body_is_refused_not_dropped() {
    assert_cte_refused("WITH t AS (SELECT a FROM src WHERE a > 5) SELECT a FROM t", "WHERE");
}

#[test]
fn cte_subquery_limit_inside_where_is_refused() {
    let sql = "WITH t AS (SELECT a FROM s WHERE a IN (SELECT a FROM u LIMIT 2)) SELECT a FROM t";
    assert_cte_refused(sql, "WHERE");
}

#[test]
fn cte_nested_with_without_limit_parses() {
    let sql = "WITH a AS (WITH b AS (SELECT x FROM s) SELECT x FROM b) SELECT x FROM a";
    assert_eq!(parse_ok(sql).limit, None);
}

#[test]
fn derived_table_with_fetch_is_refused_not_dropped() {
    let sql = "SELECT a FROM (SELECT a FROM s FETCH FIRST 3 ROWS ONLY) AS x";
    let err = QueryEngine::new().parse(sql).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("Derived tables / subqueries in FROM are not supported"),
        "expected derived-table parse error, got: {msg}"
    );
}

#[test]
fn cte_derived_table_with_fetch_is_refused_not_dropped() {
    let sql =
        "WITH t AS (SELECT a FROM (SELECT a FROM s FETCH FIRST 3 ROWS ONLY) x) SELECT a FROM t";
    assert_cte_refused(sql, "FETCH");
}

#[test]
fn cte_derived_table_with_limit_is_refused_not_dropped() {
    let sql = "WITH t AS (SELECT a FROM (SELECT a FROM s LIMIT 2) x) SELECT a FROM t";
    assert_cte_refused(sql, "LIMIT");
}

#[test]
fn cte_join_derived_table_with_limit_is_refused_not_dropped() {
    let sql =
        "WITH t AS (SELECT a FROM s JOIN (SELECT a FROM u LIMIT 2) x ON s.a = x.a) SELECT a FROM t";
    assert_cte_refused(sql, "LIMIT");
}
