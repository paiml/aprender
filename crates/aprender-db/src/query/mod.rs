//! Query parsing and execution
//!
//! Toyota Way Principles:
//! - Kaizen: JIT compilation eliminates interpreter overhead (Neumann 2011)
//! - Muda elimination: Kernel fusion (Wu et al. 2012)
//!
//! ## Phase 1 SQL Subset
//!
//! Supports analytics workload (OLAP):
//! - SELECT with column list or *
//! - FROM single table (no JOINs in Phase 1)
//! - WHERE with simple predicates (>, <, =, >=, <=, !=)
//! - GROUP BY with aggregations (SUM, AVG, COUNT, MIN, MAX)
//! - ORDER BY (ASC/DESC)
//! - LIMIT
//!
//! References:
//! - sqlparser-rs: <https://docs.rs/sqlparser>
//! - TPC-H queries: Analytics benchmark patterns

pub mod executor;

pub use executor::QueryExecutor;

use sqlparser::ast::{Expr, Fetch, Query, Select, SelectItem, SetExpr, Statement, TableFactor};
use sqlparser::dialect::GenericDialect;
use sqlparser::parser::Parser;

/// Type alias for aggregation tuple (function, column, optional alias)
pub type Aggregation = (AggregateFunction, String, Option<String>);

/// Parsed SQL query with extracted components
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryPlan {
    /// Selected columns (or * for all)
    pub columns: Vec<String>,
    /// Table name
    pub table: String,
    /// WHERE clause expression (optional)
    pub filter: Option<String>,
    /// GROUP BY columns (optional)
    pub group_by: Vec<String>,
    /// Aggregation functions: (function, column, alias)
    pub aggregations: Vec<Aggregation>,
    /// ORDER BY clauses
    pub order_by: Vec<(String, OrderDirection)>,
    /// LIMIT count (optional)
    pub limit: Option<usize>,
}

/// Supported aggregation functions
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregateFunction {
    /// Sum of values
    Sum,
    /// Average of values
    Avg,
    /// Count of rows
    Count,
    /// Minimum value
    Min,
    /// Maximum value
    Max,
}

/// Sort order direction
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderDirection {
    /// Ascending order (smallest first)
    Asc,
    /// Descending order (largest first)
    Desc,
}

/// Query parser and executor
pub struct QueryEngine {
    dialect: GenericDialect,
}

impl Default for QueryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryEngine {
    /// Create a new query engine
    #[must_use]
    pub const fn new() -> Self {
        Self { dialect: GenericDialect {} }
    }

    /// Parse SQL query into query plan
    ///
    /// # Errors
    /// Returns error if:
    /// - SQL syntax is invalid
    /// - Query uses unsupported features (JOINs, subqueries, etc.)
    /// - Multiple statements provided
    ///
    /// # Example
    /// ```
    /// use trueno_db::query::QueryEngine;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let engine = QueryEngine::new();
    /// let plan = engine.parse("SELECT id, name FROM users WHERE age > 18")?;
    /// assert_eq!(plan.table, "users");
    /// # Ok(())
    /// # }
    pub fn parse(&self, sql: &str) -> crate::Result<QueryPlan> {
        // Handle empty query
        if sql.trim().is_empty() {
            return Ok(QueryPlan {
                columns: vec!["*".to_string()],
                table: String::new(),
                filter: None,
                group_by: Vec::new(),
                aggregations: Vec::new(),
                order_by: Vec::new(),
                limit: None,
            });
        }

        // Parse SQL
        let statements = Parser::parse_sql(&self.dialect, sql)
            .map_err(|e| crate::Error::ParseError(format!("SQL parse error: {e}")))?;

        // Validate single statement
        if statements.len() != 1 {
            return Err(crate::Error::ParseError("Only single statements supported".to_string()));
        }

        // Extract SELECT statement
        let stmt = &statements[0];
        let Statement::Query(query) = stmt else {
            return Err(crate::Error::ParseError("Only SELECT queries supported".to_string()));
        };

        Self::parse_select_query(query)
    }

    fn parse_select_query(query: &Query) -> crate::Result<QueryPlan> {
        // A CTE body is never executed. Its WHERE, FETCH, LIMIT and OFFSET are refused,
        // not dropped. Its other clauses (projection, FROM, GROUP BY, ORDER BY) are still
        // dropped without error, so the plan names the CTE's own name as the table.
        for cte in query.with.iter().flat_map(|with| &with.cte_tables) {
            if cte_body_is_unsupported(&cte.query)? {
                return Err(crate::Error::ParseError(format!(
                    "WITH: WHERE/FETCH/LIMIT/OFFSET inside CTE `{}` is not supported",
                    cte.alias.name.value
                )));
            }
        }

        // Extract SELECT body
        let SetExpr::Select(select) = query.body.as_ref() else {
            return Err(crate::Error::ParseError("Only SELECT queries supported".to_string()));
        };

        // Extract table name (FROM clause)
        let table = Self::extract_table_name(select)?;

        // Extract columns and aggregations
        let (columns, aggregations) = Self::extract_columns(&select.projection)?;

        // Extract WHERE clause
        let filter = select.selection.as_ref().map(ToString::to_string);

        // Extract GROUP BY
        let group_by = Self::extract_group_by(&select.group_by);

        // Extract ORDER BY
        let order_by = Self::extract_order_by(query.order_by.as_ref());

        // OFFSET is not implemented. Dropping it would return the first rows
        // instead of the requested page, so refuse the query instead.
        if query.offset.is_some() {
            return Err(crate::Error::ParseError("OFFSET is not supported".to_string()));
        }

        // Extract LIMIT, or its SQL-standard spelling FETCH FIRST/NEXT n ROWS ONLY
        let fetch_limit = Self::extract_fetch(query.fetch.as_ref(), query.limit.as_ref())?;
        let limit = Self::extract_limit(query.limit.as_ref()).or(fetch_limit);

        Ok(QueryPlan { columns, table, filter, group_by, aggregations, order_by, limit })
    }

    fn extract_table_name(select: &Select) -> crate::Result<String> {
        if select.from.is_empty() {
            return Ok(String::new());
        }

        if select.from.len() > 1 {
            return Err(crate::Error::ParseError(
                "Multiple tables not supported in Phase 1".to_string(),
            ));
        }

        let table_with_joins = &select.from[0];
        if !table_with_joins.joins.is_empty() {
            return Err(crate::Error::ParseError("JOINs not supported in Phase 1".to_string()));
        }

        match &table_with_joins.relation {
            TableFactor::Table { .. } => Ok(table_with_joins.relation.to_string()),
            TableFactor::Derived { .. } => Err(crate::Error::ParseError(
                "Derived tables / subqueries in FROM are not supported in Phase 1".to_string(),
            )),
            _ => Err(crate::Error::ParseError(
                "Unsupported table factor in FROM in Phase 1".to_string(),
            )),
        }
    }

    fn extract_columns(
        projection: &[SelectItem],
    ) -> crate::Result<(Vec<String>, Vec<Aggregation>)> {
        let mut columns = Vec::new();
        let mut aggregations = Vec::new();

        for item in projection {
            match item {
                SelectItem::Wildcard(_) => {
                    columns.push("*".to_string());
                }
                SelectItem::UnnamedExpr(expr) => {
                    if let Some((func, col)) = Self::extract_aggregate(expr) {
                        aggregations.push((func, col, None));
                    } else {
                        columns.push(expr.to_string());
                    }
                }
                SelectItem::ExprWithAlias { expr, alias } => {
                    if let Some((func, col)) = Self::extract_aggregate(expr) {
                        aggregations.push((func, col, Some(alias.value.clone())));
                    } else {
                        columns.push(alias.value.clone());
                    }
                }
                SelectItem::QualifiedWildcard(..) => {
                    return Err(crate::Error::ParseError(
                        "Qualified wildcards not supported".to_string(),
                    ))
                }
            }
        }

        Ok((columns, aggregations))
    }

    fn extract_aggregate(expr: &Expr) -> Option<(AggregateFunction, String)> {
        if let Expr::Function(func) = expr {
            let func_name = func.name.to_string().to_uppercase();
            let agg_func = match func_name.as_str() {
                "SUM" => AggregateFunction::Sum,
                "AVG" => AggregateFunction::Avg,
                "COUNT" => AggregateFunction::Count,
                "MIN" => AggregateFunction::Min,
                "MAX" => AggregateFunction::Max,
                _ => return None,
            };

            // Extract column name from arguments
            let col = match &func.args {
                sqlparser::ast::FunctionArguments::List(func_arg_list) => {
                    func_arg_list.args.first().map_or_else(|| "*".to_string(), ToString::to_string)
                }
                _ => "*".to_string(),
            };
            return Some((agg_func, col));
        }
        None
    }

    fn extract_group_by(group_by: &sqlparser::ast::GroupByExpr) -> Vec<String> {
        match group_by {
            sqlparser::ast::GroupByExpr::All(_) => Vec::new(),
            sqlparser::ast::GroupByExpr::Expressions(exprs, _) => {
                exprs.iter().map(ToString::to_string).collect()
            }
        }
    }

    fn extract_order_by(
        order_by: Option<&sqlparser::ast::OrderBy>,
    ) -> Vec<(String, OrderDirection)> {
        order_by
            .map(|ob| {
                ob.exprs
                    .iter()
                    .map(|o| {
                        let col = o.expr.to_string();
                        let dir = if o.asc.unwrap_or(true) {
                            OrderDirection::Asc
                        } else {
                            OrderDirection::Desc
                        };
                        (col, dir)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn extract_limit(limit: Option<&Expr>) -> Option<usize> {
        limit.and_then(|expr| {
            if let Expr::Value(sqlparser::ast::Value::Number(n, _)) = expr {
                n.parse().ok()
            } else {
                None
            }
        })
    }

    /// `FETCH FIRST/NEXT n ROWS ONLY` is the standard spelling of `LIMIT n`.
    /// Shapes that cannot be honoured are refused, never silently dropped.
    fn extract_fetch(fetch: Option<&Fetch>, limit: Option<&Expr>) -> crate::Result<Option<usize>> {
        let Some(fetch) = fetch else {
            return Ok(None);
        };
        if fetch.with_ties {
            return Err(crate::Error::ParseError("FETCH ... WITH TIES not supported".to_string()));
        }
        if fetch.percent {
            return Err(crate::Error::ParseError("FETCH ... PERCENT not supported".to_string()));
        }
        if limit.is_some() {
            return Err(crate::Error::ParseError(
                "LIMIT and FETCH cannot be combined in one query".to_string(),
            ));
        }
        match fetch.quantity.as_ref() {
            // `FETCH FIRST ROW ONLY` names no count: it means one row.
            None => Ok(Some(1)),
            Some(Expr::Value(sqlparser::ast::Value::Number(n, _))) => n
                .parse::<usize>()
                .map(Some)
                .map_err(|_| crate::Error::ParseError(format!("invalid FETCH count: {n}"))),
            Some(other) => Err(crate::Error::ParseError(format!(
                "FETCH count must be a non-negative integer literal, got: {other}"
            ))),
        }
    }
}

/// True when a CTE body carries a WHERE, FETCH, LIMIT or OFFSET: in its own clauses,
/// in its body (following parenthesised and set-operation sides), or in a nested CTE.
/// A body WHERE is refused too, because the rows it filters are never read.
fn cte_body_is_unsupported(query: &Query) -> crate::Result<bool> {
    Ok(has_own_row_limit(query)
        || nested_ctes_are_unsupported(query)?
        || set_expr_is_unsupported(&query.body)?)
}

fn has_own_row_limit(query: &Query) -> bool {
    query.fetch.is_some() || query.limit.is_some() || query.offset.is_some()
}

fn nested_ctes_are_unsupported(query: &Query) -> crate::Result<bool> {
    for cte in query.with.iter().flat_map(|with| &with.cte_tables) {
        if cte_body_is_unsupported(&cte.query)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn table_factor_is_unsupported(tf: &TableFactor) -> bool {
    match tf {
        TableFactor::Derived { .. } => true,
        TableFactor::NestedJoin { table_with_joins, .. } => {
            table_with_joins_is_unsupported(table_with_joins)
        }
        _ => false,
    }
}

fn table_with_joins_is_unsupported(twj: &sqlparser::ast::TableWithJoins) -> bool {
    table_factor_is_unsupported(&twj.relation)
        || twj.joins.iter().any(|j| table_factor_is_unsupported(&j.relation))
}

fn set_expr_is_unsupported(body: &SetExpr) -> crate::Result<bool> {
    match body {
        // A SELECT's own LIMIT/FETCH sits on the enclosing Query, checked above.
        SetExpr::Select(select) => {
            Ok(select.selection.is_some()
                || select.from.iter().any(table_with_joins_is_unsupported))
        }
        SetExpr::Values(_) | SetExpr::Table(_) => Ok(false),
        SetExpr::Query(query) => cte_body_is_unsupported(query),
        SetExpr::SetOperation { left, right, .. } => {
            Ok(set_expr_is_unsupported(left)? || set_expr_is_unsupported(right)?)
        }
        // Data-modifying bodies. Exhaustive on purpose: a new sqlparser variant must
        // fail to compile here.
        SetExpr::Insert(_) | SetExpr::Update(_) => {
            Err(crate::Error::ParseError("WITH: INSERT/UPDATE CTE body is not supported".into()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cte_table_body_is_a_read_not_refused() {
        // sqlparser 0.52 cannot parse `TABLE s` in a CTE body (its syntax error
        // is the only refusal today), so the guard arm is exercised on the node.
        let table = sqlparser::ast::Table { table_name: Some("s".into()), schema_name: None };
        let body = SetExpr::Table(Box::new(table));
        assert!(matches!(set_expr_is_unsupported(&body), Ok(false)));
    }
}
