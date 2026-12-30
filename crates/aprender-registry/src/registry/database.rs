//! `SQLite` database for registry metadata.

use crate::data::{Dataset, DatasetVersion};
use crate::error::{PachaError, Result};
use crate::experiment::{ExperimentRun, RunId};
use crate::model::{Model, ModelId, ModelStage, ModelVersion};
use crate::recipe::{RecipeReference, RecipeVersion, TrainingRecipe};
use crate::storage::ContentAddress;
use rusqlite::{params, Connection, OpenFlags, Transaction, TransactionBehavior};
use std::path::Path;

/// The registry schema. Every statement is `IF NOT EXISTS`, so it also completes a partial schema.
const SCHEMA_DDL: &str = r"
-- Models
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    content_size INTEGER NOT NULL,
    card_json TEXT NOT NULL,
    stage TEXT DEFAULT 'development',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(name, version)
);

CREATE INDEX IF NOT EXISTS idx_models_name ON models(name);
CREATE INDEX IF NOT EXISTS idx_models_stage ON models(stage);

-- Datasets
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    content_size INTEGER NOT NULL,
    datasheet_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(name, version)
);

CREATE INDEX IF NOT EXISTS idx_datasets_name ON datasets(name);

-- Recipes
CREATE TABLE IF NOT EXISTS recipes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    recipe_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(name, version)
);

CREATE INDEX IF NOT EXISTS idx_recipes_name ON recipes(name);

-- Experiment Runs
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    recipe_name TEXT,
    recipe_version TEXT,
    hyperparameters_json TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    run_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_recipe ON runs(recipe_name, recipe_version);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);

-- Lineage edges
CREATE TABLE IF NOT EXISTS lineage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_id TEXT NOT NULL,
    to_id TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    metadata_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_lineage_from ON lineage(from_id);
CREATE INDEX IF NOT EXISTS idx_lineage_to ON lineage(to_id);
";

/// How many tables and indexes [`SCHEMA_DDL`] creates. A test derives the same number from the DDL.
const SCHEMA_OBJECTS: i64 = 13;

/// Counts the objects of [`SCHEMA_DDL`] that exist. The type is part of the match, so a view or an
/// index that took a table's name still reaches the DDL and gets SQLite's own answer.
const SCHEMA_PRESENT: &str = r"
SELECT COUNT(*) FROM sqlite_master
WHERE (type = 'table' AND name IN ('models', 'datasets', 'recipes', 'runs', 'lineage'))
   OR (type = 'index' AND name IN (
        'idx_models_name', 'idx_models_stage', 'idx_datasets_name', 'idx_recipes_name',
        'idx_runs_recipe', 'idx_runs_status', 'idx_lineage_from', 'idx_lineage_to'))
";

/// `SQLite` database for registry metadata.
pub struct RegistryDb {
    conn: Connection,
}

impl RegistryDb {
    /// Open or create a database at the given path.
    ///
    /// Sets a 5-second busy timeout, enables SQLite WAL mode on writable
    /// file-backed databases, and ensures the registry schema exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the database cannot be opened or WAL mode is
    /// refused on a writable file-backed database.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let conn = Connection::open(path_ref)?;
        let db = Self { conn };
        db.enable_wal(path_ref)?;
        db.conn.busy_timeout(std::time::Duration::from_secs(5))?;
        db.init_schema()?;
        Ok(db)
    }

    /// Open an existing database strictly read-only without modifying its
    /// journal mode or schema.
    ///
    /// Safe for inspecting pre-WAL `VACUUM INTO` snapshots (including inside
    /// read-only `0555` directories) without mutating the file header or
    /// creating `-wal`/`-shm` sidecars.
    ///
    /// # Errors
    ///
    /// Returns an error if the database does not exist or cannot be opened
    /// read-only.
    pub fn open_read_only<P: AsRef<Path>>(path: P) -> Result<Self> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        Ok(Self { conn })
    }

    /// Validate that `PRAGMA journal_mode = WAL` actually took effect.
    fn validate_wal_mode(mode: &str) -> Result<()> {
        if mode.eq_ignore_ascii_case("wal") {
            Ok(())
        } else {
            Err(PachaError::Validation(format!(
                "SQLite refused WAL journal mode (effective mode: {mode})"
            )))
        }
    }

    /// Return true if a SQLite error is a transient busy/locked contention error.
    fn is_busy_err(err: &rusqlite::Error) -> bool {
        matches!(
            err,
            rusqlite::Error::SqliteFailure(e, _)
                if matches!(
                    e.code,
                    rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
                )
        )
    }

    /// Return true when the connection is already in WAL journal mode.
    fn is_wal_mode(&self) -> std::result::Result<bool, rusqlite::Error> {
        let mode: String = self.conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
        Ok(mode.eq_ignore_ascii_case("wal"))
    }

    /// Handle a transient busy/locked error during `PRAGMA journal_mode = WAL`.
    /// Always checks `is_wal_mode()` (even on the final attempt) so a racing opener
    /// that completed WAL migration succeeds; treats transient busy from `is_wal_mode()`
    /// as retryable while budget remains.
    fn handle_wal_busy(&self, orig_err: rusqlite::Error, can_retry: bool) -> Result<bool> {
        match self.is_wal_mode() {
            Ok(true) => Ok(true),
            Ok(false) if can_retry => Ok(false),
            Err(ref e) if can_retry && Self::is_busy_err(e) => Ok(false),
            Ok(false) => Err(orig_err.into()),
            Err(e) => Err(e.into()),
        }
    }

    /// Execute one attempt of `PRAGMA journal_mode = WAL`.
    /// Returns `Ok(true)` when WAL is active (or file is read-only), `Ok(false)` to retry.
    fn try_enable_wal_once(&self, can_retry: bool) -> Result<bool> {
        match self.conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get::<_, String>(0)) {
            Ok(new_mode) => Self::validate_wal_mode(&new_mode).map(|()| true),
            Err(rusqlite::Error::SqliteFailure(err, _))
                if err.code == rusqlite::ErrorCode::ReadOnly =>
            {
                Ok(true)
            }
            Err(err) if Self::is_busy_err(&err) => self.handle_wal_busy(err, can_retry),
            Err(err) => Err(err.into()),
        }
    }

    /// Enable SQLite write-ahead logging (WAL) within a 5-second wall-clock budget.
    fn enable_wal(&self, path: &Path) -> Result<()> {
        self.enable_wal_with_budget(path, std::time::Duration::from_secs(5))
    }

    /// Enable SQLite write-ahead logging (WAL) so point-in-time `VACUUM INTO`
    /// snapshots and concurrent writers never block each other.
    ///
    /// Checks the current journal mode first (read-only) so reopening an
    /// already-WAL database takes no write lock. On concurrent first-open
    /// races (`DatabaseBusy`/`DatabaseLocked`), retries with a short per-step
    /// SQLite busy timeout bounded by a single wall-clock `budget` (no timeout
    /// amplification). Read-only pre-WAL files (such as `0444` snapshots)
    /// cannot update the database header and are left readable in their
    /// existing journal mode.
    fn enable_wal_with_budget(&self, path: &Path, budget: std::time::Duration) -> Result<()> {
        if path.as_os_str().is_empty() {
            return Ok(());
        }

        let step_timeout = budget.min(std::time::Duration::from_millis(50));
        self.conn.busy_timeout(step_timeout)?;
        let deadline = std::time::Instant::now() + budget;

        match self.conn.query_row("PRAGMA journal_mode", [], |row| row.get::<_, String>(0)) {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") || mode.eq_ignore_ascii_case("memory") => {
                return Ok(());
            }
            Ok(_) => {}
            Err(err) if Self::is_busy_err(&err) => {}
            Err(err) => return Err(err.into()),
        }

        loop {
            let can_retry = std::time::Instant::now() < deadline;
            if self.try_enable_wal_once(can_retry)? {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// HELIX-IDEA-007 — atomic point-in-time snapshot via SQLite
    /// `VACUUM INTO 'path'`. The target path MUST NOT already exist;
    /// SQLite refuses to overwrite, and we surface that refusal as
    /// `PachaError::Database` rather than silently truncating.
    ///
    /// Concurrent writers continue against the source DB; their changes
    /// are not visible in the snapshot. Reads block briefly only while
    /// VACUUM INTO copies pages.
    ///
    /// Contract: `contracts/apr-registry-snapshot-v1.yaml`
    /// (FALSIFY-SNAPSHOT-001..003).
    ///
    /// # Errors
    ///
    /// Returns an error if the SQL fails — most commonly when `target`
    /// already exists.
    pub fn vacuum_into<P: AsRef<Path>>(&self, target: P) -> Result<()> {
        // SQLite parameter binding can't be used with VACUUM INTO; the
        // path is a quoted string literal in the SQL grammar. Construct
        // the statement defensively by escaping single quotes.
        let raw = target.as_ref().to_str().ok_or_else(|| {
            PachaError::Validation("snapshot path is not valid UTF-8".to_string())
        })?;
        let escaped = raw.replace('\'', "''");
        let sql = format!("VACUUM INTO '{escaped}'");
        self.conn.execute_batch(&sql)?;
        Ok(())
    }

    /// Initialize the database schema.
    ///
    /// An already-WAL registry that already has every object is left alone:
    /// opening it only reads, so it takes no write lock (pre-WAL writable DBs
    /// take a one-time write lock in [`Self::enable_wal`] to migrate to WAL;
    /// use [`Self::open_read_only`] to inspect snapshots without mutating them).
    /// Otherwise the whole DDL runs in ONE transaction. As 13 auto-commit
    /// statements it cost 13 journal cycles (52 `fdatasync` calls, about 4 s on
    /// a slow disk), and a crash part way through left a half-made schema on disk.
    fn init_schema(&self) -> Result<()> {
        if self.schema_is_complete()? {
            return Ok(());
        }
        // IMMEDIATE: a second process opening the same new file waits on the busy timeout for the
        // first one, then finds every object there and changes nothing.
        let tx = Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)?;
        tx.execute_batch(SCHEMA_DDL)?;
        tx.commit()?;
        Ok(())
    }

    /// Whether every table and index of [`SCHEMA_DDL`] exists, each with the expected type.
    fn schema_is_complete(&self) -> Result<bool> {
        let present: i64 = self.conn.query_row(SCHEMA_PRESENT, [], |row| row.get(0))?;
        Ok(present == SCHEMA_OBJECTS)
    }

    // ==================== Models ====================

    /// Insert a model into the database.
    pub fn insert_model(&self, model: &Model) -> Result<()> {
        let card_json = serde_json::to_string(&model.card)?;
        self.conn.execute(
            r"INSERT INTO models (id, name, version, content_hash, content_size, card_json, stage, created_at, updated_at)
              VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                model.id.to_string(),
                model.name,
                model.version.to_string(),
                model.content_address.hash_hex(),
                i64::try_from(model.content_address.size()).unwrap_or(i64::MAX),
                card_json,
                model.stage.to_string(),
                model.created_at.to_rfc3339(),
                model.updated_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Check if a model exists.
    pub fn model_exists(&self, name: &str, version: &ModelVersion) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM models WHERE name = ?1 AND version = ?2",
            params![name, version.to_string()],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    /// Get a model by name and version.
    pub fn get_model(&self, name: &str, version: &ModelVersion) -> Result<Model> {
        let row = self.conn.query_row(
            r"SELECT id, name, version, content_hash, content_size, card_json, stage, created_at, updated_at
              FROM models WHERE name = ?1 AND version = ?2",
            params![name, version.to_string()],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, String>(6)?,
                    row.get::<_, String>(7)?,
                    row.get::<_, String>(8)?,
                ))
            },
        ).map_err(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => PachaError::NotFound {
                kind: "model".to_string(),
                name: name.to_string(),
                version: version.to_string(),
            },
            e => PachaError::Database(e),
        })?;

        Self::row_to_model(row)
    }

    /// Get a model by ID.
    pub fn get_model_by_id(&self, id: &ModelId) -> Result<Model> {
        let row = self.conn.query_row(
            r"SELECT id, name, version, content_hash, content_size, card_json, stage, created_at, updated_at
              FROM models WHERE id = ?1",
            params![id.to_string()],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                    row.get::<_, String>(6)?,
                    row.get::<_, String>(7)?,
                    row.get::<_, String>(8)?,
                ))
            },
        ).map_err(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => PachaError::NotFound {
                kind: "model".to_string(),
                name: id.to_string(),
                version: "n/a".to_string(),
            },
            e => PachaError::Database(e),
        })?;

        Self::row_to_model(row)
    }

    fn row_to_model(
        row: (String, String, String, String, i64, String, String, String, String),
    ) -> Result<Model> {
        let (
            id_str,
            name,
            version_str,
            hash_hex,
            size,
            card_json,
            stage_str,
            created_str,
            updated_str,
        ) = row;

        // Parse hash from hex
        let hash_bytes = hex_decode(&hash_hex)?;
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&hash_bytes);

        // Safe conversion: size from DB should always be non-negative
        let size_u64 = u64::try_from(size).unwrap_or(0);

        Ok(Model {
            id: id_str
                .parse()
                .map_err(|_| PachaError::Validation("invalid model id".to_string()))?,
            name,
            version: version_str.parse()?,
            content_address: ContentAddress::new(hash, size_u64, crate::storage::Compression::None),
            card: serde_json::from_str(&card_json)?,
            stage: stage_str.parse()?,
            created_at: chrono::DateTime::parse_from_rfc3339(&created_str)
                .map_err(|_| PachaError::Validation("invalid timestamp".to_string()))?
                .with_timezone(&chrono::Utc),
            updated_at: chrono::DateTime::parse_from_rfc3339(&updated_str)
                .map_err(|_| PachaError::Validation("invalid timestamp".to_string()))?
                .with_timezone(&chrono::Utc),
        })
    }

    /// List all versions of a model.
    pub fn list_model_versions(&self, name: &str) -> Result<Vec<ModelVersion>> {
        let mut stmt =
            self.conn.prepare("SELECT version FROM models WHERE name = ?1 ORDER BY version")?;
        let rows = stmt.query_map(params![name], |row| row.get::<_, String>(0))?;

        let mut versions = Vec::new();
        for row in rows {
            let version_str = row?;
            versions.push(version_str.parse()?);
        }
        Ok(versions)
    }

    /// List all model names.
    pub fn list_model_names(&self) -> Result<Vec<String>> {
        contract_pre_ols_fit!();
        let mut stmt = self.conn.prepare("SELECT DISTINCT name FROM models ORDER BY name")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;

        let mut names = Vec::new();
        for row in rows {
            names.push(row?);
        }
        Ok(names)
    }

    /// Update model stage.
    pub fn update_model_stage(&self, id: &ModelId, stage: ModelStage) -> Result<()> {
        let updated_at = chrono::Utc::now().to_rfc3339();
        self.conn.execute(
            "UPDATE models SET stage = ?1, updated_at = ?2 WHERE id = ?3",
            params![stage.to_string(), updated_at, id.to_string()],
        )?;
        Ok(())
    }

    /// Count models.
    pub fn count_models(&self) -> Result<usize> {
        let count: i64 =
            self.conn.query_row("SELECT COUNT(*) FROM models", [], |row| row.get(0))?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    // ==================== Datasets ====================

    /// Insert a dataset into the database.
    pub fn insert_dataset(&self, dataset: &Dataset) -> Result<()> {
        let datasheet_json = serde_json::to_string(&dataset.datasheet)?;
        self.conn.execute(
            r"INSERT INTO datasets (id, name, version, content_hash, content_size, datasheet_json, created_at)
              VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                dataset.id.to_string(),
                dataset.name,
                dataset.version.to_string(),
                dataset.content_address.hash_hex(),
                i64::try_from(dataset.content_address.size()).unwrap_or(i64::MAX),
                datasheet_json,
                dataset.created_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Check if a dataset exists.
    pub fn dataset_exists(&self, name: &str, version: &DatasetVersion) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM datasets WHERE name = ?1 AND version = ?2",
            params![name, version.to_string()],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    /// Get a dataset by name and version.
    pub fn get_dataset(&self, name: &str, version: &DatasetVersion) -> Result<Dataset> {
        let row = self
            .conn
            .query_row(
                r"SELECT id, name, version, content_hash, content_size, datasheet_json, created_at
              FROM datasets WHERE name = ?1 AND version = ?2",
                params![name, version.to_string()],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, i64>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, String>(6)?,
                    ))
                },
            )
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => PachaError::NotFound {
                    kind: "dataset".to_string(),
                    name: name.to_string(),
                    version: version.to_string(),
                },
                e => PachaError::Database(e),
            })?;

        let (id_str, name, version_str, hash_hex, size, datasheet_json, created_str) = row;

        let hash_bytes = hex_decode(&hash_hex)?;
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&hash_bytes);

        // Safe conversion: size from DB should always be non-negative
        let size_u64 = u64::try_from(size).unwrap_or(0);

        Ok(Dataset {
            id: id_str
                .parse()
                .map_err(|_| PachaError::Validation("invalid dataset id".to_string()))?,
            name,
            version: version_str.parse()?,
            content_address: ContentAddress::new(hash, size_u64, crate::storage::Compression::None),
            datasheet: serde_json::from_str(&datasheet_json)?,
            created_at: chrono::DateTime::parse_from_rfc3339(&created_str)
                .map_err(|_| PachaError::Validation("invalid timestamp".to_string()))?
                .with_timezone(&chrono::Utc),
        })
    }

    /// List all dataset names.
    pub fn list_dataset_names(&self) -> Result<Vec<String>> {
        contract_pre_name_resolution!();
        let mut stmt = self.conn.prepare("SELECT DISTINCT name FROM datasets ORDER BY name")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;

        let mut names = Vec::new();
        for row in rows {
            names.push(row?);
        }
        Ok(names)
    }

    /// List all versions of a dataset.
    pub fn list_dataset_versions(&self, name: &str) -> Result<Vec<DatasetVersion>> {
        let mut stmt =
            self.conn.prepare("SELECT version FROM datasets WHERE name = ?1 ORDER BY version")?;
        let rows = stmt.query_map(params![name], |row| row.get::<_, String>(0))?;

        let mut versions = Vec::new();
        for row in rows {
            let version_str = row?;
            versions.push(version_str.parse()?);
        }
        Ok(versions)
    }

    /// Count datasets.
    pub fn count_datasets(&self) -> Result<usize> {
        let count: i64 =
            self.conn.query_row("SELECT COUNT(*) FROM datasets", [], |row| row.get(0))?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    // ==================== Recipes ====================

    /// Insert a recipe into the database.
    pub fn insert_recipe(&self, recipe: &TrainingRecipe) -> Result<()> {
        let recipe_json = serde_json::to_string(recipe)?;
        self.conn.execute(
            r"INSERT INTO recipes (id, name, version, recipe_json, created_at)
              VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                recipe.id.to_string(),
                recipe.name,
                recipe.version.to_string(),
                recipe_json,
                recipe.created_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Check if a recipe exists.
    pub fn recipe_exists(&self, name: &str, version: &RecipeVersion) -> Result<bool> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM recipes WHERE name = ?1 AND version = ?2",
            params![name, version.to_string()],
            |row| row.get(0),
        )?;
        Ok(count > 0)
    }

    /// Get a recipe by name and version.
    pub fn get_recipe(&self, name: &str, version: &RecipeVersion) -> Result<TrainingRecipe> {
        let recipe_json: String = self
            .conn
            .query_row(
                "SELECT recipe_json FROM recipes WHERE name = ?1 AND version = ?2",
                params![name, version.to_string()],
                |row| row.get(0),
            )
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => PachaError::NotFound {
                    kind: "recipe".to_string(),
                    name: name.to_string(),
                    version: version.to_string(),
                },
                e => PachaError::Database(e),
            })?;

        Ok(serde_json::from_str(&recipe_json)?)
    }

    /// List all recipe names.
    pub fn list_recipe_names(&self) -> Result<Vec<String>> {
        contract_pre_expand_recipe!();
        let mut stmt = self.conn.prepare("SELECT DISTINCT name FROM recipes ORDER BY name")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;

        let mut names = Vec::new();
        for row in rows {
            names.push(row?);
        }
        Ok(names)
    }

    /// List all versions of a recipe.
    pub fn list_recipe_versions(&self, name: &str) -> Result<Vec<RecipeVersion>> {
        let mut stmt =
            self.conn.prepare("SELECT version FROM recipes WHERE name = ?1 ORDER BY version")?;
        let rows = stmt.query_map(params![name], |row| row.get::<_, String>(0))?;

        let mut versions = Vec::new();
        for row in rows {
            let version_str = row?;
            versions.push(version_str.parse()?);
        }
        Ok(versions)
    }

    /// Count recipes.
    pub fn count_recipes(&self) -> Result<usize> {
        let count: i64 =
            self.conn.query_row("SELECT COUNT(*) FROM recipes", [], |row| row.get(0))?;
        Ok(usize::try_from(count).unwrap_or(0))
    }

    // ==================== Experiment Runs ====================

    /// Insert an experiment run.
    pub fn insert_run(&self, run: &ExperimentRun) -> Result<()> {
        contract_pre_configuration!();
        let hyperparams_json = serde_json::to_string(&run.hyperparameters)?;
        let run_json = serde_json::to_string(run)?;
        let (recipe_name, recipe_version) = run
            .recipe
            .as_ref()
            .map_or((None, None), |r| (Some(r.name.clone()), Some(r.version.to_string())));

        self.conn.execute(
            r"INSERT INTO runs (id, recipe_name, recipe_version, hyperparameters_json, status, started_at, finished_at, run_json)
              VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                run.run_id.to_string(),
                recipe_name,
                recipe_version,
                hyperparams_json,
                run.status.to_string(),
                run.started_at.to_rfc3339(),
                run.finished_at.map(|t| t.to_rfc3339()),
                run_json,
            ],
        )?;
        Ok(())
    }

    /// Update an experiment run.
    pub fn update_run(&self, run: &ExperimentRun) -> Result<()> {
        let run_json = serde_json::to_string(run)?;
        self.conn.execute(
            r"UPDATE runs SET status = ?1, finished_at = ?2, run_json = ?3 WHERE id = ?4",
            params![
                run.status.to_string(),
                run.finished_at.map(|t| t.to_rfc3339()),
                run_json,
                run.run_id.to_string(),
            ],
        )?;
        Ok(())
    }

    /// Get an experiment run by ID.
    pub fn get_run(&self, run_id: &RunId) -> Result<ExperimentRun> {
        let run_json: String = self
            .conn
            .query_row(
                "SELECT run_json FROM runs WHERE id = ?1",
                params![run_id.to_string()],
                |row| row.get(0),
            )
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => PachaError::NotFound {
                    kind: "run".to_string(),
                    name: run_id.to_string(),
                    version: "n/a".to_string(),
                },
                e => PachaError::Database(e),
            })?;

        Ok(serde_json::from_str(&run_json)?)
    }

    /// List runs for a recipe.
    pub fn list_runs_for_recipe(&self, recipe_ref: &RecipeReference) -> Result<Vec<ExperimentRun>> {
        contract_pre_expand_recipe!(recipe_ref);
        let mut stmt = self.conn.prepare(
            "SELECT run_json FROM runs WHERE recipe_name = ?1 AND recipe_version = ?2 ORDER BY started_at DESC"
        )?;

        let rows = stmt
            .query_map(params![recipe_ref.name, recipe_ref.version.to_string()], |row| {
                row.get::<_, String>(0)
            })?;

        let mut runs = Vec::new();
        for row in rows {
            let run_json = row?;
            runs.push(serde_json::from_str(&run_json)?);
        }
        Ok(runs)
    }
}

/// Decode hex string to bytes.
fn hex_decode(s: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(s.len() / 2);
    let chars: Vec<char> = s.chars().collect();

    for chunk in chars.chunks(2) {
        if chunk.len() != 2 {
            return Err(PachaError::Validation("invalid hex string".to_string()));
        }
        let high = hex_char_to_nibble(chunk[0])?;
        let low = hex_char_to_nibble(chunk[1])?;
        bytes.push((high << 4) | low);
    }

    Ok(bytes)
}

fn hex_char_to_nibble(c: char) -> Result<u8> {
    match c {
        '0'..='9' => Ok(c as u8 - b'0'),
        'a'..='f' => Ok(c as u8 - b'a' + 10),
        'A'..='F' => Ok(c as u8 - b'A' + 10),
        _ => Err(PachaError::Validation(format!("invalid hex char: {c}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{DatasetId, Datasheet};
    use crate::model::ModelCard;
    use tempfile::TempDir;

    fn setup() -> (TempDir, RegistryDb) {
        let dir = TempDir::new().unwrap();
        let db = RegistryDb::open(dir.path().join("test.db")).unwrap();
        (dir, db)
    }

    #[test]
    fn test_db_open() {
        let (_dir, _db) = setup();
    }

    /// `(type, name, table, sql)` of every object in `conn`, SQLite's internal ones included.
    fn schema_of(conn: &Connection) -> Vec<(String, String, String, Option<String>)> {
        let mut stmt = conn
            .prepare("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name")
            .expect("prepare");
        let rows = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .expect("query");
        rows.map(|r| r.expect("row")).collect()
    }

    fn in_memory() -> RegistryDb {
        RegistryDb { conn: Connection::open_in_memory().expect("in-memory database") }
    }

    /// One transaction creates the schema the 13 auto-commit statements created.
    #[test]
    fn schema_in_one_transaction_equals_the_auto_commit_schema() {
        let old = Connection::open_in_memory().expect("in-memory database");
        old.execute_batch(SCHEMA_DDL).expect("auto-commit DDL");
        let new = in_memory();
        new.init_schema().expect("init_schema");
        assert!(new.conn.is_autocommit(), "the transaction was committed");
        assert_eq!(schema_of(&new.conn), schema_of(&old));
    }

    /// The completeness check names every object the DDL creates. A table added to the DDL alone
    /// would otherwise never reach a registry that already exists.
    #[test]
    fn schema_present_counts_every_object_the_ddl_creates() {
        let db = in_memory();
        assert!(!db.schema_is_complete().expect("empty database"));
        db.init_schema().expect("init_schema");
        let created = schema_of(&db.conn)
            .iter()
            .filter(|(_, name, _, _)| !name.starts_with("sqlite_"))
            .count();
        assert_eq!(i64::try_from(created).expect("fits"), SCHEMA_OBJECTS);
        assert!(db.schema_is_complete().expect("complete database"));
    }

    /// Opening a complete registry takes no write lock: it succeeds while another connection holds it.
    #[test]
    fn reopening_a_complete_registry_needs_no_write_lock() {
        let (dir, db) = setup();
        db.conn.execute_batch("BEGIN IMMEDIATE").expect("hold the write lock");
        let again = RegistryDb::open(dir.path().join("test.db")).expect("open under a write lock");
        assert_eq!(again.count_models().expect("readable"), 0);
    }

    /// A registry that lacks one object is completed on open, as before.
    #[test]
    fn a_missing_index_is_recreated_on_open() {
        let (dir, db) = setup();
        let whole = schema_of(&db.conn);
        db.conn.execute_batch("DROP INDEX idx_runs_status").expect("drop an index");
        assert!(!db.schema_is_complete().expect("partial database"));
        let again = RegistryDb::open(dir.path().join("test.db")).expect("reopen");
        assert_eq!(schema_of(&again.conn), whole);
    }

    #[test]
    fn test_hex_decode() {
        assert_eq!(hex_decode("00").unwrap(), vec![0]);
        assert_eq!(hex_decode("ff").unwrap(), vec![255]);
        assert_eq!(hex_decode("0123").unwrap(), vec![1, 35]);
        assert_eq!(hex_decode("deadbeef").unwrap(), vec![0xde, 0xad, 0xbe, 0xef]);
    }

    #[test]
    fn test_model_crud() {
        let (_dir, db) = setup();

        let model = Model {
            id: ModelId::new(),
            name: "test".to_string(),
            version: ModelVersion::new(1, 0, 0),
            content_address: ContentAddress::from_bytes(b"test"),
            card: ModelCard::new("Test model"),
            stage: ModelStage::Development,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        };

        db.insert_model(&model).unwrap();
        assert!(db.model_exists("test", &ModelVersion::new(1, 0, 0)).unwrap());

        let retrieved = db.get_model("test", &ModelVersion::new(1, 0, 0)).unwrap();
        assert_eq!(retrieved.id, model.id);
        assert_eq!(retrieved.name, model.name);
    }

    #[test]
    fn test_dataset_crud() {
        let (_dir, db) = setup();

        let dataset = Dataset {
            id: DatasetId::new(),
            name: "test-data".to_string(),
            version: DatasetVersion::new(1, 0, 0),
            content_address: ContentAddress::from_bytes(b"data"),
            datasheet: Datasheet::new("Test dataset"),
            created_at: chrono::Utc::now(),
        };

        db.insert_dataset(&dataset).unwrap();
        assert!(db.dataset_exists("test-data", &DatasetVersion::new(1, 0, 0)).unwrap());

        let retrieved = db.get_dataset("test-data", &DatasetVersion::new(1, 0, 0)).unwrap();
        assert_eq!(retrieved.id, dataset.id);
    }

    #[test]
    fn test_recipe_crud() {
        let (_dir, db) = setup();

        let recipe = TrainingRecipe::builder()
            .name("test-recipe")
            .version(RecipeVersion::new(1, 0, 0))
            .description("Test")
            .build();

        db.insert_recipe(&recipe).unwrap();
        assert!(db.recipe_exists("test-recipe", &RecipeVersion::new(1, 0, 0)).unwrap());

        let retrieved = db.get_recipe("test-recipe", &RecipeVersion::new(1, 0, 0)).unwrap();
        assert_eq!(retrieved.id, recipe.id);
    }

    fn make_test_model(name: &str) -> Model {
        Model {
            id: ModelId::new(),
            name: name.to_string(),
            version: ModelVersion::new(1, 0, 0),
            content_address: ContentAddress::from_bytes(name.as_bytes()),
            card: ModelCard::new(name),
            stage: ModelStage::Development,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        }
    }

    /// Opening a file-backed registry enables WAL mode so readers (`VACUUM INTO`)
    /// and concurrent writers do not mutually block.
    #[test]
    fn open_enables_wal_journal_mode() {
        let (_dir, db) = setup();
        let mode: String = db
            .conn
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .expect("query journal_mode");
        assert_eq!(mode.to_lowercase(), "wal");
    }

    /// `validate_wal_mode` accepts WAL (case-insensitively) and rejects silent
    /// fallbacks to non-WAL modes.
    #[test]
    fn validate_wal_mode_rejects_non_wal_fallback() {
        assert!(RegistryDb::validate_wal_mode("wal").is_ok());
        assert!(RegistryDb::validate_wal_mode("WAL").is_ok());
        assert!(RegistryDb::validate_wal_mode("delete").is_err());
        assert!(RegistryDb::validate_wal_mode("off").is_err());
    }

    /// `enable_wal_with_budget` must honor its wall-clock budget under an
    /// active `SHARED` lock on a pre-WAL database (no 20x busy_timeout
    /// amplification).
    #[test]
    fn enable_wal_respects_wall_clock_budget_under_shared_lock() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("prewal.db");

        {
            let setup_conn = Connection::open(&db_path).unwrap();
            let mode: String =
                setup_conn.query_row("PRAGMA journal_mode = DELETE", [], |r| r.get(0)).unwrap();
            assert_eq!(mode.to_lowercase(), "delete");
            setup_conn.execute_batch("CREATE TABLE seed (x INTEGER)").unwrap();
        }

        let reader = Connection::open(&db_path).unwrap();
        reader.execute_batch("BEGIN DEFERRED").unwrap();
        let _: i64 = reader.query_row("SELECT COUNT(*) FROM seed", [], |r| r.get(0)).unwrap();

        let opener = RegistryDb { conn: Connection::open(&db_path).unwrap() };
        let start = std::time::Instant::now();
        let res = opener.enable_wal_with_budget(&db_path, std::time::Duration::from_millis(150));
        let elapsed = start.elapsed();

        assert!(
            matches!(res, Err(PachaError::Database(_))),
            "expected DatabaseBusy error under active SHARED lock, got: {res:?}"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "enable_wal exceeded wall-clock budget (elapsed: {elapsed:?})"
        );
        reader.execute_batch("COMMIT").unwrap();
    }

    /// With `busy_timeout(0)` on both connections (no retry masking), an active
    /// `BEGIN EXCLUSIVE` write transaction does not block `vacuum_into` (fails
    /// in `DELETE` mode), and an active read snapshot does not block concurrent
    /// `insert_model`. Inspecting the snapshot via `open_read_only` does not
    /// mutate it to WAL.
    #[test]
    fn snapshot_and_concurrent_writers_do_not_block_each_other() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("registry.db");
        let writer = RegistryDb::open(&db_path).unwrap();
        let reader = RegistryDb::open(&db_path).unwrap();

        writer.conn.busy_timeout(std::time::Duration::ZERO).unwrap();
        reader.conn.busy_timeout(std::time::Duration::ZERO).unwrap();

        writer.insert_model(&make_test_model("committed-0")).unwrap();

        // Active BEGIN EXCLUSIVE write transaction holds EXCLUSIVE in DELETE mode
        // (blocking VACUUM INTO with SQLITE_BUSY), but only WAL_WRITE_LOCK in WAL
        // mode so VACUUM INTO must still succeed immediately with busy_timeout(0).
        writer.conn.execute_batch("BEGIN EXCLUSIVE").unwrap();
        writer.insert_model(&make_test_model("uncommitted-1")).unwrap();

        let snap_dir = TempDir::new().unwrap();
        let snap_path = snap_dir.path().join("snapshot.db");
        reader.vacuum_into(&snap_path).expect("VACUUM INTO must not block on an active WAL writer");

        assert!(snap_path.is_file(), "snapshot file must exist");
        let snap = RegistryDb::open_read_only(&snap_path).unwrap();
        assert_eq!(
            snap.count_models().unwrap(),
            1,
            "snapshot must capture committed state before uncommitted write"
        );
        let snap_mode: String =
            snap.conn.query_row("PRAGMA journal_mode", [], |row| row.get(0)).unwrap();
        assert_eq!(
            snap_mode.to_lowercase(),
            "delete",
            "open_read_only must not mutate a VACUUM INTO snapshot to WAL"
        );
        assert!(
            !snap_dir.path().join("snapshot.db-wal").exists()
                && !snap_dir.path().join("snapshot.db-shm").exists(),
            "open_read_only must leave VACUUM INTO snapshot self-contained without sidecars"
        );
        drop(snap);

        writer.conn.execute_batch("COMMIT").unwrap();

        // Active read snapshot must not block concurrent writers.
        reader.conn.execute_batch("BEGIN DEFERRED").unwrap();
        assert_eq!(reader.count_models().unwrap(), 2);
        writer
            .insert_model(&make_test_model("concurrent-2"))
            .expect("concurrent writer must not block on active WAL read snapshot");
        reader.conn.execute_batch("COMMIT").unwrap();
        assert_eq!(reader.count_models().unwrap(), 3);
    }

    /// Concurrent `RegistryDb::open` calls racing on a brand-new path and on a
    /// pre-WAL (`DELETE`-mode) database must all succeed and converge on WAL.
    #[test]
    fn concurrent_open_on_new_and_pre_wal_db_succeeds() {
        use std::sync::{Arc, Barrier};

        for pre_wal in [false, true] {
            let dir = TempDir::new().unwrap();
            let db_path = dir.path().join("concurrent.db");
            if pre_wal {
                let conn = Connection::open(&db_path).unwrap();
                let mode: String =
                    conn.query_row("PRAGMA journal_mode = DELETE", [], |r| r.get(0)).unwrap();
                assert_eq!(mode.to_lowercase(), "delete");
                conn.execute_batch("CREATE TABLE seed (x INTEGER)").unwrap();
            }

            let threads = 8;
            let barrier = Arc::new(Barrier::new(threads));
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    let p = db_path.clone();
                    let b = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        b.wait();
                        let db = RegistryDb::open(&p).expect("concurrent open must succeed");
                        let mode: String =
                            db.conn.query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
                        assert_eq!(mode.to_lowercase(), "wal");
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("thread must not panic");
            }
        }
    }

    /// Opening a read-only (`0444`) pre-WAL snapshot inside a read-only (`0555`)
    /// directory succeeds via both `open_read_only` (including under uid 0) and
    /// `open` without mutating the snapshot to WAL.
    #[cfg(unix)]
    #[test]
    fn opening_readonly_snapshot_succeeds() {
        use std::os::unix::fs::PermissionsExt;

        struct PermRestore {
            dir: std::path::PathBuf,
            file: std::path::PathBuf,
        }
        impl Drop for PermRestore {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(&self.dir, std::fs::Permissions::from_mode(0o755));
                let _ =
                    std::fs::set_permissions(&self.file, std::fs::Permissions::from_mode(0o644));
            }
        }

        let (_dir, db) = setup();
        db.insert_model(&make_test_model("snap-model")).unwrap();

        let snap_dir = TempDir::new().unwrap();
        let snap_path = snap_dir.path().join("readonly.db");
        db.vacuum_into(&snap_path).unwrap();

        let _guard = PermRestore { dir: snap_dir.path().to_path_buf(), file: snap_path.clone() };
        std::fs::set_permissions(&snap_path, std::fs::Permissions::from_mode(0o444)).unwrap();
        std::fs::set_permissions(snap_dir.path(), std::fs::Permissions::from_mode(0o555)).unwrap();

        // open_read_only works unconditionally (even as uid 0) and never mutates journal_mode.
        let ro = RegistryDb::open_read_only(&snap_path)
            .expect("open_read_only on 0444 snapshot in 0555 dir must succeed");
        assert_eq!(ro.count_models().unwrap(), 1);
        let ro_mode: String = ro.conn.query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
        assert_eq!(ro_mode.to_lowercase(), "delete");
        assert!(
            !snap_dir.path().join("readonly.db-wal").exists()
                && !snap_dir.path().join("readonly.db-shm").exists()
        );
        drop(ro);

        // open() also succeeds on 0444 in 0555 dir; when non-root, prove ReadOnly fallback fired.
        let is_non_root = std::fs::OpenOptions::new().write(true).open(&snap_path).is_err();
        let snap =
            RegistryDb::open(&snap_path).expect("opening a 0444 snapshot in 0555 dir must succeed");
        assert_eq!(snap.count_models().unwrap(), 1);
        if is_non_root {
            let mode: String =
                snap.conn.query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
            assert_eq!(
                mode.to_lowercase(),
                "delete",
                "non-root open on 0444 snapshot must hit ReadOnly fallback and stay in delete mode"
            );
        }
    }
}
