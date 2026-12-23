use crate::error::CliError;
use std::path::Path;
#[cfg(feature = "browser")]
pub(crate) fn run(
    url: &str,
    list_path: &Path,
    chrome: Option<&Path>,
    json: bool,
) -> Result<(), CliError> {
    let raw = std::fs::read_to_string(list_path)
        .map_err(|e| CliError::InvalidInput(format!("{}: {e}", list_path.display())))?;
    let list = apr_test::web_list::List::parse(&raw).map_err(CliError::InvalidInput)?;
    let ch = chrome.map(Path::to_string_lossy);
    let rep =
        apr_test::web_list::run(url, &list, ch.as_deref()).map_err(CliError::ValidationFailed)?;
    if json {
        println!(
            "{}",
            serde_json::to_string(&rep).map_err(|e| CliError::Aprender(e.to_string()))?
        );
    } else {
        println!("{rep}");
    }
    if rep.passed {
        Ok(())
    } else {
        Err(CliError::ValidationFailed("web check failed".into()))
    }
}
#[cfg(not(feature = "browser"))]
pub(crate) fn run(_: &str, _: &Path, _: Option<&Path>, _: bool) -> Result<(), CliError> {
    Err(CliError::FeatureDisabled(
        "apr test web requires building with --features browser".into(),
    ))
}
