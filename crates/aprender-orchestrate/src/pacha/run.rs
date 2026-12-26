//! Pacha Run Command - Interactive Chat
//!
//! Interactive chat entrypoint for the Pacha CLI.

// ============================================================================
// PACHA-CLI-013: Run Command (Interactive Chat)
// ============================================================================

/// Chat message structure
#[cfg(test)]
#[derive(Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[cfg(test)]
impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: "user".to_string(), content: content.into() }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: "assistant".to_string(), content: content.into() }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self { role: "system".to_string(), content: content.into() }
    }
}

/// Simple modelfile parser for run command
#[cfg(test)]
pub struct SimpleModelfile {
    pub system: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<usize>,
}

/// Parse a PARAMETER directive from a modelfile line.
#[cfg(test)]
fn parse_modelfile_parameter(value: &str, result: &mut SimpleModelfile) {
    let param_parts: Vec<&str> = value.splitn(2, char::is_whitespace).collect();
    if param_parts.len() == 2 {
        match param_parts[0].to_lowercase().as_str() {
            "temperature" => result.temperature = param_parts[1].parse().ok(),
            "max_tokens" | "num_predict" => result.max_tokens = param_parts[1].parse().ok(),
            _ => {}
        }
    }
}

/// Parse a simple modelfile format
#[cfg(test)]
pub fn parse_simple_modelfile(content: &str) -> anyhow::Result<SimpleModelfile> {
    let mut result = SimpleModelfile { system: None, temperature: None, max_tokens: None };

    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.splitn(2, char::is_whitespace).collect();
        if parts.len() < 2 {
            continue;
        }

        match parts[0].to_uppercase().as_str() {
            "SYSTEM" => {
                result.system = Some(parts[1].trim().trim_matches('"').to_string());
            }
            "PARAMETER" => {
                parse_modelfile_parameter(parts[1].trim(), &mut result);
            }
            _ => {}
        }
    }

    Ok(result)
}

/// Truncate context to fit within window size
#[cfg(test)]
pub fn truncate_context(messages: &mut Vec<ChatMessage>, max_tokens: usize, has_system: bool) {
    let start_idx = if has_system { 1 } else { 0 };

    while messages.len() > start_idx + 2 {
        let token_estimate: usize = messages.iter().map(|m| m.content.len() / 4).sum();
        if token_estimate <= max_tokens {
            break;
        }
        messages.remove(start_idx);
    }
}

/// Run interactive chat with a model
pub fn cmd_run(
    _model: &str,
    _system: Option<&str>,
    _modelfile: Option<&str>,
    _temperature: f32,
    _max_tokens: Option<usize>,
    _context: usize,
    _verbose: bool,
) -> anyhow::Result<()> {
    anyhow::bail!(
        "pacha run is not implemented: no inference engine is connected; use `apr run` instead"
    )
}
