//! Deploy command implementations
//!
//! This module contains all deployment-related CLI commands extracted from main.rs.

#![cfg(feature = "native")]

use crate::ansi_colors::Colorize;
use std::path::{Path, PathBuf};

/// Deploy subcommand
#[derive(Debug, Clone, clap::Subcommand)]
pub enum DeployCommand {
    /// Generate Docker deployment
    Docker {
        /// Model reference
        model: String,

        /// Output directory for Dockerfile
        #[arg(long, short = 'o', default_value = ".")]
        output: PathBuf,

        /// Base image
        #[arg(long, default_value = "rust:slim")]
        base_image: String,

        /// Expose port
        #[arg(long, default_value = "8080")]
        port: u16,

        /// Build multi-stage (smaller image); `--multi-stage=false` for a single stage
        #[arg(
            long,
            action = clap::ArgAction::Set,
            default_value_t = true,
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "true"
        )]
        multi_stage: bool,
    },

    /// Generate AWS Lambda deployment
    Lambda {
        /// Model reference
        model: String,

        /// Output directory for Lambda package
        #[arg(long, short = 'o', default_value = ".")]
        output: PathBuf,

        /// Memory size (MB)
        #[arg(long, default_value = "1024")]
        memory: u32,

        /// Timeout (seconds)
        #[arg(long, default_value = "30")]
        timeout: u32,

        /// Create SAM template
        #[arg(long)]
        sam: bool,
    },

    /// Generate Kubernetes deployment
    K8s {
        /// Model reference
        model: String,

        /// Output directory for manifests
        #[arg(long, short = 'o', default_value = ".")]
        output: PathBuf,

        /// Number of replicas
        #[arg(long, default_value = "1")]
        replicas: u32,

        /// Namespace
        #[arg(long, default_value = "default")]
        namespace: String,

        /// Create Helm chart
        #[arg(long)]
        helm: bool,

        /// Enable autoscaling
        #[arg(long)]
        hpa: bool,
    },

    /// Generate Fly.io deployment
    Fly {
        /// Model reference
        model: String,

        /// Output directory for fly.toml
        #[arg(long, short = 'o', default_value = ".")]
        output: PathBuf,

        /// App name
        #[arg(long)]
        app: Option<String>,

        /// Region
        #[arg(long, default_value = "iad")]
        region: String,
    },

    /// Generate Cloudflare Workers deployment
    Cloudflare {
        /// Model reference
        model: String,

        /// Output directory for wrangler.toml
        #[arg(long, short = 'o', default_value = ".")]
        output: PathBuf,

        /// Worker name
        #[arg(long)]
        name: Option<String>,
    },
}

/// Main deploy command dispatcher
pub fn cmd_deploy(command: DeployCommand) -> anyhow::Result<()> {
    match command {
        DeployCommand::Docker { model, output, base_image, port, multi_stage } => {
            cmd_deploy_docker(&model, &output, &base_image, port, multi_stage)?;
        }
        DeployCommand::Lambda { model, output, memory, timeout, sam } => {
            cmd_deploy_lambda(&model, &output, memory, timeout, sam)?;
        }
        DeployCommand::K8s { model, output, replicas, namespace, helm, hpa } => {
            cmd_deploy_k8s(&model, &output, replicas, &namespace, helm, hpa)?;
        }
        DeployCommand::Fly { model, output, app, region } => {
            cmd_deploy_fly(&model, &output, app.as_deref(), &region)?;
        }
        DeployCommand::Cloudflare { model, output, name } => {
            cmd_deploy_cloudflare(&model, &output, name.as_deref())?;
        }
    }
    Ok(())
}

/// The Dockerfile text for a container that serves `model` with `apr serve run`.
///
/// `aprender` is pinned to this crate's version (one version for the whole workspace), so the
/// installed `apr` has the verbs written here. The multi-stage builder is Debian bookworm: a binary linked
/// against its glibc also starts on newer bases such as the default `rust:slim`.
/// `curl` is for the health check and `ca-certificates` for the model download; slim images
/// have neither or only one of them.
fn dockerfile(
    model: &str,
    base_image: &str,
    port: u16,
    multi_stage: bool,
) -> serde_json::Result<String> {
    let version = env!("CARGO_PKG_VERSION");
    let port_arg = port.to_string();
    let cmd = serde_json::to_string(&[
        "apr", "serve", "run", model, "--host", "0.0.0.0", "--port", &port_arg,
    ])?;
    let packages = r"RUN apt-get update \
  && apt-get install -y --no-install-recommends ca-certificates curl \
  && rm -rf /var/lib/apt/lists/*";
    let install = format!("RUN cargo install aprender --version {version} --locked");
    let stages = if multi_stage {
        format!(
            "# Build stage\nFROM rust:1-bookworm AS builder\n{install}\n\n\
             # Runtime stage\nFROM {base_image}\nWORKDIR /app\n\n{packages}\n\n\
             COPY --from=builder /usr/local/cargo/bin/apr /usr/local/bin/"
        )
    } else {
        format!("FROM {base_image}\nWORKDIR /app\n\n{packages}\n\n{install}")
    };
    Ok(format!(
        r#"# Dockerfile for serving a model with `apr serve run`
# Generated by batuta deploy docker

{stages}

EXPOSE {port}

# The model is downloaded on the first start, which the start period allows for.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10m \
  CMD sh -c 'code=$(curl -s -o /dev/null -w "%{{http_code}}" -H "Authorization: Bearer $APR_API_KEY" http://localhost:{port}/health); [ "$code" = 200 ] || {{ [ -n "$APR_API_KEY_HASH" ] && [ -z "$APR_API_KEY" ] && [ "$code" = 401 ]; }}' || exit 1

# To require a key from clients: docker run -e APR_API_KEY=... (or -e APR_API_KEY_HASH=<sha256>).
# When only APR_API_KEY_HASH is set, /health returns 401, which the check treats as alive.
CMD {cmd}
"#
    ))
}

fn cmd_deploy_docker(
    model: &str,
    output: &Path,
    base_image: &str,
    port: u16,
    multi_stage: bool,
) -> anyhow::Result<()> {
    println!("{}", "🐳 Generating Docker Deployment".bright_cyan().bold());
    println!();
    println!("{} Model: {}", "•".bright_blue(), model.cyan());
    println!("{} Output: {}", "•".bright_blue(), output.display());
    println!("{} Base image: {}", "•".bright_blue(), base_image.cyan());
    println!("{} Port: {}", "•".bright_blue(), port);
    println!(
        "{} Multi-stage: {}",
        "•".bright_blue(),
        if multi_stage { "yes".green() } else { "no".dimmed() }
    );
    println!();

    // Generate Dockerfile
    let dockerfile = dockerfile(model, base_image, port, multi_stage)?;

    let dockerfile_path = output.join("Dockerfile");
    std::fs::write(&dockerfile_path, dockerfile)?;

    println!("{} Generated: {}", "✓".bright_green(), dockerfile_path.display());
    println!();
    println!("{}", "Build and run:".bright_yellow());
    println!("  docker build -t my-model-server .");
    println!("  docker run -p {}:{} my-model-server", port, port);

    Ok(())
}

fn cmd_deploy_lambda(
    model: &str,
    output: &Path,
    memory: u32,
    timeout: u32,
    sam: bool,
) -> anyhow::Result<()> {
    println!("{}", "λ Generating Lambda Deployment".bright_cyan().bold());
    println!();
    println!("{} Model: {}", "•".bright_blue(), model.cyan());
    println!("{} Output: {}", "•".bright_blue(), output.display());
    println!("{} Memory: {} MB", "•".bright_blue(), memory);
    println!("{} Timeout: {} seconds", "•".bright_blue(), timeout);
    println!(
        "{} SAM template: {}",
        "•".bright_blue(),
        if sam { "yes".green() } else { "no".dimmed() }
    );
    println!();

    if sam {
        let template = format!(
            r#"AWSTemplateFormatVersion: '2010-09-09'
Transform: AWS::Serverless-2016-10-31
Description: Realizar model serving Lambda
# Generated by batuta deploy lambda

Globals:
  Function:
    Timeout: {timeout}
    MemorySize: {memory}
    Runtime: provided.al2
    Architectures:
      - arm64

Resources:
  ModelFunction:
    Type: AWS::Serverless::Function
    Properties:
      Handler: bootstrap
      CodeUri: .
      Description: Realizar model inference
      Events:
        Inference:
          Type: Api
          Properties:
            Path: /v1/chat/completions
            Method: post
        Health:
          Type: Api
          Properties:
            Path: /health
            Method: get
      Environment:
        Variables:
          MODEL_REF: "{model}"

Outputs:
  ApiEndpoint:
    Description: API Gateway endpoint URL
    Value: !Sub "https://${{ServerlessRestApi}}.execute-api.${{AWS::Region}}.amazonaws.com/Prod/"
"#
        );

        let template_path = output.join("template.yaml");
        std::fs::write(&template_path, template)?;
        println!("{} Generated: {}", "✓".bright_green(), template_path.display());
    }

    println!();
    println!("{}", "Build for Lambda:".bright_yellow());
    println!("  cargo lambda build --release --arm64");
    if sam {
        println!();
        println!("{}", "Deploy with SAM:".bright_yellow());
        println!("  sam deploy --guided");
    }

    Ok(())
}

fn cmd_deploy_k8s(
    model: &str,
    output: &Path,
    replicas: u32,
    namespace: &str,
    _helm: bool,
    hpa: bool,
) -> anyhow::Result<()> {
    println!("{}", "☸ Generating Kubernetes Deployment".bright_cyan().bold());
    println!();
    println!("{} Model: {}", "•".bright_blue(), model.cyan());
    println!("{} Output: {}", "•".bright_blue(), output.display());
    println!("{} Replicas: {}", "•".bright_blue(), replicas);
    println!("{} Namespace: {}", "•".bright_blue(), namespace.cyan());
    println!(
        "{} HPA: {}",
        "•".bright_blue(),
        if hpa { "enabled".green() } else { "disabled".dimmed() }
    );
    println!();

    let deployment = format!(
        r#"apiVersion: apps/v1
kind: Deployment
metadata:
  name: realizar-model-server
  namespace: {namespace}
spec:
  replicas: {replicas}
  selector:
    matchLabels:
      app: realizar-model-server
  template:
    metadata:
      labels:
        app: realizar-model-server
    spec:
      containers:
      - name: realizar
        image: realizar:latest
        ports:
        - containerPort: 8080
        env:
        - name: MODEL_REF
          value: "{model}"
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "4Gi"
            cpu: "2"
        livenessProbe:
          httpGet:
            path: /health
            port: 8080
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8080
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: realizar-model-server
  namespace: {namespace}
spec:
  selector:
    app: realizar-model-server
  ports:
  - port: 80
    targetPort: 8080
  type: ClusterIP
"#
    );

    let deployment_path = output.join("deployment.yaml");
    std::fs::write(&deployment_path, deployment)?;
    println!("{} Generated: {}", "✓".bright_green(), deployment_path.display());

    if hpa {
        let hpa_manifest = format!(
            r"apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: realizar-model-server-hpa
  namespace: {namespace}
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: realizar-model-server
  minReplicas: {replicas}
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
"
        );
        let hpa_path = output.join("hpa.yaml");
        std::fs::write(&hpa_path, hpa_manifest)?;
        println!("{} Generated: {}", "✓".bright_green(), hpa_path.display());
    }

    println!();
    println!("{}", "Deploy:".bright_yellow());
    println!("  kubectl apply -f {}", deployment_path.display());
    if hpa {
        println!("  kubectl apply -f {}", output.join("hpa.yaml").display());
    }

    Ok(())
}

fn cmd_deploy_fly(
    model: &str,
    output: &Path,
    app: Option<&str>,
    region: &str,
) -> anyhow::Result<()> {
    println!("{}", "✈️ Generating Fly.io Deployment".bright_cyan().bold());
    println!();
    println!("{} Model: {}", "•".bright_blue(), model.cyan());
    println!("{} Output: {}", "•".bright_blue(), output.display());
    println!("{} App: {}", "•".bright_blue(), app.unwrap_or("auto-generated").cyan());
    println!("{} Region: {}", "•".bright_blue(), region.cyan());
    println!();

    let app_name = app.unwrap_or("realizar-model-server");
    let fly_toml = format!(
        r#"# fly.toml - Fly.io configuration
# Generated by batuta deploy fly

app = "{app_name}"
primary_region = "{region}"

[env]
  MODEL_REF = "{model}"

[http_service]
  internal_port = 8080
  force_https = true
  auto_stop_machines = true
  auto_start_machines = true
  min_machines_running = 0

[[services]]
  internal_port = 8080
  protocol = "tcp"

  [[services.ports]]
    handlers = ["http"]
    port = 80

  [[services.ports]]
    handlers = ["tls", "http"]
    port = 443

  [[services.tcp_checks]]
    grace_period = "30s"
    interval = "15s"
    restart_limit = 0
    timeout = "2s"

  [[services.http_checks]]
    grace_period = "30s"
    interval = "10s"
    method = "get"
    path = "/health"
    protocol = "http"
    timeout = "2s"
"#
    );

    let fly_path = output.join("fly.toml");
    std::fs::write(&fly_path, fly_toml)?;
    println!("{} Generated: {}", "✓".bright_green(), fly_path.display());

    println!();
    println!("{}", "Deploy:".bright_yellow());
    println!("  fly launch");
    println!("  fly deploy");

    Ok(())
}

fn cmd_deploy_cloudflare(model: &str, output: &Path, name: Option<&str>) -> anyhow::Result<()> {
    println!("{}", "☁️ Generating Cloudflare Workers Deployment".bright_cyan().bold());
    println!();
    println!("{} Model: {}", "•".bright_blue(), model.cyan());
    println!("{} Output: {}", "•".bright_blue(), output.display());
    println!("{} Worker name: {}", "•".bright_blue(), name.unwrap_or("realizar-worker").cyan());
    println!();

    let worker_name = name.unwrap_or("realizar-worker");
    let wrangler_toml = format!(
        r#"# wrangler.toml - Cloudflare Workers configuration
# Generated by batuta deploy cloudflare

name = "{worker_name}"
main = "src/index.js"
compatibility_date = "2024-01-01"

[vars]
MODEL_REF = "{model}"

# Note: Cloudflare Workers have limited compute resources
# Consider using Cloudflare Pages with Functions for larger models
# or Cloudflare Workers with Durable Objects for persistent state
"#
    );

    let wrangler_path = output.join("wrangler.toml");
    std::fs::write(&wrangler_path, wrangler_toml)?;
    println!("{} Generated: {}", "✓".bright_green(), wrangler_path.display());

    println!();
    println!("{}", "Note:".bright_yellow());
    println!("  Cloudflare Workers have limited compute resources.");
    println!("  For ML inference, consider using:");
    println!("  - Cloudflare Workers AI (built-in LLM support)");
    println!("  - Edge proxy to Realizar server");
    println!();
    println!("{}", "Deploy:".bright_yellow());
    println!("  wrangler deploy");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        command: DeployCommand,
    }

    fn multi_stage(args: &[&str]) -> bool {
        let argv = ["deploy", "docker"].iter().chain(args).copied();
        match Cli::try_parse_from(argv).expect("parses").command {
            DeployCommand::Docker { multi_stage, .. } => multi_stage,
            other => panic!("expected docker, got {other:?}"),
        }
    }

    #[test]
    fn multi_stage_is_the_default_and_can_be_turned_off() {
        assert!(multi_stage(&["org/repo"]));
        assert!(multi_stage(&["--multi-stage", "org/repo"]));
        assert!(!multi_stage(&["--multi-stage=false", "org/repo"]));
    }

    #[test]
    fn both_kinds_install_apr_and_serve_the_model() {
        for multi in [true, false] {
            let text = dockerfile("org/repo", "rust:slim", 9000, multi).expect("text");
            let install =
                format!("cargo install aprender --version {} --locked", env!("CARGO_PKG_VERSION"));
            assert!(text.contains(&install), "{text}");
            assert!(
                text.contains(
                    r#"CMD ["apr","serve","run","org/repo","--host","0.0.0.0","--port","9000"]"#
                ),
                "{text}"
            );
            assert!(text.contains("EXPOSE 9000\n"), "{text}");
            // With a key set, /health answers 401 without it; when only APR_API_KEY_HASH is set, 401 counts as alive.
            assert!(
                text.contains(
                    r#"-H "Authorization: Bearer $APR_API_KEY" http://localhost:9000/health"#
                ),
                "{text}"
            );
            assert!(
                text.contains(
                    r#"[ -n "$APR_API_KEY_HASH" ] && [ -z "$APR_API_KEY" ] && [ "$code" = 401 ]"#
                ),
                "{text}"
            );
            assert!(text.contains("ca-certificates curl"), "{text}");
            assert!(text.contains("FROM rust:slim\n"), "{text}");
            assert_eq!(text.contains(" AS builder\n"), multi, "{text}");
            assert_eq!(text.contains("COPY --from=builder"), multi, "{text}");
            assert!(!text.to_lowercase().contains("realizar"), "{text}");
        }
    }

    #[test]
    fn a_model_with_quotes_stays_one_argument() {
        let text = dockerfile(r#"a"b"#, "rust:slim", 1, true).expect("text");
        let line = text.lines().rev().find_map(|l| l.strip_prefix("CMD ")).expect("CMD line");
        let argv: Vec<String> = serde_json::from_str(line).expect("JSON");
        assert_eq!(argv[3], r#"a"b"#);
    }

    #[test]
    fn the_command_writes_the_dockerfile() {
        let dir = tempfile::tempdir().expect("tempdir");
        cmd_deploy(DeployCommand::Docker {
            model: "org/repo".into(),
            output: dir.path().into(),
            base_image: "rust:slim".into(),
            port: 8080,
            multi_stage: true,
        })
        .expect("writes");
        let text = std::fs::read_to_string(dir.path().join("Dockerfile")).expect("read");
        assert_eq!(text, dockerfile("org/repo", "rust:slim", 8080, true).expect("text"));
    }
}
