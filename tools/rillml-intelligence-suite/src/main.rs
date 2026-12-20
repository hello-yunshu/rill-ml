//! 1.10 intelligence research CLI: data generation, quality gates, online
//! experiments, analysis and preflight measurements.

mod conformance;
mod corrections;
mod env;
mod generate;
mod harness;
mod neural_policy;
mod policy;
mod protocol;
mod quality;
mod registry;
mod reliability;
mod rng;
mod research_analysis;
mod research_env;
mod research_harness;
mod research_pilot;
mod research_policy;
mod stats;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use serde_json::json;

use crate::env::Family;
use crate::protocol::Protocol;

#[derive(Parser)]
#[command(name = "rillml-intelligence-suite", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate a D01-D11 JSONL corpus for one split.
    Generate {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        split: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        trajectories: u64,
        #[arg(long)]
        steps: u64,
        #[arg(long, default_value_t = 5)]
        blocks: u64,
        #[arg(long, default_value_t = 200_000)]
        shard_steps: u64,
        #[arg(long, value_delimiter = ',')]
        families: Option<Vec<String>>,
    },
    /// Evaluate pre-registered data-quality gates.
    Quality {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        split: String,
        #[arg(long, default_value_t = 24)]
        max_trajectories: usize,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        strict: bool,
    },
    /// Verify the frozen corpus against in-process replay.
    VerifyStream {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        split: String,
        #[arg(long, default_value_t = 3)]
        sample: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run one candidate over one stage/split.
    Run {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        candidate: String,
        #[arg(long)]
        stage: String,
        #[arg(long, default_value = "train")]
        split: String,
        #[arg(long, value_delimiter = ',')]
        families: Option<Vec<String>>,
        #[arg(long)]
        trajectories: u64,
        #[arg(long)]
        steps: u64,
        #[arg(long, default_value_t = 5)]
        blocks: u64,
        #[arg(long, default_value_t = 1.0)]
        budget_fraction: f64,
        #[arg(long)]
        seed: u64,
        #[arg(long, default_value_t = 200_000)]
        pretrain_steps: u64,
        #[arg(long, default_value_t = 16)]
        hidden: usize,
        #[arg(long, default_value_t = 0.01)]
        learning_rate: f64,
        #[arg(long)]
        pretrain_cache: Option<PathBuf>,
        /// Write the final adapted model snapshot for evidence binding.
        #[arg(long)]
        dump_model: Option<PathBuf>,
        /// Write the versioned residual export consumed by the production runtime.
        #[arg(long)]
        export_model: Option<PathBuf>,
        /// Write a deterministic inference/update conformance trace for the runtime.
        #[arg(long)]
        dump_conformance: Option<PathBuf>,
        /// Restore policy weights from a dumped snapshot before the run.
        #[arg(long)]
        init_weights: Option<PathBuf>,
        /// Evaluate without any weight updates. Combine with --init-weights to
        /// freeze a checkpoint, or use alone for the random-init frozen control.
        #[arg(long)]
        freeze_weights: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare candidate runs against a pre-registered baseline.
    Analyze {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        runs: PathBuf,
        /// Optional separate baseline directory (e.g. the full-budget L1 sweep).
        #[arg(long)]
        baseline_runs: Option<PathBuf>,
        #[arg(long, default_value = "strong_simple")]
        baseline: String,
        /// Aggregate scope: primary (D01-D09), neural (D02/D03/D04/D06) or all.
        #[arg(long, default_value = "all")]
        scope: String,
        /// Optional stage filter; mixed stages/budgets are rejected.
        #[arg(long)]
        stage: Option<String>,
        #[arg(long)]
        out: PathBuf,
    },
    /// C9 lifecycle, feedback attacks, isolation and resource preflight.
    Reliability {
        #[arg(long)]
        protocol: PathBuf,
        /// Load the final versioned export instead of the registry reference.
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run C1-C8 correction evidence.
    Corrections {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Freeze a small checked-in fixture corpus.
    Fixture {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run one 1.11 research group (B0/B1/B2/B2R/F/M/FM/FMD) with per-trajectory
    /// temporal-state reset and research-only T0-T3 scenarios.
    ResearchRun {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        candidate: String,
        #[arg(long)]
        stage: String,
        #[arg(long)]
        split: String,
        #[arg(long, value_delimiter = ',')]
        families: Option<Vec<String>>,
        #[arg(long, value_delimiter = ',')]
        research_families: Option<Vec<String>>,
        #[arg(long)]
        trajectories: u64,
        #[arg(long)]
        steps: u64,
        #[arg(long, default_value_t = 5)]
        blocks: u64,
        #[arg(long, default_value_t = 1.0)]
        budget_fraction: f64,
        #[arg(long)]
        seed: u64,
        #[arg(long, default_value_t = 0.01)]
        learning_rate: f64,
        #[arg(long)]
        generator: Option<String>,
        #[arg(long)]
        freeze_weights: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Pre-freeze parameter-balance audit and quality diagnostics.
    ResearchPilot {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        split: String,
        #[arg(long, value_delimiter = ',')]
        families: Option<Vec<String>>,
        #[arg(long, value_delimiter = ',')]
        research_families: Option<Vec<String>>,
        #[arg(long, default_value_t = 48)]
        trajectories: u64,
        #[arg(long, default_value_t = 384)]
        steps: u64,
        #[arg(long)]
        generator: Option<String>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Paired hierarchical analysis over 1.11 research reports.
    ResearchAnalyze {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        runs: PathBuf,
        #[arg(long)]
        baseline: String,
        #[arg(long, value_delimiter = ',')]
        families: Option<Vec<String>>,
        #[arg(long)]
        split: Option<String>,
        #[arg(long, default_value_t = 10000)]
        resamples: usize,
        #[arg(long)]
        out: PathBuf,
    },
}

fn parse_families(values: &Option<Vec<String>>) -> Result<Vec<Family>, String> {
    let names: Vec<String> = match values {
        Some(values) => values.clone(),
        None => (1..=11).map(|index| format!("D{index:02}")).collect(),
    };
    names
        .iter()
        .map(|name| Family::parse(name).ok_or_else(|| format!("unknown family {name}")))
        .collect()
}

fn write_json(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
    }
    fs::write(
        path,
        serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {}: {e}", path.display()))
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Generate {
            protocol,
            split,
            out,
            trajectories,
            steps,
            blocks,
            shard_steps,
            families,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let options = generate::GenerateOptions {
                split,
                out,
                trajectories_per_family: trajectories,
                steps_per_trajectory: steps,
                blocks,
                shard_steps,
                families: parse_families(&families)?,
            };
            let manifest = generate::generate(&protocol, &options)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "steps": manifest.total_steps,
                    "feedback": manifest.total_feedback,
                    "trajectories": manifest.total_trajectories,
                    "families": manifest.families.len(),
                }))
                .unwrap()
            );
            Ok(())
        })(),
        Command::Quality {
            protocol,
            dataset,
            split,
            max_trajectories,
            out,
            strict,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let report = quality::evaluate(&protocol, &dataset, &split, max_trajectories)?;
            write_json(
                &out,
                &serde_json::to_value(&report).map_err(|e| e.to_string())?,
            )?;
            println!("quality passed={}", report.passed);
            if strict && !report.passed {
                return Err("data quality gates failed".into());
            }
            Ok(())
        })(),
        Command::VerifyStream {
            protocol,
            dataset,
            split,
            sample,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let report = generate::verify_stream(&protocol, &dataset, &split, sample)?;
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string(&report).unwrap());
            if report["passed"] != json!(true) {
                return Err("stream verification failed".into());
            }
            Ok(())
        })(),
        Command::Run {
            protocol,
            candidate,
            stage,
            split,
            families,
            trajectories,
            steps,
            blocks,
            budget_fraction,
            seed,
            pretrain_steps,
            hidden,
            learning_rate,
            pretrain_cache,
            dump_model,
            export_model,
            dump_conformance,
            init_weights,
            freeze_weights,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let families = parse_families(&families)?;
            let mut config = registry::PolicyConfig::from_protocol(&protocol, seed);
            config.mlp_hidden = hidden;
            config.learning_rate = learning_rate;
            let cache_root = pretrain_cache
                .clone()
                .unwrap_or_else(|| out.parent().unwrap_or(Path::new(".")).join("pretrain"));
            if candidate.starts_with("transformer") {
                // Cache key covers seed and pretraining steps so a budget change
                // never reuses stale weights.
                let cache = cache_root.join(format!("transformer-{seed}-{pretrain_steps}.json"));
                let parameters = if cache.exists() {
                    serde_json::from_slice::<Vec<f64>>(
                        &fs::read(&cache).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?
                } else {
                    let parameters = registry::pretrain_transformer(
                        &families,
                        "train",
                        seed ^ 0xabcd,
                        pretrain_steps,
                        &protocol.objective_weights,
                    )?;
                    if let Some(parent) = cache.parent() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    fs::write(
                        &cache,
                        serde_json::to_vec(&parameters).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                    parameters
                };
                config.transformer_parameters = Some(parameters);
            }
            if candidate == "ssl_transfer" || candidate == "ssl_frozen" {
                let cache = cache_root.join(format!("ssl-{seed}-50000.json"));
                let (projection, bias, readout) = if cache.exists() {
                    serde_json::from_slice::<(Vec<f64>, Vec<f64>, Vec<f64>)>(
                        &fs::read(&cache).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?
                } else {
                    let trained = registry::pretrain_ssl(
                        &families,
                        "train",
                        seed ^ 0x77,
                        50_000,
                        &protocol.objective_weights,
                        None,
                    )?;
                    if let Some(parent) = cache.parent() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    fs::write(
                        &cache,
                        serde_json::to_vec(&trained).map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?;
                    trained
                };
                config.pretrained_projection = Some((projection, bias, readout));
            }
            let mut policy = registry::make_policy(&candidate, &config)?;
            let init_source = if let Some(path) = &init_weights {
                let payload: serde_json::Value =
                    serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())?;
                let state = payload.get("state").cloned().unwrap_or(payload);
                policy.restore(&state)?;
                Some(path.display().to_string())
            } else {
                None
            };
            let spec = harness::RunSpec {
                stage: stage.clone(),
                split,
                candidate: candidate.clone(),
                families,
                trajectories_per_family: trajectories,
                steps_per_trajectory: steps,
                blocks,
                budget_fraction,
                model_seed: seed,
                learn: !freeze_weights,
                init_source,
            };
            let report = harness::run_candidate(&protocol, &spec, policy.as_mut())?;
            if let Some(path) = &dump_model {
                let snapshot = policy.snapshot();
                let payload = json!({
                    "schema": "rillml-intelligence-model-v1",
                    "candidate": candidate.clone(),
                    "model_seed": seed,
                    "stage": stage.clone(),
                    "split": spec.split.clone(),
                    "parameter_count": policy.parameter_count(),
                    "model_bytes": policy.model_bytes(),
                    "state": snapshot,
                });
                write_json(path, &payload)?;
                println!("model dump -> {}", path.display());
            }
            if export_model.is_some() || dump_conformance.is_some() {
                let snapshot = policy.snapshot().ok_or("candidate has no snapshot")?;
                let wrapper = json!({
                    "schema": "rillml-intelligence-model-v1",
                    "state": snapshot,
                });
                let bytes = serde_json::to_vec(&wrapper).map_err(|e| e.to_string())?;
                let residual = rill_intelligence::ResidualPolicy::from_bytes(&bytes)?;
                let export = residual.to_export_bytes()?;
                if let Some(path) = &export_model {
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    fs::write(path, &export).map_err(|e| e.to_string())?;
                    println!(
                        "residual export -> {} ({} bytes)",
                        path.display(),
                        export.len()
                    );
                }
                if let Some(path) = &dump_conformance {
                    let trace = conformance::trace(&residual, &export)?;
                    write_json(path, &trace)?;
                    println!("conformance trace -> {}", path.display());
                }
            }
            let value = serde_json::to_value(&report).map_err(|e| e.to_string())?;
            write_json(&out, &value)?;
            println!(
                "{} steps={} primary={:.4} neural={:.4} decisions/s={:.0}",
                candidate,
                report.steps,
                report.primary_metric,
                report.neural_domain_metric,
                report.steps_per_second
            );
            Ok(())
        })(),
        Command::Analyze {
            protocol,
            runs,
            baseline_runs,
            baseline,
            scope,
            stage,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let comparisons = analyze(
                &runs,
                baseline_runs.as_deref(),
                &baseline,
                &protocol,
                &scope,
                stage.as_deref(),
            )?;
            write_json(&out, &comparisons)?;
            println!("{}", serde_json::to_string_pretty(&comparisons).unwrap());
            Ok(())
        })(),
        Command::Reliability {
            protocol,
            model,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let candidate = match model {
                Some(path) => reliability::Candidate::from_export(&path.to_string_lossy())?,
                None => reliability::Candidate::registry(),
            };
            let report = json!({
                "schema": "rillml-intelligence-preflight-v1",
                "model_artifact": candidate.model_path,
                "model_sha256": candidate.model_sha256,
                "lifecycle": reliability::lifecycle(&protocol, &candidate)?,
                "feedback_attacks": reliability::feedback_attacks(&protocol, &candidate)?,
                "isolation": reliability::instance_isolation(&protocol, &candidate)?,
                "resources": reliability::resources(&protocol, &candidate)?,
            });
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            Ok(())
        })(),
        Command::Corrections { protocol, out } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let report = corrections::run_all(&protocol)?;
            write_json(&out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            let passed = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]
                .iter()
                .all(|key| report[*key]["passed"] == json!(true));
            if !passed {
                return Err("correction control failed".into());
            }
            Ok(())
        })(),
        Command::Fixture { protocol, out } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let options = generate::GenerateOptions {
                split: "smoke".into(),
                out,
                trajectories_per_family: 1,
                steps_per_trajectory: generate::FIXTURE_STEPS,
                blocks: 1,
                shard_steps: 1,
                families: (1..=11)
                    .map(|index| Family::parse(&format!("D{index:02}")).unwrap())
                    .collect(),
            };
            let manifest = generate::generate(&protocol, &options)?;
            println!("fixture steps={}", manifest.total_steps);
            Ok(())
        })(),
        Command::ResearchRun {
            protocol,
            candidate,
            stage,
            split,
            families,
            research_families,
            trajectories,
            steps,
            blocks,
            budget_fraction,
            seed,
            learning_rate,
            generator,
            freeze_weights,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let main_families = match &families {
                Some(values) if values.len() == 1 && values[0] == "none" => Vec::new(),
                other => parse_families(other)?,
            };
            let research = match &research_families {
                Some(values) if values.len() == 1 && values[0] == "none" => Vec::new(),
                Some(values) => values
                    .iter()
                    .map(|name| {
                        research_env::ResearchFamily::parse(name)
                            .ok_or_else(|| format!("unknown research family {name}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                None => Vec::new(),
            };
            let generator = generator.unwrap_or_else(|| protocol.dataset.generator.clone());
            let mut policy = research_policy::make_research_policy(
                &candidate,
                seed,
                learning_rate,
                protocol.exploration.epsilon,
                protocol.exploration.temperature,
            )?;
            let spec = research_harness::ResearchRunSpec {
                stage,
                split,
                candidate: candidate.clone(),
                families: main_families,
                research_families: research,
                trajectories_per_family: trajectories,
                steps_per_trajectory: steps,
                blocks,
                budget_fraction,
                model_seed: seed,
                learn: !freeze_weights,
                generator,
                init_source: None,
            };
            let report = research_harness::run_research(&protocol, &spec, policy.as_mut())?;
            let value = serde_json::to_value(&report).map_err(|e| e.to_string())?;
            write_json(&out, &value)?;
            println!(
                "{} steps={} primary={:.4} neural={:.4} decisions/s={:.0} trace={}",
                candidate,
                report.steps,
                report.primary_metric,
                report.neural_domain_metric,
                report.steps_per_second,
                &report.trace_sha256[..12]
            );
            Ok(())
        })(),
        Command::ResearchPilot {
            protocol,
            split,
            families,
            research_families,
            trajectories,
            steps,
            generator,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let main_families = match &families {
                Some(values) if values.len() == 1 && values[0] == "none" => Vec::new(),
                other => parse_families(other)?,
            };
            let research = match &research_families {
                Some(values) if values.len() == 1 && values[0] == "none" => Vec::new(),
                Some(values) => values
                    .iter()
                    .map(|name| {
                        research_env::ResearchFamily::parse(name)
                            .ok_or_else(|| format!("unknown research family {name}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                None => vec![
                    research_env::ResearchFamily::T0,
                    research_env::ResearchFamily::T1,
                    research_env::ResearchFamily::T2,
                    research_env::ResearchFamily::T3,
                ],
            };
            let generator = generator.unwrap_or_else(|| protocol.dataset.generator.clone());
            let report = research_pilot::pilot_report(
                &protocol,
                &main_families,
                &research,
                &split,
                trajectories,
                steps,
                &generator,
            )?;
            write_json(&out, &report)?;
            println!(
                "pilot split={} passed={} families={} fallback={}",
                split,
                report["passed"],
                report["families"].as_array().map(|a| a.len()).unwrap_or(0),
                report["fallback_count"]
            );
            Ok(())
        })(),
        Command::ResearchAnalyze {
            protocol,
            runs,
            baseline,
            families,
            split,
            resamples,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let mut reports: Vec<research_harness::ResearchRunReport> = Vec::new();
            let mut stack = vec![runs.clone()];
            while let Some(path) = stack.pop() {
                if path.is_dir() {
                    for entry in fs::read_dir(&path).map_err(|e| e.to_string())? {
                        stack.push(entry.map_err(|e| e.to_string())?.path());
                    }
                } else if path.extension().and_then(|v| v.to_str()) == Some("json") {
                    if let Ok(bytes) = fs::read(&path)
                        && let Ok(report) =
                            serde_json::from_slice::<research_harness::ResearchRunReport>(&bytes)
                    {
                        if let Some(filter) = &split
                            && &report.split != filter
                        {
                            continue;
                        }
                        reports.push(report);
                    }
                }
            }
            if reports.is_empty() {
                return Err("no research reports found".into());
            }
            let family_list: Vec<String> = match &families {
                Some(values) => values.clone(),
                None => {
                    let mut set = std::collections::BTreeSet::new();
                    for report in &reports {
                        for family in &report.families {
                            set.insert(family.family.clone());
                        }
                    }
                    set.into_iter().collect()
                }
            };
            let analysis = research_analysis::analyze_reports(
                &protocol,
                &reports,
                &baseline,
                &family_list,
                resamples,
            )?;
            write_json(&out, &analysis)?;
            println!(
                "analyze baseline={} families={} candidates={}",
                baseline,
                family_list.len(),
                analysis["candidates"].as_object().map(|m| m.len()).unwrap_or(0)
            );
            Ok(())
        })(),
    };
    if let Err(message) = result {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}

/// Build paired comparisons from a directory of run reports.
///
/// Every report must be unique per `(candidate, model seed)`; mixed stages,
/// splits or budgets are rejected because they would silently change the
/// denominator. Block scores are aggregated by block first, then families and
/// seeds are weighted equally by `stats::paired_bootstrap`.
fn load_reports(runs: &Path) -> Result<Vec<harness::RunReport>, String> {
    let mut reports: Vec<harness::RunReport> = Vec::new();
    let mut stack = vec![runs.to_path_buf()];
    while let Some(path) = stack.pop() {
        if path.is_dir() {
            for entry in fs::read_dir(&path).map_err(|e| e.to_string())? {
                stack.push(entry.map_err(|e| e.to_string())?.path());
            }
        } else if path.extension().and_then(|value| value.to_str()) == Some("json") {
            let bytes = fs::read(&path).map_err(|e| e.to_string())?;
            if let Ok(report) = serde_json::from_slice::<harness::RunReport>(&bytes) {
                reports.push(report);
            }
        }
    }
    Ok(reports)
}

fn analyze(
    runs: &Path,
    baseline_runs: Option<&Path>,
    baseline: &str,
    protocol: &Protocol,
    scope: &str,
    stage_filter: Option<&str>,
) -> Result<serde_json::Value, String> {
    let mut reports = load_reports(runs)?;
    let same_directory = baseline_runs
        .map(|path| std::fs::canonicalize(path).ok() == std::fs::canonicalize(runs).ok())
        .unwrap_or(false);
    let mut baseline_reports = match baseline_runs {
        Some(path) if same_directory => {
            // The registered baselines are already part of the run directory;
            // chaining a second copy would make every pair ambiguous.
            Vec::new()
        }
        Some(path) => {
            // A separate baseline directory may contain the same candidate as
            // the run directory (for example a cold-start reference that also
            // holds the candidate). Only the named baseline is consumed, so
            // candidate/seed pairs stay unambiguous.
            let mut loaded = load_reports(path)?;
            loaded.retain(|report| report.candidate == baseline);
            loaded
        }
        None => reports.clone(),
    };
    if let Some(stage) = stage_filter {
        reports.retain(|report| report.stage == stage);
        baseline_reports.retain(|report| report.stage == stage);
    }
    if reports.is_empty() {
        return Err("no run reports found".into());
    }
    let scope_families: Vec<String> = match scope {
        "primary" => protocol.primary_families.clone(),
        "neural" => protocol.neural_domain.clone(),
        "all" => protocol.families.clone(),
        other => return Err(format!("unknown scope {other}; use primary, neural or all")),
    };

    let mut points: BTreeMap<String, stats::BlockPoints> = BTreeMap::new();
    let mut resources: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut baseline_only: BTreeMap<String, stats::BlockPoints> = BTreeMap::new();
    let mut scopes = std::collections::BTreeSet::new();

    fn ingest(
        report: &harness::RunReport,
        points: &mut BTreeMap<String, stats::BlockPoints>,
        resources: &mut BTreeMap<String, serde_json::Value>,
        scopes: &mut std::collections::BTreeSet<String>,
        scope_families: &[String],
    ) -> Result<(), String> {
        if points
            .get(&report.candidate)
            .map(|seeds| seeds.contains_key(&report.model_seed))
            .unwrap_or(false)
        {
            return Err(format!(
                "ambiguous run for candidate {} seed {} (mixed stage/split/budget)",
                report.candidate, report.model_seed
            ));
        }
        scopes.insert(format!(
            "{}|{}|{:.6}",
            report.stage, report.split, report.budget_fraction
        ));
        let mut families = BTreeMap::new();
        for family in &report.families {
            if !scope_families.contains(&family.family) || family.blocks.is_empty() {
                continue;
            }
            families.insert(family.family.clone(), family.blocks.clone());
        }
        points
            .entry(report.candidate.clone())
            .or_default()
            .insert(report.model_seed, families);
        resources.insert(
            report.candidate.clone(),
            json!({
                "model_bytes": report.model_bytes,
                "parameters": report.parameter_count,
                "decision_p95_us": report.decision_p95_us,
                "learn_p95_us": report.learn_p95_us,
                "steps_per_second": report.steps_per_second,
                "max_rss_kb": report.max_rss_kib,
                "steps": report.steps,
            }),
        );
        Ok(())
    }

    for report in &reports {
        ingest(
            report,
            &mut points,
            &mut resources,
            &mut scopes,
            &scope_families,
        )?;
    }
    // Same-candidate cross-regime comparisons (pretrained vs random) put the
    // baseline copy in its own map instead of colliding with the candidate.
    for report in &baseline_reports {
        let collide = points
            .get(&report.candidate)
            .map(|seeds| seeds.contains_key(&report.model_seed))
            .unwrap_or(false);
        if collide {
            ingest(
                report,
                &mut baseline_only,
                &mut resources,
                &mut scopes,
                &scope_families,
            )?;
        } else {
            ingest(
                report,
                &mut points,
                &mut resources,
                &mut scopes,
                &scope_families,
            )?;
        }
    }
    let baseline_points = baseline_only
        .get(baseline)
        .or_else(|| points.get(baseline))
        .ok_or_else(|| format!("baseline {baseline} missing"))?
        .clone();
    let mut comparisons = Vec::new();
    let mut summaries = BTreeMap::new();
    let mut family_reports = BTreeMap::new();
    for (candidate, candidate_points) in &points {
        if candidate == baseline && !baseline_only.contains_key(baseline) {
            continue;
        }
        let comparison = stats::paired_bootstrap(
            candidate,
            baseline,
            match scope {
                "primary" => "primary_block_utility",
                "neural" => "neural_domain_block_utility",
                _ => "normalized_block_utility",
            },
            candidate_points,
            &baseline_points,
            protocol.statistics.bootstrap_resamples,
            0x51ee_d001,
        );
        let gate = !comparison.abstained
            && if comparison.uses_absolute_threshold {
                comparison.relative_delta >= protocol.thresholds.min_information_gain
            } else {
                comparison.relative_delta >= protocol.thresholds.min_normalized_utility_gain
            }
            && comparison.seed_wins >= protocol.thresholds.min_seed_wins
            && comparison.relative_ci_low > protocol.thresholds.bootstrap_lower_bound_gt;
        family_reports.insert(
            candidate.clone(),
            stats::family_tests(
                candidate_points,
                &baseline_points,
                protocol.statistics.bootstrap_resamples,
                0x51ee_d002,
            ),
        );
        summaries.insert(
            candidate.clone(),
            json!({
                "mean_candidate": comparison.mean_candidate,
                "mean_baseline": comparison.mean_baseline,
                "mean_delta": comparison.mean_delta,
                "relative_delta": comparison.relative_delta,
                "relative_ci_low": comparison.relative_ci_low,
                "relative_ci_high": comparison.relative_ci_high,
                "seed_wins": comparison.seed_wins,
                "seed_total": comparison.seed_total,
                "worst_family": comparison.worst_family,
                "worst_family_delta": comparison.worst_family_delta,
                "worst_seed": comparison.worst_seed,
                "worst_seed_delta": comparison.worst_seed_delta,
                "resamples": comparison.resamples,
                "resample_seed": comparison.resample_seed,
                "promotion_gate_passed": gate,
                "resource": resources.get(candidate),
            }),
        );
        comparisons.push(comparison);
    }
    Ok(json!({
        "schema": "rillml-intelligence-analysis-v2",
        "baseline": baseline,
        "scope": scope,
        "families": scope_families,
        "runs": reports.len(),
        "baseline_runs": baseline_reports.len(),
        "scopes": scopes,
        "aggregation": "block -> equal-weight family -> equal-weight seed",
        "summaries": summaries,
        "comparisons": comparisons,
        "family_tests": family_reports,
    }))
}
