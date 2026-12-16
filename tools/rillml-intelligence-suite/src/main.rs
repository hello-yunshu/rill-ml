//! 1.10 intelligence research CLI: data generation, quality gates, online
//! experiments, analysis and preflight measurements.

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
        #[arg(long)]
        out: PathBuf,
    },
    /// Compare candidate runs against a pre-registered baseline.
    Analyze {
        #[arg(long)]
        protocol: PathBuf,
        #[arg(long)]
        runs: PathBuf,
        #[arg(long, default_value = "strong_simple")]
        baseline: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// C9 lifecycle, feedback attacks, isolation and resource preflight.
    Reliability {
        #[arg(long)]
        protocol: PathBuf,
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
                let cache = cache_root.join(format!("transformer-{seed}.json"));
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
                let cache = cache_root.join(format!("ssl-{seed}.json"));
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
            };
            let report = harness::run_candidate(&protocol, &spec, policy.as_mut())?;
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
            baseline,
            out,
        } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let comparisons = analyze(&runs, &baseline, &protocol)?;
            write_json(&out, &comparisons)?;
            println!("{}", serde_json::to_string_pretty(&comparisons).unwrap());
            Ok(())
        })(),
        Command::Reliability { protocol, out } => (|| -> Result<(), String> {
            let protocol = Protocol::load(&protocol)?;
            let report = json!({
                "schema": "rillml-intelligence-preflight-v1",
                "lifecycle": reliability::lifecycle(&protocol)?,
                "feedback_attacks": reliability::feedback_attacks(&protocol)?,
                "isolation": reliability::instance_isolation(&protocol)?,
                "resources": reliability::resources(&protocol)?,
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
    };
    if let Err(message) = result {
        eprintln!("error: {message}");
        std::process::exit(1);
    }
}

/// Build paired comparisons from a directory of run reports. Every report is
/// keyed by (candidate, model seed); comparisons use per-family blocks.
fn analyze(runs: &Path, baseline: &str, protocol: &Protocol) -> Result<serde_json::Value, String> {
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
    if reports.is_empty() {
        return Err("no run reports found".into());
    }
    let mut candidate_points: BTreeMap<String, BTreeMap<u64, Vec<f64>>> = BTreeMap::new();
    let mut aggregates: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut neural_aggregates: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut resources: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for report in &reports {
        let mut points = Vec::new();
        for family in &report.families {
            for block in &family.blocks {
                points.push(*block);
            }
        }
        candidate_points
            .entry(report.candidate.clone())
            .or_default()
            .insert(report.model_seed, points);
        aggregates
            .entry(report.candidate.clone())
            .or_default()
            .push(report.primary_metric);
        neural_aggregates
            .entry(report.candidate.clone())
            .or_default()
            .push(report.neural_domain_metric);
        resources.insert(
            report.candidate.clone(),
            json!({
                "model_bytes": report.model_bytes,
                "parameters": report.parameter_count,
                "decision_p95_us": report.decision_p95_us,
                "learn_p95_us": report.learn_p95_us,
                "steps_per_second": report.steps_per_second,
                "max_rss_kib": report.max_rss_kib,
            }),
        );
    }
    let baseline_points = candidate_points
        .get(baseline)
        .ok_or_else(|| format!("baseline {baseline} missing"))?;
    let mut comparisons = Vec::new();
    let mut summaries = BTreeMap::new();
    for (candidate, points) in &candidate_points {
        if candidate == baseline {
            continue;
        }
        let comparison = stats::paired_bootstrap(
            candidate,
            baseline,
            "normalized_utility",
            points,
            baseline_points,
            protocol.statistics.bootstrap_resamples,
            0x51ee_d001,
        );
        let mean_primary =
            aggregates[candidate].iter().sum::<f64>() / aggregates[candidate].len() as f64;
        let mean_neural = neural_aggregates[candidate].iter().sum::<f64>()
            / neural_aggregates[candidate].len() as f64;
        let gate = comparison.relative_delta >= protocol.thresholds.min_normalized_utility_gain
            && comparison.seed_wins >= protocol.thresholds.min_seed_wins
            && comparison.ci_low > protocol.thresholds.bootstrap_lower_bound_gt;
        summaries.insert(
            candidate.clone(),
            json!({
                "mean_primary_metric": mean_primary,
                "mean_neural_domain_metric": mean_neural,
                "relative_delta": comparison.relative_delta,
                "ci_low": comparison.ci_low,
                "ci_high": comparison.ci_high,
                "seed_wins": comparison.seed_wins,
                "seed_total": comparison.seed_total,
                "promotion_gate_passed": gate,
                "resource": resources.get(candidate),
            }),
        );
        comparisons.push(comparison);
    }
    Ok(json!({
        "schema": "rillml-intelligence-analysis-v1",
        "baseline": baseline,
        "runs": reports.len(),
        "summaries": summaries,
        "comparisons": comparisons,
    }))
}
