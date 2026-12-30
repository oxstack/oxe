use oxe_control::agent_setup::{self as setup, Options, Status, AGENTS};
use serde_json::json;

const HELP: &str = "usage: oxe setup --list [--json]
       oxe setup <claude-code|codex|cursor|opencode|continue>
         [--apply] [--dry-run] [--check [--live]] [--no-mcp | --mcp-only]
         [--endpoint URL] [--model qwen4] [--fast-model ID | --no-fast] [--json]
       oxe setup <agent> --uninstall [--json]
Preview by default. --dry-run prevents writes even with --apply.
--mcp-only registers tools without changing the chat provider or model.
--live checks /health and /v1/models, including the selected model for chat setups.";

fn print_help() {
    println!("{HELP}\n\n{}\nUse the base model ID for Exact. Copy the route ID as listed by `oxe models list`.\nOpenCode and Continue also show the configured Fast route unless you use --no-fast.", oxe_control::opt_ins::mode_guide());
}

pub fn run(args: &[String]) {
    let machine = args.iter().any(|s| s == "--json");
    if let Err(error) = execute(args, machine) {
        if machine {
            println!("{}", json!({"error":error}))
        } else {
            eprintln!("oxe setup: {error}")
        }
        std::process::exit(1);
    }
}

fn execute(args: &[String], machine: bool) -> Result<(), String> {
    let mut args = args.iter().map(String::as_str).filter(|s| *s != "--json");
    let name = args.next().ok_or(HELP)?;
    match name {
        "--help" | "-h" => {
            print_help();
            return Ok(());
        }
        "--list" if args.next().is_none() => {
            let entries = setup::list()?;
            if machine {
                println!("{}", json!(entries))
            } else {
                for e in entries {
                    let status = match e.status {
                        Status::NotConfigured => "not configured",
                        Status::Conflict => "conflict",
                        Status::ConfiguredByOxe => "connected",
                    };
                    println!("{:<14} {status:<16} {}", e.agent.name(), e.path.display())
                }
            }
            return Ok(());
        }
        _ => {}
    }
    let agent = AGENTS.into_iter().find(|a| a.id() == name).ok_or(HELP)?;
    let mut opts = Options::local();
    let (mut apply, mut dry, mut remove, mut check, mut live, mut explicit) =
        (false, false, false, false, false, false);
    let mut fast_explicit = false;
    let mut model_explicit = false;
    while let Some(flag) = args.next() {
        match flag {
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            "--apply" => apply = true,
            "--dry-run" => dry = true,
            "--uninstall" => remove = true,
            "--check" => check = true,
            "--live" => live = true,
            "--mcp-only" => {
                opts.mcp_only = true;
                explicit = true;
            }
            "--no-mcp" => {
                opts.mcp = false;
                explicit = true
            }
            "--no-fast" => {
                opts.fast_model = None;
                fast_explicit = true;
                explicit = true
            }
            "--model" | "--url" | "--endpoint" | "--base-url" | "--fast-model" => {
                let value = args.next().filter(|s| !s.starts_with("--")).ok_or(HELP)?;
                if flag == "--model" {
                    model_explicit = true;
                    opts.model = value.into()
                } else if flag == "--fast-model" {
                    opts.fast_model = Some(value.into());
                    fast_explicit = true;
                } else {
                    opts.url = value.into()
                }
                explicit = true;
            }
            _ => return Err(HELP.into()),
        }
    }
    if opts.mcp_only && (!opts.mcp || fast_explicit || model_explicit) {
        return Err("--mcp-only cannot be combined with --no-mcp or chat model flags".into());
    }
    if !opts.mcp_only
        && !remove
        && !fast_explicit
        && matches!(agent, setup::Agent::Opencode | setup::Agent::Continue)
    {
        if let Ok(cfg) = crate::models_cmd::Config::load(&crate::models_cmd::default_config_path())
        {
            opts.fast_model = setup::resolve_catalog_fast_alias(
                &opts.model,
                cfg.models
                    .iter()
                    .filter(|(_, m)| m.advertised && !m.image() && m.audio_kind().is_none())
                    .flat_map(|(base, m)| {
                        m.routes(base)
                            .into_iter()
                            .map(move |(id, mode)| (base.as_str(), id, mode))
                    }),
            );
        }
    }
    if (remove && (apply || check || dry || explicit)) || (live && !check) || (dry && check) {
        return Err(HELP.into());
    }
    let mut report = if remove {
        setup::uninstall(agent)?
    } else if apply && !dry {
        setup::apply(agent, &opts)?
    } else if check {
        setup::check(agent, explicit.then_some(&opts), live)?
    } else {
        setup::plan(agent, &opts)?
    };
    if apply && check {
        setup::check(agent, Some(&opts), live)
            .map_err(|e| format!("applied, check failed: {e}"))?;
        report.action = "connect and check";
    }
    if machine {
        println!("{}", json!(report))
    } else {
        println!("{} — {} OK", agent.name(), report.action);
        for change in &report.changes {
            println!(
                "{} {}\n{}",
                if remove { "-" } else { "+" },
                change.path.display(),
                serde_json::to_string_pretty(&change.additions).unwrap()
            );
        }
        if report.changes.is_empty() && !check {
            println!("No changes.")
        }
        if !report.note.is_empty() {
            println!("{}", report.note)
        }
    }
    Ok(())
}
