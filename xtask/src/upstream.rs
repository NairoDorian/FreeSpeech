//! Upstream tracking for Handy (`upstream`), AIVORelay (`aivorelay`), and GitHub watch items.
//!
//! Pure-Rust port of `scripts/upstream-status.ts`. Reads `docs/upstream-watch.json`.

use std::fs;
use std::process::Command;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const CONFIG_FILE: &str = "docs/upstream-watch.json";
const UNKNOWN_GH: &str = "unknown (gh unavailable)";

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Remote {
    pub remote: String,
    pub url: String,
    pub branch: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct AivoRelayRemote {
    pub remote: String,
    pub url: String,
    pub branch: String,
    pub reviewed: String,
    #[serde(rename = "reviewedOn")]
    pub reviewed_on: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct PullWatch {
    pub repo: String,
    pub number: u64,
    pub why: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ReleaseWatch {
    pub repo: String,
    pub tag: String,
    pub why: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct CommitOnBranchWatch {
    pub repo: String,
    pub branch: String,
    pub commit: String,
    pub why: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct WatchList {
    pub pulls: Vec<PullWatch>,
    #[serde(rename = "releasesAfter")]
    pub releases_after: Vec<ReleaseWatch>,
    #[serde(rename = "commitsOnBranch")]
    pub commits_on_branch: Vec<CommitOnBranchWatch>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct UpstreamConfig {
    pub handy: Remote,
    pub aivorelay: AivoRelayRemote,
    pub watch: WatchList,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CommitEntry {
    hash: String,
    date: String,
    subject: String,
}

struct WaitingItem {
    label: String,
    url: String,
    state: String,
    done: bool,
    why: String,
}

fn load_config() -> Result<UpstreamConfig> {
    let raw =
        fs::read_to_string(CONFIG_FILE).with_context(|| format!("cannot read {CONFIG_FILE}"))?;
    parse_config(&raw)
}

pub fn parse_config(raw: &str) -> Result<UpstreamConfig> {
    serde_json::from_str(raw).context("invalid docs/upstream-watch.json")
}

fn slug_of(url: &str) -> &str {
    url.strip_prefix("https://github.com/")
        .unwrap_or(url)
        .strip_suffix(".git")
        .unwrap_or_else(|| url.strip_prefix("https://github.com/").unwrap_or(url))
}

fn git(args: &[&str], allow_failure: bool) -> Result<String> {
    let output = Command::new("git")
        .args(args)
        .output()
        .with_context(|| format!("cannot run git {}", args.join(" ")))?;
    if output.status.success() {
        return Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned());
    }
    if allow_failure {
        return Ok(String::new());
    }
    bail!(
        "git {} failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    );
}

fn fetch_remote(remote: &str, url: &str, branch: &str) -> Result<String> {
    if git(&["remote", "get-url", remote], true)?.is_empty() {
        git(&["remote", "add", remote, url], false)?;
    }
    let refspec = format!("+refs/heads/{branch}:refs/remotes/{remote}/{branch}");
    git(&["fetch", "--quiet", "--no-tags", remote, &refspec], false)?;
    Ok(format!("{remote}/{branch}"))
}

fn parse_commits(output: &str) -> Vec<CommitEntry> {
    output
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let mut parts = line.splitn(3, '\t');
            CommitEntry {
                hash: parts.next().unwrap_or_default().to_owned(),
                date: parts.next().unwrap_or_default().to_owned(),
                subject: parts.next().unwrap_or_default().to_owned(),
            }
        })
        .collect()
}

fn commits(range: &[&str]) -> Result<Vec<CommitEntry>> {
    let mut args = vec![
        "log",
        "--no-merges",
        "--format=%H%x09%ad%x09%s",
        "--date=short",
    ];
    args.extend_from_slice(range);
    Ok(parse_commits(&git(&args, false)?))
}

fn gh_json(path: &str, jq: Option<&str>) -> Option<Value> {
    let mut cmd = Command::new("gh");
    cmd.args(["api", path]);
    if let Some(filter) = jq {
        cmd.args(["--jq", filter]);
    }
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    serde_json::from_slice(&output.stdout).ok().or_else(|| {
        let s = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        (!s.is_empty()).then_some(Value::String(s))
    })
}

/// Current UTC civil date (`YYYY-MM-DD`) computed from `SystemTime` (Howard Hinnant's algorithm).
fn today_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

fn short(s: &str, len: usize) -> &str {
    &s[..s.len().min(len)]
}

fn collect_waiting(watch: &WatchList) -> Vec<WaitingItem> {
    let mut items = Vec::new();
    for pull in &watch.pulls {
        let data = gh_json(&format!("repos/{}/pulls/{}", pull.repo, pull.number), None);
        let (state, done) = match data.as_ref() {
            None => (UNKNOWN_GH.to_owned(), false),
            Some(v) => {
                if let Some(merged_at) = v["merged_at"].as_str() {
                    (format!("merged {}", short(merged_at, 10)), true)
                } else {
                    (v["state"].as_str().unwrap_or("unknown").to_owned(), false)
                }
            }
        };
        items.push(WaitingItem {
            label: format!("{}#{}", pull.repo, pull.number),
            url: format!("https://github.com/{}/pull/{}", pull.repo, pull.number),
            state,
            done,
            why: pull.why.clone(),
        });
    }

    for rel in &watch.releases_after {
        let data = gh_json(&format!("repos/{}/releases?per_page=10", rel.repo), None);
        let (state, done) = match data.and_then(|v| v.as_array().cloned()) {
            None => (UNKNOWN_GH.to_owned(), false),
            Some(list) => {
                let tags: Vec<&str> = list
                    .iter()
                    .take_while(|item| item["tag_name"].as_str() != Some(rel.tag.as_str()))
                    .filter_map(|item| item["tag_name"].as_str())
                    .collect();
                if tags.is_empty() {
                    ("none yet".to_owned(), false)
                } else {
                    (tags.join(", "), true)
                }
            }
        };
        items.push(WaitingItem {
            label: format!("{} release after {}", rel.repo, rel.tag),
            url: format!("https://github.com/{}/releases", rel.repo),
            state,
            done,
            why: rel.why.clone(),
        });
    }

    for watched in &watch.commits_on_branch {
        let status = gh_json(
            &format!(
                "repos/{}/compare/{}...{}",
                watched.repo, watched.commit, watched.branch
            ),
            Some(".status"),
        )
        .and_then(|v| v.as_str().map(str::to_owned));
        let (state, done) = match status.as_deref() {
            None => (UNKNOWN_GH.to_owned(), false),
            Some("ahead" | "identical") => ("yes".to_owned(), true),
            Some(_) => ("not yet".to_owned(), false),
        };
        items.push(WaitingItem {
            label: format!(
                "{} {} has {}",
                watched.repo,
                watched.branch,
                short(&watched.commit, 8)
            ),
            url: format!(
                "https://github.com/{}/commits/{}",
                watched.repo, watched.branch
            ),
            state,
            done,
            why: watched.why.clone(),
        });
    }
    items
}

pub fn run(markdown: bool, reviewed: Option<&str>) -> Result<()> {
    let mut config = load_config()?;

    if let Some(target) = reviewed {
        if target != "aivorelay" {
            bail!("usage: `cargo xtask upstream --reviewed aivorelay`");
        }
        let ref_name = fetch_remote(
            &config.aivorelay.remote,
            &config.aivorelay.url,
            &config.aivorelay.branch,
        )?;
        let tip = git(&["rev-parse", &ref_name], false)?;
        config.aivorelay.reviewed = tip.clone();
        config.aivorelay.reviewed_on = today_iso();
        let json = format!("{}\n", serde_json::to_string_pretty(&config)?);
        fs::write(CONFIG_FILE, json).with_context(|| format!("cannot write {CONFIG_FILE}"))?;
        println!(
            "AIVORelay reviewed up to {}; commit {CONFIG_FILE}.",
            short(&tip, 8)
        );
        return Ok(());
    }

    let handy_ref = fetch_remote(
        &config.handy.remote,
        &config.handy.url,
        &config.handy.branch,
    )?;
    let handy_slug = slug_of(&config.handy.url);
    let handy_base = git(&["merge-base", "HEAD", &handy_ref], true)?;
    let handy_range = format!("HEAD..{handy_ref}");
    let handy = commits(&[&handy_range])?;

    let aivo_ref = fetch_remote(
        &config.aivorelay.remote,
        &config.aivorelay.url,
        &config.aivorelay.branch,
    )?;
    let aivo_slug = slug_of(&config.aivorelay.url);
    let reviewed_sha = &config.aivorelay.reviewed;
    let aivo_known = git(&["cat-file", "-t", reviewed_sha], true)? == "commit";
    let aivo = if aivo_known {
        let r = format!("{reviewed_sha}..{aivo_ref}");
        let excl = format!("^{handy_ref}");
        commits(&[&r, &excl])?
    } else {
        Vec::new()
    };

    let waiting = collect_waiting(&config.watch);
    let today = today_iso();
    let aivo_head = if aivo_known {
        format!(
            "{} of its own commits since {} ({})",
            aivo.len(),
            config.aivorelay.reviewed_on,
            short(reviewed_sha, 8)
        )
    } else {
        format!(
            "reviewed commit {} is not in {aivo_ref}; run with --reviewed aivorelay",
            short(reviewed_sha, 8)
        )
    };

    if markdown {
        let mut summary_parts = vec![
            format!("Handy {}", handy.len()),
            format!("AIVORelay {}", aivo.len()),
        ];
        for item in &waiting {
            summary_parts.push(format!("{}: {}", item.label, item.state));
        }
        println!("<!-- upstream-watch: {} -->", summary_parts.join(" · "));
        println!("Updated {today} by `cargo xtask upstream`.\n");
        println!("## Handy — {} commit(s) not reviewed\n", handy.len());
        for c in handy.iter().take(50) {
            println!(
                "- {} [`{}`](https://github.com/{handy_slug}/commit/{}) {}",
                c.date,
                short(&c.hash, 8),
                c.hash,
                c.subject
            );
        }
        if handy.len() > 50 {
            println!("- … and {} more", handy.len() - 50);
        }
        if !handy_base.is_empty() {
            println!(
                "\n[Compare on GitHub](https://github.com/{handy_slug}/compare/{}...{}).\n",
                short(&handy_base, 12),
                config.handy.branch
            );
        }
        println!("## AIVORelay — {aivo_head}\n");
        for c in aivo.iter().take(50) {
            println!(
                "- {} [`{}`](https://github.com/{aivo_slug}/commit/{}) {}",
                c.date,
                short(&c.hash, 8),
                c.hash,
                c.subject
            );
        }
        if aivo.len() > 50 {
            println!("- … and {} more", aivo.len() - 50);
        }
        println!("\n## Waiting on\n");
        for item in &waiting {
            let mark = if item.done { "x" } else { " " };
            println!(
                "- [{mark}] [{}]({}): **{}** — {}",
                item.label, item.url, item.state, item.why
            );
        }
    } else {
        println!("Upstream status ({today})\n");
        println!(
            "Handy ({handy_slug} {}): {} commit(s) not reviewed",
            config.handy.branch,
            handy.len()
        );
        for c in handy.iter().take(20) {
            println!("  {} {} {}", c.date, short(&c.hash, 8), c.subject);
        }
        if handy.len() > 20 {
            println!("  … and {} more", handy.len() - 20);
        }
        println!(
            "\nAIVORelay ({aivo_slug} {}): {aivo_head}",
            config.aivorelay.branch
        );
        for c in aivo.iter().take(20) {
            println!("  {} {} {}", c.date, short(&c.hash, 8), c.subject);
        }
        if aivo.len() > 20 {
            println!("  … and {} more", aivo.len() - 20);
        }
        println!("\nWaiting on:");
        for item in &waiting {
            let mark = if item.done { "ok" } else { ".." };
            println!("  [{mark}] {}: {} — {}", item.label, item.state, item.why);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{parse_commits, parse_config, slug_of};

    #[test]
    fn parses_upstream_watch_json() {
        let sample = r#"{
          "handy": {
            "remote": "upstream",
            "url": "https://github.com/cjpais/Handy.git",
            "branch": "main"
          },
          "aivorelay": {
            "remote": "aivorelay",
            "url": "https://github.com/MaxITService/AIVORelay.git",
            "branch": "main",
            "reviewed": "3ec9e481e6cfc4ccb0f24a88e722e8b328bcda92",
            "reviewedOn": "2026-12-14"
          },
          "watch": {
            "pulls": [
              { "repo": "specta-rs/tauri-specta", "number": 293, "why": "collector" }
            ],
            "releasesAfter": [
              { "repo": "specta-rs/tauri-specta", "tag": "v2.0.0-rc.29", "why": "fixes" }
            ],
            "commitsOnBranch": [
              { "repo": "tauri-apps/tauri", "branch": "v3", "commit": "2a7f592c", "why": "metadata" }
            ]
          }
        }"#;
        let cfg = parse_config(sample).expect("valid config");
        assert_eq!(cfg.handy.remote, "upstream");
        assert_eq!(cfg.aivorelay.reviewed_on, "2026-12-14");
        assert_eq!(cfg.watch.pulls.len(), 1);
        assert_eq!(cfg.watch.releases_after[0].tag, "v2.0.0-rc.29");
        assert_eq!(cfg.watch.commits_on_branch[0].branch, "v3");
    }

    #[test]
    fn slug_and_commit_parsing_work() {
        assert_eq!(
            slug_of("https://github.com/cjpais/Handy.git"),
            "cjpais/Handy"
        );
        let parsed = parse_commits("abcdef123456\t2027-01-01\tfeat: test\n\n");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].hash, "abcdef123456");
        assert_eq!(parsed[0].date, "2027-01-01");
        assert_eq!(parsed[0].subject, "feat: test");
    }
}
