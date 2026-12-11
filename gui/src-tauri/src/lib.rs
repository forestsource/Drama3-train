use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, State};
use walkdir::WalkDir;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

struct TrainingState {
    active_pid: Arc<Mutex<Option<u32>>>,
}

impl Default for TrainingState {
    fn default() -> Self {
        Self {
            active_pid: Arc::new(Mutex::new(None)),
        }
    }
}

struct PrepState {
    active_pid: Arc<Mutex<Option<u32>>>,
}

impl Default for PrepState {
    fn default() -> Self {
        Self {
            active_pid: Arc::new(Mutex::new(None)),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PrepProgressEvent {
    current: u32,
    total: u32,
    message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct PrepFinishedEvent {
    success: bool,
    exit_code: i32,
    stopped: bool,
    manifest_path: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StartPrepRequest {
    project_dir: String,
    python_runner: Option<String>,
    mode: String, // "pipeline" | "transcribe"
    input_path: String,
    output_dir: Option<String>,
    output_manifest: Option<String>,
    target_sr: u32,
    split_silence: bool,
    trim_silence: bool,
    silence_db: f64,
    min_silence_ms: f64,
    keep_silence_ms: f64,
    min_duration_s: f64,
    max_duration_s: f64,
    normalize: bool,
    target_rms_dbfs: f64,
    peak_ceiling_dbfs: f64,
    highpass_hz: f64,
    transcribe: bool,
    whisper_model: String,
    language: String,
    whisper_device: String,
    compute_type: String,
    beam_size: u32,
    vad_filter: bool,
    initial_prompt: Option<String>,
    speaker: String,
    overwrite: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainLogEvent {
    stream: String,
    line: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainMetricEvent {
    step: u32,
    max_steps: u32,
    loss: Option<f64>,
    semantic_loss: Option<f64>,
    codebook_loss: Option<f64>,
    grad_norm: Option<f64>,
    lr: Option<f64>,
    val_loss: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TrainFinishedEvent {
    success: bool,
    exit_code: i32,
    output_dir: String,
    stopped: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InferenceRequest {
    project_dir: String,
    python_runner: Option<String>,
    gguf_path: String,
    adapter_dir: Option<String>,
    speech_exe: Option<String>,
    text: String,
    output_path: String,
    device: String,
    voice: String,
    seed: i64,
    temperature: Option<f64>,
    top_k: Option<i64>,
    top_p: Option<f64>,
    max_seconds: Option<f64>,
    experts_on_cpu: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StartTrainingRequest {
    project_dir: String,
    python_runner: Option<String>,
    output_dir: String,
    config_yaml: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MergeAdapterRequest {
    project_dir: String,
    python_runner: Option<String>,
    base_gguf: String,
    adapter_dir: String,
    output_gguf: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AdapterInfo {
    name: String,
    path: String,
    parent_run: String,
    rank: Option<u64>,
    alpha: Option<f64>,
    split_layer: Option<u64>,
    module_count: Option<usize>,
    step: Option<u64>,
    val_loss: Option<f64>,
    modified_epoch_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DatasetItem {
    id: String,
    audio: String,
    file_name: String,
    text: String,
    speaker: String,
    duration_s: f64,
    sample_rate: u32,
    channels: u16,
    bits_per_sample: u16,
    rms_dbfs: f64,
    peak_dbfs: f64,
    clipped: bool,
    missing_file: bool,
    selected: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestWriteItem {
    audio: String,
    text: String,
    speaker: String,
}

fn clean_path(raw: &str) -> String {
    let t = raw.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"'))
            || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].trim().to_string()
    } else {
        t.to_string()
    }
}

fn format_utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}Z",
        year, m, d, hh, mm, ss
    )
}

fn log_event(project_dir: &str, level: &str, component: &str, message: &str) {
    let ts = format_utc_timestamp();
    let lvl = level.to_uppercase();
    let line = format!("{} [{}] [{}] {}", ts, lvl, component, message);
    eprintln!("{}", line);
    if lvl == "WARN" || lvl == "WARNING" || lvl == "ERROR" {
        let root_str = clean_path(project_dir);
        let root = if !root_str.is_empty() && Path::new(&root_str).is_dir() {
            PathBuf::from(root_str)
        } else {
            let detected = detect_project_root();
            if !detected.is_empty() {
                PathBuf::from(detected)
            } else {
                std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
            }
        };
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(root.join("error.log"))
        {
            let _ = writeln!(f, "{}", line);
        }
    }
}

#[tauri::command]
fn log_frontend_event(project_dir: String, level: String, component: String, message: String) {
    log_event(&project_dir, &level, &component, &message);
}

fn configure_hidden(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
}

fn build_python_command(project_dir: &str, python_runner: Option<&str>, script_args: &[String]) -> Command {
    let runner = clean_path(python_runner.unwrap_or(""));
    let mut cmd = if runner.is_empty() || runner.eq_ignore_ascii_case("uv") {
        let mut c = Command::new("uv");
        c.arg("run").arg("python");
        c
    } else {
        Command::new(runner)
    };
    let proj = clean_path(project_dir);
    if !proj.is_empty() {
        cmd.current_dir(proj);
    }
    cmd.args(script_args);
    cmd.env("PYTHONIOENCODING", "utf-8");
    cmd.env("PYTHONUNBUFFERED", "1");
    configure_hidden(&mut cmd);
    cmd
}

fn extract_json_payload(stdout: &str) -> Result<serde_json::Value, String> {
    let trimmed = stdout.trim();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return Ok(val);
    }
    // Fallback: locate the last top-level JSON object in mixed stdout
    if let Some(start) = trimmed.rfind("\n{") {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&trimmed[start + 1..]) {
            return Ok(val);
        }
    }
    if let Some(start) = trimmed.find('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&trimmed[start..]) {
            return Ok(val);
        }
    }
    Err(format!("Failed to parse JSON output:\n{}", trimmed))
}

fn step_metric_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\[step\s+(\d+)/(\d+)\]\s+loss=([0-9.eE+-]+)(?:\s+sem=([0-9.eE+-]+))?\s+cb=([0-9.eE+-]+)\s+grad=([0-9.eE+-]+)\s+lr=([0-9.eE+-]+)",
        )
        .expect("valid step metric regex")
    })
}

fn val_metric_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\[val\s+(\d+)/(\d+)\]\s+val_loss=([0-9.eE+-]+)")
            .expect("valid val metric regex")
    })
}

fn prep_progress_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\[prep\s+(\d+)/(\d+)\]\s*(.*)").expect("valid prep progress regex")
    })
}

fn parse_metric_line(line: &str) -> Option<TrainMetricEvent> {
    if let Some(caps) = step_metric_regex().captures(line) {
        return Some(TrainMetricEvent {
            step: caps.get(1)?.as_str().parse().ok()?,
            max_steps: caps.get(2)?.as_str().parse().ok()?,
            loss: caps.get(3)?.as_str().parse().ok(),
            semantic_loss: caps.get(4).and_then(|m| m.as_str().parse().ok()),
            codebook_loss: caps.get(5)?.as_str().parse().ok(),
            grad_norm: caps.get(6)?.as_str().parse().ok(),
            lr: caps.get(7)?.as_str().parse().ok(),
            val_loss: None,
        });
    }
    if let Some(caps) = val_metric_regex().captures(line) {
        return Some(TrainMetricEvent {
            step: caps.get(1)?.as_str().parse().ok()?,
            max_steps: caps.get(2)?.as_str().parse().ok()?,
            loss: None,
            semantic_loss: None,
            codebook_loss: None,
            grad_norm: None,
            lr: None,
            val_loss: caps.get(3)?.as_str().parse().ok(),
        });
    }
    None
}

fn inspect_wav_stats(path: &Path) -> Option<(f64, u32, u16, u16, f64, f64, bool)> {
    let mut reader = hound::WavReader::open(path).ok()?;
    let spec = reader.spec();
    let sr = spec.sample_rate.max(1);
    let ch = spec.channels.max(1);
    let total_samples = reader.len() as f64;
    let duration_s = total_samples / (sr as f64 * ch as f64);

    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    let mut count = 0_u64;
    let mut clipped = false;

    // Stride sampling for fast RMS/peak on long files while still scanning clips accurately
    let max_decode = 2_000_000_u64;
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>().flatten() {
                let v = (s as f64).abs();
                if v >= 0.999 {
                    clipped = true;
                }
                if v > peak {
                    peak = v;
                }
                sum_sq += v * v;
                count += 1;
                if count >= max_decode {
                    break;
                }
            }
        }
        hound::SampleFormat::Int => {
            let scale = ((1_i64 << (spec.bits_per_sample.saturating_sub(1).min(31))) as f64).max(1.0);
            for s in reader.samples::<i32>().flatten() {
                let v = (s as f64).abs() / scale;
                if v >= 0.999 {
                    clipped = true;
                }
                if v > peak {
                    peak = v;
                }
                sum_sq += v * v;
                count += 1;
                if count >= max_decode {
                    break;
                }
            }
        }
    }

    let rms = if count > 0 {
        (sum_sq / count as f64).sqrt()
    } else {
        0.0
    };
    let rms_dbfs = if rms > 1e-9 { 20.0 * rms.log10() } else { -120.0 };
    let peak_dbfs = if peak > 1e-9 { 20.0 * peak.log10() } else { -120.0 };

    Some((
        (duration_s * 1000.0).round() / 1000.0,
        sr,
        ch,
        spec.bits_per_sample,
        (rms_dbfs * 10.0).round() / 10.0,
        (peak_dbfs * 10.0).round() / 10.0,
        clipped,
    ))
}

#[tauri::command]
fn detect_project_root() -> String {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    for start in candidates {
        let mut cur: Option<&Path> = Some(start.as_path());
        for _ in 0..8 {
            if let Some(dir) = cur {
                if dir.join("train_lora.py").is_file() && dir.join("infer_lora.py").is_file() {
                    return dir.to_string_lossy().to_string();
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    String::new()
}

#[tauri::command]
async fn check_environment(
    project_dir: String,
    python_runner: Option<String>,
    gguf_path: Option<String>,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        log_event(&project_dir, "INFO", "check_environment", "Running environment check");
        let mut args = vec!["train_lora.py".to_string(), "check".to_string()];
        if let Some(g) = gguf_path {
            let cleaned = clean_path(&g);
            if !cleaned.is_empty() {
                args.push("--gguf".to_string());
                args.push(cleaned);
            }
        }
        let mut cmd = build_python_command(&project_dir, python_runner.as_deref(), &args);
        let out = cmd.output().map_err(|e| {
            let msg = format!("Failed to launch Python/uv: {}", e);
            log_event(&project_dir, "ERROR", "check_environment", &msg);
            msg
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if let Ok(parsed) = extract_json_payload(&stdout) {
            if parsed.get("supported_platform").and_then(|v| v.as_bool()) == Some(false) {
                log_event(
                    &project_dir,
                    "WARN",
                    "check_environment",
                    "Environment check reported unsupported platform or missing CUDA.",
                );
            } else {
                log_event(&project_dir, "INFO", "check_environment", "Environment check passed.");
            }
            return Ok(parsed);
        }
        let msg = format!(
            "Environment check failed (exit {:?}):\n{}\n{}",
            out.status.code(),
            stdout,
            stderr
        );
        log_event(&project_dir, "ERROR", "check_environment", &msg);
        Err(msg)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn run_inference(req: InferenceRequest) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut args = vec![
            "infer_lora.py".to_string(),
            "--gguf".to_string(),
            clean_path(&req.gguf_path),
            "--text".to_string(),
            req.text,
            "--output".to_string(),
            clean_path(&req.output_path),
            "--device".to_string(),
            req.device.clone(),
            "--voice".to_string(),
            req.voice,
            "--seed".to_string(),
            req.seed.to_string(),
        ];
        if let Some(adapter) = req.adapter_dir {
            let cleaned = clean_path(&adapter);
            if !cleaned.is_empty() {
                args.push("--adapter".to_string());
                args.push(cleaned);
            }
        }
        if let Some(exe) = req.speech_exe {
            let cleaned = clean_path(&exe);
            if !cleaned.is_empty() {
                args.push("--speech-exe".to_string());
                args.push(cleaned);
            }
        }
        if let Some(temp) = req.temperature {
            args.push("--temperature".to_string());
            args.push(temp.to_string());
        }
        if let Some(tk) = req.top_k {
            args.push("--top-k".to_string());
            args.push(tk.to_string());
        }
        if let Some(tp) = req.top_p {
            args.push("--top-p".to_string());
            args.push(tp.to_string());
        }
        if let Some(ms) = req.max_seconds {
            args.push("--max-seconds".to_string());
            args.push(ms.to_string());
        }
        if req.experts_on_cpu {
            args.push("--experts-on-cpu".to_string());
        }

        log_event(
            &req.project_dir,
            "INFO",
            "run_inference",
            &format!("Running inference on device={} seed={}", req.device, req.seed),
        );
        let mut cmd = build_python_command(&req.project_dir, req.python_runner.as_deref(), &args);
        let out = cmd.output().map_err(|e| {
            let msg = format!("Failed to launch inference process: {}", e);
            log_event(&req.project_dir, "ERROR", "run_inference", &msg);
            msg
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if !out.status.success() {
            let msg = format!(
                "Inference failed (exit {:?}):\n{}\n{}",
                out.status.code(),
                stderr.trim(),
                stdout.trim()
            );
            log_event(&req.project_dir, "ERROR", "run_inference", &msg);
            return Err(msg);
        }
        log_event(&req.project_dir, "INFO", "run_inference", "Inference completed.");
        extract_json_payload(&stdout)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn merge_adapter(req: MergeAdapterRequest) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let args = vec![
            "train_lora.py".to_string(),
            "merge".to_string(),
            "--base-gguf".to_string(),
            clean_path(&req.base_gguf),
            "--adapter".to_string(),
            clean_path(&req.adapter_dir),
            "--output-gguf".to_string(),
            clean_path(&req.output_gguf),
        ];
        log_event(&req.project_dir, "INFO", "merge_adapter", "Merging LoRA adapter to GGUF");
        let mut cmd = build_python_command(&req.project_dir, req.python_runner.as_deref(), &args);
        let out = cmd.output().map_err(|e| {
            let msg = format!("Failed to launch merge process: {}", e);
            log_event(&req.project_dir, "ERROR", "merge_adapter", &msg);
            msg
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout).to_string();
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        if !out.status.success() {
            let msg = format!(
                "Merge failed (exit {:?}):\n{}\n{}",
                out.status.code(),
                stderr.trim(),
                stdout.trim()
            );
            log_event(&req.project_dir, "ERROR", "merge_adapter", &msg);
            return Err(msg);
        }
        log_event(&req.project_dir, "INFO", "merge_adapter", "Merge completed.");
        extract_json_payload(&stdout)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn start_training(
    app: AppHandle,
    state: State<'_, TrainingState>,
    req: StartTrainingRequest,
) -> Result<String, String> {
    {
        let guard = state.active_pid.lock().map_err(|e| e.to_string())?;
        if guard.is_some() {
            return Err("A training job is already running.".to_string());
        }
    }

    let out_clean = clean_path(&req.output_dir);
    let proj_clean = clean_path(&req.project_dir);
    let out_dir_path = if Path::new(&out_clean).is_absolute() {
        PathBuf::from(&out_clean)
    } else {
        Path::new(&proj_clean).join(&out_clean)
    };
    fs::create_dir_all(&out_dir_path)
        .map_err(|e| format!("Failed to create output directory: {}", e))?;
    let cfg_path = out_dir_path.join(".gui_run_config.yaml");
    fs::write(&cfg_path, req.config_yaml.as_bytes())
        .map_err(|e| format!("Failed to write temporary training config: {}", e))?;

    let args = vec![
        "train_lora.py".to_string(),
        "train".to_string(),
        "--config".to_string(),
        cfg_path.to_string_lossy().to_string(),
    ];
    let mut cmd = build_python_command(&req.project_dir, req.python_runner.as_deref(), &args);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start training process: {}", e))?;
    let pid = child.id();

    {
        let mut guard = state.active_pid.lock().map_err(|e| e.to_string())?;
        *guard = Some(pid);
    }

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let app_out = app.clone();
    let app_err = app.clone();
    let app_done = app.clone();
    let pid_arc = Arc::clone(&state.active_pid);
    let out_dir_str = out_dir_path.to_string_lossy().to_string();

    if let Some(out_stream) = stdout {
        thread::spawn(move || {
            let reader = BufReader::new(out_stream);
            for line in reader.lines().map_while(Result::ok) {
                if let Some(metric) = parse_metric_line(&line) {
                    let _ = app_out.emit("train-metric", metric);
                }
                let _ = app_out.emit(
                    "train-log",
                    TrainLogEvent {
                        stream: "stdout".to_string(),
                        line,
                    },
                );
            }
        });
    }

    if let Some(err_stream) = stderr {
        thread::spawn(move || {
            let reader = BufReader::new(err_stream);
            for line in reader.lines().map_while(Result::ok) {
                let _ = app_err.emit(
                    "train-log",
                    TrainLogEvent {
                        stream: "stderr".to_string(),
                        line,
                    },
                );
            }
        });
    }

    let proj_for_done = req.project_dir.clone();
    log_event(
        &req.project_dir,
        "INFO",
        "start_training",
        &format!("Started training process pid={} output_dir={}", pid, out_dir_str),
    );
    thread::spawn(move || {
        let status = child.wait();
        let was_cleared = {
            if let Ok(mut guard) = pid_arc.lock() {
                let cleared = guard.is_none();
                *guard = None;
                cleared
            } else {
                false
            }
        };
        let (success, code) = match status {
            Ok(s) => (s.success(), s.code().unwrap_or(-1)),
            Err(_) => (false, -1),
        };
        if was_cleared {
            log_event(&proj_for_done, "WARN", "training", "Training stopped by user.");
        } else if success {
            log_event(&proj_for_done, "INFO", "training", "Training completed successfully.");
        } else {
            log_event(
                &proj_for_done,
                "ERROR",
                "training",
                &format!("Training process exited with non-zero code {}", code),
            );
        }
        let _ = app_done.emit(
            "train-finished",
            TrainFinishedEvent {
                success,
                exit_code: code,
                output_dir: out_dir_str,
                stopped: was_cleared,
            },
        );
    });

    Ok(cfg_path.to_string_lossy().to_string())
}

#[tauri::command]
fn stop_training(state: State<'_, TrainingState>) -> Result<bool, String> {
    let pid_opt = {
        let mut guard = state.active_pid.lock().map_err(|e| e.to_string())?;
        guard.take()
    };
    if let Some(pid) = pid_opt {
        #[cfg(windows)]
        {
            let mut killer = Command::new("taskkill");
            killer.args(["/PID", &pid.to_string(), "/T", "/F"]);
            configure_hidden(&mut killer);
            let _ = killer.status();
        }
        #[cfg(not(windows))]
        {
            let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).status();
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

#[tauri::command]
fn is_training_running(state: State<'_, TrainingState>) -> bool {
    state
        .active_pid
        .lock()
        .map(|g| g.is_some())
        .unwrap_or(false)
}

#[tauri::command]
fn start_dataset_prep(
    app: AppHandle,
    state: State<'_, PrepState>,
    req: StartPrepRequest,
) -> Result<(), String> {
    {
        let guard = state.active_pid.lock().map_err(|e| e.to_string())?;
        if guard.is_some() {
            return Err("A dataset preprocessing job is already running.".to_string());
        }
    }

    let mut args = vec!["dataset_prep.py".to_string()];
    if req.mode == "transcribe" {
        args.push("transcribe".to_string());
        args.push("--input".to_string());
        args.push(clean_path(&req.input_path));
        if let Some(om) = req.output_manifest.as_deref() {
            let cleaned = clean_path(om);
            if !cleaned.is_empty() {
                args.push("--output-manifest".to_string());
                args.push(cleaned);
            }
        }
        if req.overwrite {
            args.push("--overwrite".to_string());
        }
    } else {
        args.push("pipeline".to_string());
        args.push("--input".to_string());
        args.push(clean_path(&req.input_path));
        let out_dir = req
            .output_dir
            .as_deref()
            .map(clean_path)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "Output directory is required for preprocessing pipeline.".to_string())?;
        args.push("--output-dir".to_string());
        args.push(out_dir);
        args.push("--target-sr".to_string());
        args.push(req.target_sr.to_string());
        args.push(if req.split_silence {
            "--split-silence".to_string()
        } else {
            "--no-split-silence".to_string()
        });
        args.push(if req.trim_silence {
            "--trim-silence".to_string()
        } else {
            "--no-trim-silence".to_string()
        });
        args.push("--silence-db".to_string());
        args.push(req.silence_db.to_string());
        args.push("--min-silence-ms".to_string());
        args.push(req.min_silence_ms.to_string());
        args.push("--keep-silence-ms".to_string());
        args.push(req.keep_silence_ms.to_string());
        args.push("--min-duration-s".to_string());
        args.push(req.min_duration_s.to_string());
        args.push("--max-duration-s".to_string());
        args.push(req.max_duration_s.to_string());
        args.push(if req.normalize {
            "--normalize".to_string()
        } else {
            "--no-normalize".to_string()
        });
        args.push("--target-rms-dbfs".to_string());
        args.push(req.target_rms_dbfs.to_string());
        args.push("--peak-ceiling-dbfs".to_string());
        args.push(req.peak_ceiling_dbfs.to_string());
        args.push("--highpass-hz".to_string());
        args.push(req.highpass_hz.to_string());
        args.push(if req.transcribe {
            "--transcribe".to_string()
        } else {
            "--no-transcribe".to_string()
        });
    }

    // Shared faster-whisper options
    args.push("--whisper-model".to_string());
    args.push(req.whisper_model);
    args.push("--language".to_string());
    args.push(req.language);
    args.push("--whisper-device".to_string());
    args.push(req.whisper_device);
    args.push("--compute-type".to_string());
    args.push(req.compute_type);
    args.push("--beam-size".to_string());
    args.push(req.beam_size.to_string());
    if !req.vad_filter {
        args.push("--no-vad-filter".to_string());
    }
    if let Some(prompt) = req.initial_prompt {
        if !prompt.trim().is_empty() {
            args.push("--initial-prompt".to_string());
            args.push(prompt);
        }
    }
    args.push("--speaker".to_string());
    args.push(req.speaker);

    let mut cmd = build_python_command(&req.project_dir, req.python_runner.as_deref(), &args);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch dataset_prep.py: {}", e))?;
    let pid = child.id();

    {
        let mut guard = state.active_pid.lock().map_err(|e| e.to_string())?;
        *guard = Some(pid);
    }

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let app_out = app.clone();
    let app_err = app.clone();
    let app_done = app.clone();
    let pid_arc = Arc::clone(&state.active_pid);
    let stdout_buf = Arc::new(Mutex::new(String::new()));
    let stdout_buf_reader = Arc::clone(&stdout_buf);

    if let Some(out_stream) = stdout {
        thread::spawn(move || {
            let reader = BufReader::new(out_stream);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut buf) = stdout_buf_reader.lock() {
                    buf.push_str(&line);
                    buf.push('\n');
                }
                if let Some(caps) = prep_progress_regex().captures(&line) {
                    if let (Some(c), Some(tot)) = (caps.get(1), caps.get(2)) {
                        if let (Ok(current), Ok(total)) =
                            (c.as_str().parse::<u32>(), tot.as_str().parse::<u32>())
                        {
                            let msg = caps.get(3).map(|m| m.as_str().to_string()).unwrap_or_default();
                            let _ = app_out.emit(
                                "prep-progress",
                                PrepProgressEvent {
                                    current,
                                    total,
                                    message: msg,
                                },
                            );
                        }
                    }
                }
                let _ = app_out.emit(
                    "prep-log",
                    TrainLogEvent {
                        stream: "stdout".to_string(),
                        line,
                    },
                );
            }
        });
    }

    if let Some(err_stream) = stderr {
        thread::spawn(move || {
            let reader = BufReader::new(err_stream);
            for line in reader.lines().map_while(Result::ok) {
                let _ = app_err.emit(
                    "prep-log",
                    TrainLogEvent {
                        stream: "stderr".to_string(),
                        line,
                    },
                );
            }
        });
    }

    let proj_for_prep = req.project_dir.clone();
    log_event(
        &req.project_dir,
        "INFO",
        "dataset_prep",
        &format!("Started dataset_prep pid={} mode={}", pid, req.mode),
    );
    thread::spawn(move || {
        let status = child.wait();
        let was_cleared = {
            if let Ok(mut guard) = pid_arc.lock() {
                let cleared = guard.is_none();
                *guard = None;
                cleared
            } else {
                false
            }
        };
        let (success, code) = match status {
            Ok(s) => (s.success(), s.code().unwrap_or(-1)),
            Err(_) => (false, -1),
        };
        if was_cleared {
            log_event(&proj_for_prep, "WARN", "dataset_prep", "Dataset preprocessing stopped by user.");
        } else if success {
            log_event(&proj_for_prep, "INFO", "dataset_prep", "Dataset preprocessing completed.");
        } else {
            log_event(
                &proj_for_prep,
                "ERROR",
                "dataset_prep",
                &format!("Dataset preprocessing exited with code {}", code),
            );
        }
        let manifest_path = stdout_buf
            .lock()
            .ok()
            .and_then(|raw| extract_json_payload(&raw).ok())
            .and_then(|v| {
                v.get("manifest_path")
                    .and_then(|m| m.as_str())
                    .map(|s| s.to_string())
            });
        let _ = app_done.emit(
            "prep-finished",
            PrepFinishedEvent {
                success,
                exit_code: code,
                stopped: was_cleared,
                manifest_path,
            },
        );
    });

    Ok(())
}

#[tauri::command]
fn stop_dataset_prep(state: State<'_, PrepState>) -> Result<bool, String> {
    let pid_opt = {
        let mut guard = state.active_pid.lock().map_err(|e| e.to_string())?;
        guard.take()
    };
    if let Some(pid) = pid_opt {
        #[cfg(windows)]
        {
            let mut killer = Command::new("taskkill");
            killer.args(["/PID", &pid.to_string(), "/T", "/F"]);
            configure_hidden(&mut killer);
            let _ = killer.status();
        }
        #[cfg(not(windows))]
        {
            let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).status();
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

#[tauri::command]
fn is_prep_running(state: State<'_, PrepState>) -> bool {
    state
        .active_pid
        .lock()
        .map(|g| g.is_some())
        .unwrap_or(false)
}

#[tauri::command]
fn list_adapters(roots: Vec<String>) -> Result<Vec<AdapterInfo>, String> {
    let mut found: Vec<AdapterInfo> = Vec::new();
    let mut seen: HashMap<String, bool> = HashMap::new();

    for root in roots {
        let root_trimmed = clean_path(&root);
        if root_trimmed.is_empty() {
            continue;
        }
        let root_path = Path::new(&root_trimmed);
        if !root_path.exists() {
            continue;
        }
        for entry in WalkDir::new(root_path).max_depth(5).into_iter().flatten() {
            if !entry.file_type().is_file() {
                continue;
            }
            if entry.file_name() != "adapter_meta.json" {
                continue;
            }
            let Some(dir) = entry.path().parent() else {
                continue;
            };
            if !dir.join("adapter_model.safetensors").is_file()
                && !dir.join("drama3_lora.safetensors").is_file()
            {
                continue;
            }
            let canonical = dir.to_string_lossy().to_string();
            if seen.contains_key(&canonical) {
                continue;
            }
            seen.insert(canonical.clone(), true);

            let meta_val: serde_json::Value = fs::read_to_string(entry.path())
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or(serde_json::Value::Null);

            let modified_epoch_s = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            let name = dir
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "adapter".to_string());
            let parent_run = dir
                .parent()
                .and_then(|p| p.file_name())
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();

            let rank = meta_val.get("rank").and_then(|v| v.as_u64());
            let alpha = meta_val.get("alpha").and_then(|v| v.as_f64());
            let split_layer = meta_val.get("split_layer").and_then(|v| v.as_u64());
            let module_count = meta_val
                .get("modules")
                .and_then(|v| v.as_object())
                .map(|m| m.len())
                .or_else(|| {
                    meta_val
                        .get("target_modules")
                        .and_then(|v| v.as_array())
                        .map(|a| a.len())
                });
            let step = meta_val
                .get("step")
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    meta_val
                        .get("extra_metadata")
                        .and_then(|e| e.get("step"))
                        .and_then(|v| v.as_u64())
                });
            let val_loss = meta_val
                .get("val_loss")
                .and_then(|v| v.as_f64())
                .or_else(|| {
                    meta_val
                        .get("extra_metadata")
                        .and_then(|e| e.get("val_loss"))
                        .and_then(|v| v.as_f64())
                });

            found.push(AdapterInfo {
                name,
                path: canonical,
                parent_run,
                rank,
                alpha,
                split_layer,
                module_count,
                step,
                val_loss,
                modified_epoch_s,
            });
        }
    }

    found.sort_by(|a, b| b.modified_epoch_s.cmp(&a.modified_epoch_s));
    Ok(found)
}

fn load_folder_transcript_map(folder: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    // 1. Parse metadata.csv (pipe-delimited LJSpeech or comma-delimited)
    let meta_csv = folder.join("metadata.csv");
    if let Ok(content) = fs::read_to_string(&meta_csv) {
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((k, rest)) = trimmed.split_once('|') {
                let text = rest.split('|').next().unwrap_or(rest).trim();
                let key = Path::new(k.trim())
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_lowercase())
                    .unwrap_or_else(|| k.trim().to_lowercase());
                if !key.is_empty() && !text.is_empty() {
                    map.insert(key, text.to_string());
                }
            } else if let Some((k, rest)) = trimmed.split_once(',') {
                let key = Path::new(k.trim().trim_matches('"'))
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                let text = rest.trim().trim_matches('"');
                if !key.is_empty() && !text.is_empty() && key != "audio" && key != "file" {
                    map.insert(key, text.to_string());
                }
            }
        }
    }
    map
}

#[tauri::command]
async fn scan_wav_folder(folder_path: String) -> Result<Vec<DatasetItem>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let root = PathBuf::from(&folder_path);
        if !root.is_dir() {
            return Err(format!("Folder does not exist: {}", folder_path));
        }
        let csv_map = load_folder_transcript_map(&root);
        let mut wav_paths: Vec<PathBuf> = WalkDir::new(&root)
            .max_depth(4)
            .into_iter()
            .flatten()
            .filter(|e| {
                e.file_type().is_file()
                    && e.path()
                        .extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case("wav"))
                        .unwrap_or(false)
            })
            .map(|e| e.into_path())
            .collect();
        wav_paths.sort();

        let mut items = Vec::with_capacity(wav_paths.len());
        for (idx, wav) in wav_paths.into_iter().enumerate() {
            let file_name = wav
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let stem_lower = wav
                .file_stem()
                .map(|s| s.to_string_lossy().to_lowercase())
                .unwrap_or_default();

            // Priority: sibling .txt -> metadata.csv
            let mut text = String::new();
            let txt_sibling = wav.with_extension("txt");
            if let Ok(t) = fs::read_to_string(&txt_sibling) {
                text = t.trim().to_string();
            } else if let Some(t) = csv_map.get(&stem_lower) {
                text = t.clone();
            }

            let stats = inspect_wav_stats(&wav);
            let (duration_s, sr, ch, bps, rms_dbfs, peak_dbfs, clipped, missing_file) = match stats
            {
                Some((d, sr, ch, bps, rms, pk, cl)) => (d, sr, ch, bps, rms, pk, cl, false),
                None => (0.0, 0, 0, 0, -120.0, -120.0, false, true),
            };

            items.push(DatasetItem {
                id: format!("clip-{:04}", idx + 1),
                audio: wav.to_string_lossy().to_string(),
                file_name,
                text,
                speaker: "0".to_string(),
                duration_s,
                sample_rate: sr,
                channels: ch,
                bits_per_sample: bps,
                rms_dbfs,
                peak_dbfs,
                clipped,
                missing_file,
                selected: true,
            });
        }
        Ok(items)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn load_manifest(path: String) -> Result<Vec<DatasetItem>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let manifest_path = PathBuf::from(&path);
        let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
        let content = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("Failed to read manifest: {}", e))?;

        let mut items = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("Invalid JSON on line {}: {}", idx + 1, e))?;
            let raw_audio = val
                .get("audio")
                .or_else(|| val.get("audio_path"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let text = val
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let speaker = val
                .get("speaker")
                .map(|v| {
                    v.as_str()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| v.to_string())
                })
                .unwrap_or_else(|| "0".to_string());

            let resolved = if Path::new(&raw_audio).is_absolute() {
                PathBuf::from(&raw_audio)
            } else {
                base_dir.join(&raw_audio)
            };
            let file_name = resolved
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| raw_audio.clone());
            let stats = inspect_wav_stats(&resolved);
            let (duration_s, sr, ch, bps, rms_dbfs, peak_dbfs, clipped, missing_file) = match stats
            {
                Some((d, sr, ch, bps, rms, pk, cl)) => (d, sr, ch, bps, rms, pk, cl, false),
                None => (0.0, 0, 0, 0, -120.0, -120.0, false, true),
            };

            items.push(DatasetItem {
                id: format!("row-{:04}", idx + 1),
                audio: resolved.to_string_lossy().to_string(),
                file_name,
                text,
                speaker,
                duration_s,
                sample_rate: sr,
                channels: ch,
                bits_per_sample: bps,
                rms_dbfs,
                peak_dbfs,
                clipped,
                missing_file,
                selected: true,
            });
        }
        Ok(items)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn save_manifest(path: String, items: Vec<ManifestWriteItem>) -> Result<usize, String> {
    let dest = PathBuf::from(&path);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create parent dir: {}", e))?;
    }
    let mut file = File::create(&dest).map_err(|e| format!("Failed to create manifest: {}", e))?;
    let mut count = 0usize;
    for item in items {
        let obj = serde_json::json!({
            "audio": item.audio,
            "text": item.text,
            "speaker": item.speaker,
        });
        writeln!(file, "{}", obj).map_err(|e| format!("Failed to write manifest row: {}", e))?;
        count += 1;
    }
    Ok(count)
}

#[tauri::command]
async fn read_audio_base64(path: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let bytes = fs::read(&path).map_err(|e| format!("Failed to read audio '{}': {}", path, e))?;
        Ok(BASE64.encode(&bytes))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn read_text_file(path: String) -> Result<String, String> {
    fs::read_to_string(&path).map_err(|e| format!("Failed to read '{}': {}", path, e))
}

#[tauri::command]
fn write_text_file(path: String, content: String) -> Result<(), String> {
    let dest = PathBuf::from(&path);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create parent dir: {}", e))?;
    }
    fs::write(&dest, content.as_bytes()).map_err(|e| format!("Failed to write '{}': {}", path, e))
}

#[tauri::command]
fn reveal_in_explorer(path: String) -> Result<(), String> {
    #[cfg(windows)]
    {
        Command::new("explorer")
            .arg(format!("/select,{}", path))
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {}", e))?;
    }
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(TrainingState::default())
        .manage(PrepState::default())
        .invoke_handler(tauri::generate_handler![
            detect_project_root,
            log_frontend_event,
            check_environment,
            run_inference,
            merge_adapter,
            start_training,
            stop_training,
            is_training_running,
            start_dataset_prep,
            stop_dataset_prep,
            is_prep_running,
            list_adapters,
            scan_wav_folder,
            load_manifest,
            save_manifest,
            read_audio_base64,
            read_text_file,
            write_text_file,
            reveal_in_explorer,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Drama-3 LoRA Studio");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_step_metric_with_semantic() {
        let line = "[step   20/1000] loss=5.4321 sem=2.1234 cb=3.3087 grad=1.234 lr=1.60e-05";
        let m = parse_metric_line(line).expect("should parse step metric");
        assert_eq!(m.step, 20);
        assert_eq!(m.max_steps, 1000);
        assert!((m.loss.unwrap() - 5.4321).abs() < 1e-6);
        assert!((m.semantic_loss.unwrap() - 2.1234).abs() < 1e-6);
        assert!((m.codebook_loss.unwrap() - 3.3087).abs() < 1e-6);
        assert!((m.grad_norm.unwrap() - 1.234).abs() < 1e-6);
        assert!((m.lr.unwrap() - 1.6e-5).abs() < 1e-9);
    }

    #[test]
    fn parses_step_metric_without_semantic() {
        let line = "[step    1/200] loss=4.1000 cb=4.1000 grad=0.880 lr=4.00e-05";
        let m = parse_metric_line(line).expect("should parse AD-only metric");
        assert_eq!(m.step, 1);
        assert_eq!(m.max_steps, 200);
        assert!(m.semantic_loss.is_none());
        assert!((m.codebook_loss.unwrap() - 4.1).abs() < 1e-6);
    }

    #[test]
    fn parses_val_metric() {
        let line = "[val    200/1000] val_loss=3.8765";
        let m = parse_metric_line(line).expect("should parse val metric");
        assert_eq!(m.step, 200);
        assert_eq!(m.max_steps, 1000);
        assert!((m.val_loss.unwrap() - 3.8765).abs() < 1e-6);
    }

    #[test]
    fn logs_only_warn_and_error_to_error_log() {
        let tmp = std::env::temp_dir().join(format!(
            "drama3_log_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let dir_str = tmp.to_string_lossy().to_string();
        log_event(&dir_str, "INFO", "test", "info_should_not_appear");
        log_event(&dir_str, "WARN", "test", "warn_should_appear");
        log_event(&dir_str, "ERROR", "test", "error_should_appear");

        let content = fs::read_to_string(tmp.join("error.log")).expect("error.log created");
        assert!(!content.contains("info_should_not_appear"));
        assert!(content.contains("[WARN] [test] warn_should_appear"));
        assert!(content.contains("[ERROR] [test] error_should_appear"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
