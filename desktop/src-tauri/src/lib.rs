// Compass Desktop: a window around the Compass website, with the model and knowledge carried inside the app,
// so it runs offline. Adds two things the website can't do:
//  - a browser agent: a "Compass Browser" window that Compass can read, click, type and scroll in when you ask;
//  - co-work: reading, searching and writing files inside ONE folder you choose (it never deletes anything).
// Nothing is sent anywhere except the pages you open and the search words in Online mode.
use serde::Serialize;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use tauri::{AppHandle, Emitter, Manager, State, WebviewUrl, WebviewWindow, WebviewWindowBuilder};
use tauri_plugin_dialog::DialogExt;

const AGENT_JS: &str = include_str!("agent.js");

// ---------------- browser agent ----------------
#[tauri::command]
async fn agent_open(app: AppHandle, url: String) -> Result<(), String> {
    let u: tauri::Url = url.parse().map_err(|_| "That isn't a web address.".to_string())?;
    if u.scheme() != "https" && u.scheme() != "http" {
        return Err("Only web addresses (http or https) can be opened.".into());
    }
    if let Some(w) = app.get_webview_window("agent") {
        w.navigate(u).map_err(|e| e.to_string())?;
        let _ = w.show();
        let _ = w.set_focus();
        return Ok(());
    }
    WebviewWindowBuilder::new(&app, "agent", WebviewUrl::External(u))
        .title("Compass Browser")
        .inner_size(1200.0, 820.0)
        .initialization_script(AGENT_JS)
        .build()
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[tauri::command]
fn agent_run(app: AppHandle, id: String, action: String, args: String) -> Result<(), String> {
    let w = app.get_webview_window("agent").ok_or("The Compass Browser isn't open. Say \"open\" and a website first.")?;
    let js = format!(
        "window.__compassAgent ? window.__compassAgent.run({}, {}, {}) : window.__TAURI_INTERNALS__.invoke('agent_result', {{ id: {}, data: JSON.stringify({{ error: 'The page is still loading. Try again in a moment.' }}) }})",
        serde_json::to_string(&id).unwrap(),
        serde_json::to_string(&action).unwrap(),
        serde_json::to_string(&args).unwrap(),
        serde_json::to_string(&id).unwrap()
    );
    w.eval(&js).map_err(|e| e.to_string())
}

#[tauri::command]
fn agent_back(app: AppHandle) -> Result<(), String> {
    let w = app.get_webview_window("agent").ok_or("The Compass Browser isn't open.")?;
    w.eval("history.back()").map_err(|e| e.to_string())
}

#[tauri::command]
fn agent_close(app: AppHandle) -> Result<(), String> {
    if let Some(w) = app.get_webview_window("agent") {
        w.close().map_err(|e| e.to_string())?;
    }
    Ok(())
}

// the helper inside the browser page reports back here; only the agent window may call it
#[tauri::command]
fn agent_result(app: AppHandle, window: WebviewWindow, id: String, data: String) -> Result<(), String> {
    if window.label() != "agent" {
        return Err("not allowed".into());
    }
    if data.len() > 200_000 {
        return Err("too large".into());
    }
    app.emit_to("main", "agent-result", serde_json::json!({ "id": id, "data": data }))
        .map_err(|e| e.to_string())
}

// ---------------- co-work: one folder the user chose ----------------
struct CoWork(Mutex<Option<PathBuf>>);

fn folder_file(app: &AppHandle) -> Option<PathBuf> {
    app.path().app_config_dir().ok().map(|d| d.join("cowork-folder.txt"))
}

fn root(state: &State<CoWork>) -> Result<PathBuf, String> {
    state.0.lock().unwrap().clone().ok_or_else(|| "Choose a folder first: say \"open folder\".".to_string())
}

// joins a relative path to the chosen folder and refuses anything that would leave it
fn inside(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let rel = Path::new(rel.trim().trim_start_matches(['/', '\\']));
    if rel.components().any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_))) {
        return Err("That path goes outside your chosen folder.".into());
    }
    Ok(root.join(rel))
}

#[derive(Serialize)]
struct Entry {
    name: String,
    dir: bool,
    size: u64,
}

#[tauri::command]
async fn cowork_pick(app: AppHandle, state: State<'_, CoWork>) -> Result<Option<String>, String> {
    let picked = app.dialog().file().set_title("Choose a folder for Compass to work in").blocking_pick_folder();
    let Some(p) = picked else { return Ok(None) };
    let path = p.into_path().map_err(|e| e.to_string())?;
    *state.0.lock().unwrap() = Some(path.clone());
    if let Some(f) = folder_file(&app) {
        let _ = fs::create_dir_all(f.parent().unwrap());
        let _ = fs::write(f, path.to_string_lossy().as_bytes());
    }
    Ok(Some(path.to_string_lossy().into_owned()))
}

#[tauri::command]
fn cowork_folder(state: State<CoWork>) -> Option<String> {
    state.0.lock().unwrap().as_ref().map(|p| p.to_string_lossy().into_owned())
}

#[tauri::command]
fn cowork_forget(app: AppHandle, state: State<CoWork>) {
    *state.0.lock().unwrap() = None;
    if let Some(f) = folder_file(&app) {
        let _ = fs::remove_file(f);
    }
}

#[tauri::command]
fn cowork_list(state: State<CoWork>, sub: String) -> Result<Vec<Entry>, String> {
    let dir = inside(&root(&state)?, &sub)?;
    let mut out = vec![];
    for e in fs::read_dir(&dir).map_err(|e| format!("Couldn't open that folder: {e}"))?.flatten().take(500) {
        let md = e.metadata().ok();
        out.push(Entry {
            name: e.file_name().to_string_lossy().into_owned(),
            dir: md.as_ref().map(|m| m.is_dir()).unwrap_or(false),
            size: md.map(|m| m.len()).unwrap_or(0),
        });
    }
    out.sort_by(|a, b| b.dir.cmp(&a.dir).then(a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    Ok(out)
}

#[tauri::command]
fn cowork_read(state: State<CoWork>, rel: String) -> Result<String, String> {
    let p = inside(&root(&state)?, &rel)?;
    let md = fs::metadata(&p).map_err(|_| format!("I couldn't find \"{rel}\" in your folder."))?;
    if md.is_dir() {
        return Err(format!("\"{rel}\" is a folder, not a file."));
    }
    if md.len() > 3_000_000 {
        return Err("That file is too large to read (over 3 MB).".into());
    }
    let bytes = fs::read(&p).map_err(|e| e.to_string())?;
    if bytes.iter().take(4096).any(|b| *b == 0) {
        return Err("That looks like a binary file (not text), so I can't read it.".into());
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

#[tauri::command]
fn cowork_write(state: State<CoWork>, rel: String, content: String, overwrite: bool) -> Result<String, String> {
    let p = inside(&root(&state)?, &rel)?;
    if p.exists() && !overwrite {
        return Err(format!("\"{rel}\" already exists. Say \"overwrite\" to replace it."));
    }
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::write(&p, content.as_bytes()).map_err(|e| e.to_string())?;
    Ok(p.to_string_lossy().into_owned())
}

#[derive(Serialize)]
struct Hit {
    file: String,
    line: usize,
    text: String,
}

#[tauri::command]
fn cowork_search(state: State<CoWork>, query: String) -> Result<Vec<Hit>, String> {
    let root = root(&state)?;
    let q = query.to_lowercase();
    let mut hits = vec![];
    let mut stack = vec![root.clone()];
    let mut seen = 0;
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_lowercase();
            if name.starts_with('.') || name == "node_modules" {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            seen += 1;
            if seen > 3000 || hits.len() >= 60 {
                return Ok(hits);
            }
            let rel = p.strip_prefix(&root).unwrap_or(&p).to_string_lossy().into_owned();
            if name.contains(&q) {
                hits.push(Hit { file: rel.clone(), line: 0, text: "(file name matches)".into() });
            }
            let Ok(md) = e.metadata() else { continue };
            if md.len() > 1_000_000 {
                continue;
            }
            let Ok(bytes) = fs::read(&p) else { continue };
            if bytes.iter().take(2048).any(|b| *b == 0) {
                continue;
            }
            for (i, line) in String::from_utf8_lossy(&bytes).lines().enumerate() {
                if line.to_lowercase().contains(&q) {
                    hits.push(Hit { file: rel.clone(), line: i + 1, text: line.trim().chars().take(160).collect() });
                    if hits.len() >= 60 {
                        return Ok(hits);
                    }
                }
            }
        }
    }
    Ok(hits)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(CoWork(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();
            if let Some(f) = folder_file(&handle) {
                if let Ok(s) = fs::read_to_string(f) {
                    let p = PathBuf::from(s.trim());
                    if p.is_dir() {
                        *app.state::<CoWork>().0.lock().unwrap() = Some(p);
                    }
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            agent_open, agent_run, agent_back, agent_close, agent_result,
            cowork_pick, cowork_folder, cowork_forget, cowork_list, cowork_read, cowork_write, cowork_search
        ])
        .run(tauri::generate_context!())
        .expect("Compass could not start");
}
