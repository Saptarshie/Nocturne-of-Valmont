mod server;
mod subconscious;

use std::path::PathBuf;
use tauri::Manager;

fn resolve_fast_dir(app: &tauri::App) -> PathBuf {
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = res_dir.join("resources").join("fast");
        if bundled.is_dir() {
            return bundled;
        }
        let flat = res_dir.join("fast");
        if flat.is_dir() {
            return flat;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let local = parent.join("resources").join("fast");
            if local.is_dir() {
                return local;
            }
        }
    }
    PathBuf::from("resources").join("fast")
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let fast_dir = resolve_fast_dir(app);
            let port = tauri::async_runtime::block_on(server::start_local_server(fast_dir))
                .expect("failed to start local Nocturne of Valmont server");
            if let Some(window) = app.get_webview_window("main") {
                let url = format!("http://127.0.0.1:{port}/")
                    .parse()
                    .expect("valid localhost url");
                let _ = window.navigate(url);
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Nocturne of Valmont");
}
