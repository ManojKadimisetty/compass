fn main() {
    // every Compass command gets a permission, so each window is allowed only the commands its capability lists
    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(tauri_build::AppManifest::new().commands(&[
        "agent_open", "agent_run", "agent_back", "agent_close", "agent_result",
        "cowork_pick", "cowork_folder", "cowork_forget", "cowork_list", "cowork_read", "cowork_write", "cowork_search",
    ])))
    .expect("failed to run tauri-build");
}
