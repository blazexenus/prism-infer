fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=tauri.conf.json");
    println!("cargo:rerun-if-changed=capabilities/default.json");

    #[cfg(feature = "desktop-shell")]
    {
        println!("cargo:rerun-if-changed=../web/dist");
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dist_dir = manifest_dir.join("../web/dist");
        let index_html = dist_dir.join("index.html");
        let profile = std::env::vars_os()
            .find_map(|(k, v)| (k == "PROFILE").then(|| v.to_string_lossy().into_owned()))
            .unwrap_or_default();

        if profile == "release" {
            let missing_or_placeholder = !index_html.is_file()
                || std::fs::read_to_string(&index_html)
                    .map_or(true, |html| html.contains("Prism Infer Desktop Placeholder"));
            assert!(
                !missing_or_placeholder,
                "apps/web/dist is missing or contains a dev placeholder; run `pnpm --filter @prism-infer/web build` before building release prism-desktop"
            );
        } else if !index_html.exists() {
            let _ = std::fs::create_dir_all(&dist_dir);
            let _ = std::fs::write(
                &index_html,
                "<!doctype html><html><head><meta charset=\"utf-8\"><title>Prism Infer</title></head><body>Prism Infer Desktop Placeholder</body></html>\n",
            );
        }
        tauri_build::build();
    }
}
