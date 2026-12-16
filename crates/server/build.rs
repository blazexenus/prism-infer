fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(feature = "embed-web-ui")]
    {
        println!("cargo:rerun-if-changed=../../apps/web/dist");
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let index_html = manifest_dir.join("../../apps/web/dist/index.html");
        let missing_or_placeholder = !index_html.is_file()
            || std::fs::read_to_string(&index_html)
                .map_or(true, |html| html.contains("Prism Infer Desktop Placeholder"));
        assert!(
            !missing_or_placeholder,
            "apps/web/dist is missing or contains a dev placeholder; run `pnpm --filter @prism-infer/web build` before enabling `prism-server/embed-web-ui`"
        );
    }
}
