## Summary

<!-- Concise summary of the change and its motivation. -->

## Verification Checklist

- [ ] `python3 scripts/check_arch.py` passes
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes
- [ ] `cargo test --workspace` passes
- [ ] `pnpm openapi:sync` run and `packages/sdk` updated without drift (if HTTP endpoints or DTOs changed)
- [ ] `pnpm exec biome check apps packages` and `pnpm -r typecheck` pass (if frontend or SDK files changed)
- [ ] `prism doctor` / hardware verification notes included below (when touching HAL, backends, or packaging)

## Hardware & `prism doctor` Notes

<!-- Target OS/arch, GPU/driver, and `prism doctor` output or test scope if applicable. -->
