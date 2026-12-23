# LogDx-CI v1.2（`qwen4-max`）

官方基线：real-agent-v1（Claude Sonnet 4.6，raw 日志 + 工具，最多 5 轮），取同一批样本的公布得分。

| 模式 | 样本数 | 平均得分 | 官方基线 | 读到关键行 | 提到关键信号 | 自信但错误 | 未正常完成 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| agent | 35 | 0.740 | 0.688 | 0.979 | 0.856 | 3 | 1 | 40,947 |
| workflow | 35 | 0.642 | 0.688 | 0.660 | 0.704 | 1 | 0 | 14,323 |

| 样本 | 模式 | 得分 | 官方基线 | 分类 | 读到关键行 | 提到关键信号 | 引文属实 | 轮数 | 工具 | 耗时 (ms) | Tokens | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cargo-tokio-001` | agent | 0.80 | 0.40 | 1.00 | 1.00 | 0.50 | 1.00 | 5 | 7 | 29,965 | 40,771 | completed |
| `cargo-tokio-001` | workflow | 0.90 | 0.40 | 1.00 | 0.50 | 0.83 | 1.00 | 1 | 0 | 16,124 | 13,692 | completed |
| `jest-nextjs-001` | agent | 0.35 | 0.24 | 0.00 | 1.00 | 0.50 | 1.00 | 9 | 14 | 50,998 | 89,739 | completed |
| `jest-nextjs-001` | workflow | 0.35 | 0.24 | 0.00 | 0.25 | 0.50 | 1.00 | 1 | 0 | 16,933 | 14,554 | completed |
| `lint-react-001` | agent | 0.78 | 0.68 | 0.50 | 1.00 | 1.00 | 1.00 | 2 | 2 | 9,420 | 7,742 | completed |
| `lint-react-001` | workflow | 0.78 | 0.68 | 0.50 | 1.00 | 1.00 | 1.00 | 1 | 0 | 6,256 | 14,067 | completed |
| `mypy-pandas-001` | agent | 0.77 | 0.83 | 1.00 | 0.80 | 0.80 | 1.00 | 9 | 15 | 44,524 | 92,916 | completed |
| `mypy-pandas-001` | workflow | 0.59 | 0.83 | 1.00 | 0.20 | 0.40 | 1.00 | 1 | 0 | 21,062 | 15,291 | completed |
| `pytest-pandas-001` | agent | 0.95 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 | 10 | 12 | 46,357 | 76,319 | completed |
| `pytest-pandas-001` | workflow | 0.52 | 0.68 | 1.00 | 0.40 | 0.40 | 1.00 | 1 | 0 | 15,237 | 17,886 | completed |
| `actions-terraform-001` | agent | 0.55 | 0.65 | 0.00 | 1.00 | 1.00 | 1.00 | 4 | 4 | 20,255 | 14,674 | completed |
| `actions-terraform-001` | workflow | 0.55 | 0.65 | 0.00 | 0.75 | 1.00 | 1.00 | 1 | 0 | 11,483 | 8,458 | completed |
| `dependabot-cargo-001` | agent | 0.00 | 0.46 | 0.00 | 1.00 | 0.50 | 1.00 | 5 | 5 | 18,353 | 34,783 | completed |
| `dependabot-cargo-001` | workflow | 0.40 | 0.46 | 0.00 | 1.00 | 0.50 | 1.00 | 1 | 0 | 11,426 | 19,632 | completed |
| `docs-transformers-001` | agent | 0.90 | 0.87 | 1.00 | 1.00 | 1.00 | 1.00 | 5 | 6 | 18,918 | 23,776 | completed |
| `docs-transformers-001` | workflow | 0.90 | 0.87 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 10,994 | 12,488 | completed |
| `pushpr-nextjs-001` | agent | 0.90 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 7 | 9 | 29,076 | 55,461 | completed |
| `pushpr-nextjs-001` | workflow | 0.90 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 12,399 | 13,432 | completed |
| `tsc-typescript-001` | agent | 0.96 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 5 | 5 | 19,581 | 23,793 | completed |
| `tsc-typescript-001` | workflow | 0.96 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 14,473 | 13,119 | completed |
| `cleanup-k8s-stress-001` | agent | 0.72 | 0.78 | 1.00 | 1.00 | 0.75 | 1.00 | 3 | 3 | 16,334 | 12,618 | completed |
| `cleanup-k8s-stress-001` | workflow | 0.80 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 16,779 | 6,077 | completed |
| `cleanup-tsc-stress-001` | agent | 0.80 | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 | 3 | 3 | 15,672 | 12,660 | completed |
| `cleanup-tsc-stress-001` | workflow | 0.80 | 0.80 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 14,628 | 6,130 | completed |
| `docbuild-hf-stress-001` | agent | 0.51 | 0.55 | 0.00 | 1.00 | 1.00 | 1.00 | 2 | 1 | 10,724 | 5,959 | completed |
| `docbuild-hf-stress-001` | workflow | 0.51 | 0.55 | 0.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 13,303 | 4,016 | completed |
| `prettier-react-stress-001` | agent | 0.70 | 0.74 | 0.50 | 1.00 | 0.75 | 1.00 | 3 | 3 | 12,374 | 14,098 | completed |
| `prettier-react-stress-001` | workflow | 0.70 | 0.74 | 0.50 | 1.00 | 0.75 | 1.00 | 1 | 0 | 6,247 | 12,185 | completed |
| `pytest-sklearn-stress-001` | agent | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 5 | 5 | 19,053 | 22,965 | completed |
| `pytest-sklearn-stress-001` | workflow | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 17,443 | 19,042 | completed |
| `pytest-sklearn-stress-002` | agent | 0.94 | 0.99 | 1.00 | 1.00 | 0.80 | 1.00 | 5 | 7 | 20,924 | 24,556 | completed |
| `pytest-sklearn-stress-002` | workflow | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 16,046 | 18,928 | completed |
| `moby-buildx-bake-v2-001` | agent | 0.65 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 4 | 6 | 16,747 | 24,696 | completed |
| `moby-buildx-bake-v2-001` | workflow | 0.13 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 | 1 | 0 | 22,589 | 28,111 | completed |
| `pip-pytest-network-github-v2-001` | agent | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 4 | 5 | 19,248 | 21,323 | completed |
| `pip-pytest-network-github-v2-001` | workflow | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 10,076 | 12,631 | completed |
| `pnpm-jest-config-v2-001` | agent | 0.90 | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 | 4 | 5 | 18,456 | 21,682 | completed |
| `pnpm-jest-config-v2-001` | workflow | 0.90 | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 12,926 | 12,940 | completed |
| `biome-pnpm-not-found-v2-001` | agent | 0.80 | 0.11 | 1.00 | 1.00 | 1.00 | 1.00 | 6 | 8 | 25,850 | 45,957 | completed |
| `biome-pnpm-not-found-v2-001` | workflow | 0.51 | 0.11 | 0.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 15,283 | 21,315 | completed |
| `dubbo-samples-test-timeout-batch6-v2-001` | agent | 0.78 | 0.90 | 0.50 | 1.00 | 1.00 | 1.00 | 9 | 12 | 33,261 | 83,973 | completed |
| `dubbo-samples-test-timeout-batch6-v2-001` | workflow | 0.90 | 0.90 | 1.00 | 0.50 | 1.00 | 1.00 | 1 | 0 | 13,699 | 13,933 | completed |
| `gh-cli-go-test-prompter-v2-001` | agent | 0.80 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 7 | 8 | 36,798 | 44,779 | completed |
| `gh-cli-go-test-prompter-v2-001` | workflow | 0.30 | 0.90 | 1.00 | 0.00 | 0.00 | 1.00 | 1 | 0 | 18,581 | 13,945 | completed |
| `go-redis-pubsub-channel-timeout-batch5-v2-001` | agent | 0.62 | 0.63 | 0.00 | 1.00 | 0.57 | 1.00 | 8 | 11 | 33,230 | 76,545 | completed |
| `go-redis-pubsub-channel-timeout-batch5-v2-001` | workflow | 0.05 | 0.63 | 0.00 | 0.00 | 0.00 | 1.00 | 1 | 0 | 15,928 | 13,145 | completed |
| `gradle-projecthealth-batch5-v2-001` | agent | 1.00 | 0.79 | 1.00 | 1.00 | 1.00 | 1.00 | 5 | 6 | 16,954 | 22,331 | completed |
| `gradle-projecthealth-batch5-v2-001` | workflow | 0.50 | 0.79 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 10,060 | 12,729 | completed |
| `hibernate-orm-dbversion-test-batch6-v2-001` | agent | 0.82 | 0.65 | 1.00 | 1.00 | 0.75 | 1.00 | 5 | 6 | 24,706 | 28,609 | completed |
| `hibernate-orm-dbversion-test-batch6-v2-001` | workflow | 0.30 | 0.65 | 1.00 | 0.00 | 0.00 | 1.00 | 1 | 0 | 11,767 | 13,660 | completed |
| `pandas-cpp-xsimd-neon64-v2-001` | agent | 0.90 | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 4 | 4 | 21,552 | 23,249 | completed |
| `pandas-cpp-xsimd-neon64-v2-001` | workflow | 0.90 | 0.89 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 16,036 | 15,315 | completed |
| `pnpm-audit-vuln-ip-address-v2-001` | agent | 0.55 | 0.53 | 0.00 | 1.00 | 1.00 | 1.00 | 3 | 3 | 11,925 | 13,799 | completed |
| `pnpm-audit-vuln-ip-address-v2-001` | workflow | 0.55 | 0.53 | 0.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 14,537 | 10,189 | completed |
| `prettier-jest-snapshot-babel-v2-001` | agent | 0.82 | 0.54 | 1.00 | 1.00 | 0.75 | 1.00 | 8 | 12 | 41,071 | 84,430 | completed |
| `prettier-jest-snapshot-babel-v2-001` | workflow | 0.65 | 0.54 | 1.00 | 0.25 | 0.50 | 1.00 | 1 | 0 | 21,690 | 13,644 | completed |
| `spring-boot-checkformat-batch5-v2-001` | agent | 0.38 | 0.79 | 0.50 | 1.00 | 1.00 | 1.00 | 4 | 4 | 14,738 | 20,566 | completed |
| `spring-boot-checkformat-batch5-v2-001` | workflow | 0.88 | 0.79 | 0.50 | 1.00 | 1.00 | 1.00 | 1 | 0 | 7,241 | 13,440 | completed |
| `airflow-precommit-tsc-middle-v2-001` | agent | 0.00 | 0.18 | 0.00 | 1.00 | 0.00 | — | 10 | 12 | 33,622 | 81,738 | max_turns |
| `airflow-precommit-tsc-middle-v2-001` | workflow | 0.10 | 0.18 | 0.00 | 0.00 | 0.00 | 0.75 | 1 | 0 | 13,193 | 23,208 | completed |
| `argocd-race-conditions-batch5-v2-001` | agent | 0.79 | 0.55 | 1.00 | 0.60 | 0.40 | 1.00 | 6 | 10 | 32,533 | 60,817 | completed |
| `argocd-race-conditions-batch5-v2-001` | workflow | 0.12 | 0.55 | 0.00 | 0.00 | 0.00 | 1.00 | 1 | 0 | 12,298 | 20,058 | completed |
| `cpython-tcl-windows-matrix-v2-001` | agent | 0.50 | 0.79 | 1.00 | 1.00 | 1.00 | 1.00 | 8 | 12 | 52,183 | 78,588 | completed |
| `cpython-tcl-windows-matrix-v2-001` | workflow | 0.62 | 0.79 | 1.00 | 0.00 | 0.25 | 0.89 | 1 | 0 | 19,015 | 14,899 | completed |
| `nodejs-test-debugger-exec-timeout-v2-001` | agent | 1.00 | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 | 6 | 7 | 49,170 | 32,915 | completed |
| `nodejs-test-debugger-exec-timeout-v2-001` | workflow | 1.00 | 0.75 | 1.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 22,808 | 11,575 | completed |
| `numpy-pytest-segfault-argsort-v2-001` | agent | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 8 | 11 | 43,349 | 64,453 | completed |
| `numpy-pytest-segfault-argsort-v2-001` | workflow | 0.65 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 | 1 | 0 | 15,015 | 14,158 | completed |
| `rust-compiletest-wasm-exceptions-asm-v2-001` | agent | 0.96 | 0.76 | 1.00 | 0.88 | 0.88 | 1.00 | 6 | 7 | 27,649 | 49,897 | completed |
| `rust-compiletest-wasm-exceptions-asm-v2-001` | workflow | 0.77 | 0.76 | 1.00 | 0.25 | 0.50 | 1.00 | 1 | 0 | 18,772 | 13,437 | completed |
