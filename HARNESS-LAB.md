# MADAR AI Harness Lab (research only)

Upstream: [DeepSeek Harness, reviewed commit 841f76d3c51966375ebed9b25512ebce4ac02079](https://github.com/deepseek-ai/deepseek-harness/tree/841f76d3c51966375ebed9b25512ebce4ac02079), MIT. SDK/runtime distribution candidate pinned separately to 0.2.3a3 (PyPI prerelease dated 2026-12-02); no claim of byte-for-byte correspondence to reviewed commit. See upstream [SDK documentation](https://github.com/deepseek-ai/deepseek-harness/blob/841f76d3c51966375ebed9b25512ebce4ac02079/python/sdk/README.md) and [safety notice](https://github.com/deepseek-ai/deepseek-harness/blob/841f76d3c51966375ebed9b25512ebce4ac02079/SAFETY.md).

## Scope
A Python adapter for two independent image-input sessions, literal transcription, spatial-relationship reinspection, strict JSON response parsing, conservative disagreement abstention, and evaluation under the existing limited normalization. Same-model agreement is not independent evidence of correctness. The adapter handles formula crops, not full-page Arabic text, diagrams, PDF conversion or grading. No production integration. No confidence or accuracy claims.

## Free contract test
```sh
python harness_lab.py selftest
```
No API, dependencies, student data or SDK installation. The stub returns predetermined responses; this tests the interface and evaluator only. Public-repository standard CPU CI performs these tests with read-only GitHub permissions, no secrets, no paid runner and no artifacts.

## Optional future live test — disabled by default
Do not run on the MADAR host, workstation containing credentials, or with any student data. The upstream runtime can execute commands even in sdk-minimal; fresh homes are not a security sandbox. Before live use, review the SDK/runtime and dependencies and run in a disposable non-root container or VM with no host mounts, no other secrets, restricted network egress to the explicitly authorized model endpoint, CPU/memory/time limits and explicit budget. Do not grant automatic tool permissions or expose the runtime to the internet. The adapter's prompt is not a security control. Review provider privacy terms. Delete temporary runtime homes and outputs on teardown. This lab does not implement or verify that isolation; live runs are HOLD until it exists.

Pinned direct dependencies (not a fully hash-locked transitive environment): `deepseek-harness-sdk==0.2.3a3` and `deepseek-harness-runtime-bin==0.2.3a3`. Install only after review. The live adapter requires explicit MADAR_HARNESS_LIVE=1, DEEPSEEK_API_KEY, and MADAR_HARNESS_MODEL (a provider model verified to accept image input); no key is included. Model requests may incur charges and the SDK's per-request output cap does not guarantee a total budget. No API request is authorized by this lab PR.

Use only generated public benchmark images from the existing adaptive_benchmark.py generate command, never personal photos or scans. For a future authorized experiment, infer accepts a root with images/ and a new output path; use --limit 54 for the full existing 54-image benchmark. A partial smoke run cannot be compared to the complete benchmark. Evaluate accepts truth.json and predictions JSON separately and rejects incomplete manifests. Ground truth is not sent to the inference function. Report correct, wrong, abstained, coverage, exact accuracy over all samples and accepted-only accuracy by category. Compare with the existing baseline 21/54 and three-view 20/54 in README.md; report scope, latency, costs, and limitations. Full-page OCR, symbol graph, Arabic layout and geometry reconstruction require separate development. For classroom release, require representative independent consented validation and teacher review. A 99% target is not an established result.

Current status: adapter and contract tests only; real SDK installation, model inference, full-page recognition, PDF output, security isolation and staging integration have not been verified. No deployment authorized.
