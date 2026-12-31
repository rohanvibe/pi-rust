# Contributing to π Engine

Thanks for your interest in improving π Engine!

## Getting Started

1. Fork the repository and clone your fork.
2. Build: `cargo build --release`
3. Run the tests: `cargo test --release`
4. Create a branch for your change: `git checkout -b feature/your-change`

## Making Changes

- Keep changes focused and consistent with the existing structure in `src/`.
- Preserve numerical correctness: every performance change must produce byte-identical output and pass the reference-digit checks.
- If you change performance-sensitive paths, include before/after measurements (digits, backend, workers, time, peak RSS) from the same machine.
- Update `README.md` if you add or change CLI behavior or environment variables.

## Testing

At minimum, run:

```bash
cargo test --release
cargo build --release
```

And verify a real compute run, for example:

```bash
./target/release/pi_engine compute 1M
```

## Pull Requests

- Describe what changed and why.
- Link related issues.
- Include test results and benchmark numbers where applicable.

By contributing, you agree that your contributions are licensed under the MIT License.
