# Contributing

Bug reports, questions, datasets that calibrate badly and pull requests are
all welcome.

## Reporting a problem

Open an [issue](https://github.com/VitalyVorobyev/calibration-rs/issues/new/choose).
For a wrong or failed calibration, the most useful things are:

- the version, and how you run it (Rust, Python, `vcal` or Calibration Studio);
- the manifest (`dataset.toml`) and any configuration;
- the whole output or error message, and `quality.json` or the page of
  `vcal run --report`, if the run finished;
- an image or two, if you may share them: issues are public.

## Building and testing

You need the Rust toolchain (the minimum version is `rust-version` in
`Cargo.toml`) and a C compiler. Sample images in `data/` are stored with
[Git LFS](https://git-lfs.com).

```bash
git clone https://github.com/VitalyVorobyev/calibration-rs
cd calibration-rs
cargo test --workspace --all-features
```

The Python package, in a virtual environment:

```bash
pip install maturin numpy
maturin develop -m crates/vision-calibration-py/Cargo.toml
python -m unittest discover -s crates/vision-calibration-py/tests -p "test_*.py"
```

The book is `mdbook build book`, with
[mdBook](https://rust-lang.github.io/mdBook/) and `mdbook-katex`. The
calibration on its page "Calibrating in the Browser" needs the WebAssembly
module, built first with [wasm-pack](https://github.com/wasm-bindgen/wasm-pack):

```bash
wasm-pack build crates/vision-calibration-wasm --target web --profile wasm \
  --no-pack --no-typescript --out-dir ../../book/src/wasm
```

Calibration Studio is built with [bun](https://bun.sh); its guide is
[`apps/studio/DEVELOPING.md`](apps/studio/DEVELOPING.md).

## Pull requests

- For anything larger than a fix, open an issue first, so that the design is
  settled before you write it. The public API and the JSON schemas are stable:
  a change has to be additive.
- Keep one focused change per pull request, with its tests, its documentation
  and a line in [`CHANGELOG.md`](CHANGELOG.md) under `[Unreleased]`.
- Before you push, run at least:

  ```bash
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets --all-features -- -D warnings
  cargo test --workspace --all-features
  cargo xtask check-docs
  ```

[`AGENTS.md`](AGENTS.md) has the full rules, for people as much as for agents:
how the crates are layered, the coding conventions, every check CI runs and
what a new algorithm has to be tested against. [`docs/`](docs/README.md) holds
the design decisions and the roadmap.

Contributions are accepted under the [MIT License](LICENSE).
