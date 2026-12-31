# Builds the engine and runs every test.   . .\activate.ps1; .\test.ps1
$root = $PSScriptRoot
cargo test --release --manifest-path "$root\Cargo.toml"; if ($LASTEXITCODE) { exit 1 }
maturin develop --release -q -m "$root\crates\hex-py\Cargo.toml"; if ($LASTEXITCODE) { exit 1 }
python -m pytest -q "$root\tests"; exit $LASTEXITCODE
