# Turns on this project's Rust and Python for the current terminal only.
# Usage:  . .\activate.ps1      (note the leading dot)
$root = $PSScriptRoot
$env:RUSTUP_HOME = "$root\.rust\rustup"
$env:CARGO_HOME = "$root\.rust\cargo"
$env:CARGO_TARGET_DIR = "$root\.rust\target"
$env:PIP_CACHE_DIR = "$root\.pip-cache"
if (($env:Path -split ';') -notcontains "$root\.rust\cargo\bin") {
    $env:Path = "$root\.rust\cargo\bin;$env:Path"
}
. "$root\.venv\Scripts\Activate.ps1"
