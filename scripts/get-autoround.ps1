# A model with AutoRound INT4 experts, made ready for inferzero in one step:
#   powershell -File scripts\get-autoround.ps1 [-Key flash-ar4|qwen4-ar4|qwen4-ar4-intel] [-DeleteSource] [-Yes]
#     (or: setup -Models flash-ar4 / setup -Models qwen4-ar4)
# flash-ar4 (the default): Qwen3.8 Flash Next with Intel's AutoRound INT4 experts (pull request #22);
# qwen4-ar4 (2026-12-10): Qwen4 35B-A3B with urakozz's AutoRound INT4 experts in groups of 64 (AR4_64), experimental.
# The checkpoints are safetensors, not GGUF, so they are imported:
#   1. the AutoRound checkpoint's expert shards (flash-ar4 ~78 GB, qwen4-ar4 ~20 GB, at the revision the importer
#      checks; shards without experts are not downloaded) and the model-info.json its checks read (each file's size
#      and SHA-256, from the API);
#   2. bin\import_autoround_experts.exe (tools\import_autoround_experts.cpp): their INT4 experts into the AR4 expert file
#      (flash-ar4 ~64 GB, qwen4-ar4 ~18 GB), every code and scale checked;
#   3. Unsloth's GGUF for everything but the experts, and its image projector (flash-ar4: UD-Q4_K_XL, ~111 GB, 4 parts;
#      qwen4-ar4: UD-IQ4_XS, ~17 GB, 2 parts);
#   4. bin\import_autoround_pack.exe: the package GGUF next to the expert file, in
#      %USERPROFILE%\.inferzero\zero\models\<name>\, where the server lists it (shortcuts flash-ar4, precise mode on by
#      itself, and qwen4-ar4, either mode).
# Afterwards the AutoRound shards are no longer needed: deleted when you agree at the prompt (-DeleteSource: without
# asking; -Yes alone keeps them). The Unsloth GGUF stays (its own model). Disk for flash-ar4: ~78 GB of shards + 64 GB
# expert file + 111 GB UD-Q4_K_XL + 32 GB package = ~290 GB at the most, ~207 GB once the shards are deleted.
# The steps are Install-AutoRound in scripts\autoround.ps1, which setup.ps1 dot-sources too. This file is the command
# only: dot-sourced, its param block would set the caller's own $DeleteSource / $Yes (dot-source autoround.ps1).
param([string]$Key = "flash-ar4", [switch]$DeleteSource, [switch]$Yes)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "autoround.ps1")

if ($MyInvocation.InvocationName -ne ".") {
  $null = Install-AutoRound $Key -DeleteSource:$DeleteSource -Yes:$Yes
}
