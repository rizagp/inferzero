# Install-AutoRound: a model with AutoRound INT4 experts imported from safetensors (pull request #22), the steps that
# scripts\get-autoround.ps1's header describes (the downloads, the import, the disk). Two of them, by -Key:
#   flash-ar4: Qwen3.8 Flash Next with Intel's AutoRound experts (AR4_128), the rest from Unsloth's UD-Q4_K_XL;
#   qwen4-ar4: Qwen4 35B-A3B with urakozz's AutoRound experts in groups of 64 (AR4_64, 2026-12-10), the rest from
#              Unsloth's UD-IQ4_XS (its expert shards and model_extra_tensors, the MTP block's experts; not ple-int8);
#   qwen4-ar4-intel: Qwen4 35B-A3B with Intel's AutoRound (RTN) experts in groups of 128 (AR4_128, 2026-12-10); its MTP
#              block is BF16, so the MTP layer's experts stay UD-IQ4_XS's own (the GGUF comes down before the import).
# Dot-sourced by setup.ps1 (setup -Models flash-ar4 / qwen4-ar4) and scripts\get-autoround.ps1 (on its own). No param
# block and no variable but the $Ar* constants below: a dot-sourced file sets the caller's variables (get-autoround.ps1's
# param block, dot-sourced by setup.ps1, set setup's own -Yes back to false).
. (Join-Path $PSScriptRoot "hf-get.ps1")
. (Join-Path $PSScriptRoot "app-dir.ps1")

$ArRoot = Split-Path $PSScriptRoot  # (the repository: bin\, tools\, build.ps1; not $root, which a caller has)
# (revision: the one tools\import_autoround_experts.cpp's profile checks; gb: the expert shards downloaded and read)
$ArModels = @{
  "flash-ar4" = @{ repo = "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound"; revision = "4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897"
                   q4repo = "unsloth/Qwen3.8-Flash-Next-GGUF"; q4folder = "UD-Q4_K_XL"; mmproj = "mmproj-F16.gguf"
                   name = "Qwen3.8-Flash-Next-AutoRound-INT4"; gb = 78 }
  "qwen4-ar4" = @{ repo = "urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ"; revision = "75250730d420e2bfe6abe0e311fd7f9ee3ec60ce"
                   q4repo = "unsloth/Qwen4-35B-A3B-GGUF"; q4folder = "UD-IQ4_XS"; mmproj = "mmproj-BF16.gguf"
                   name = "Qwen4-35B-A3B-AutoRound-INT4"; gb = 20 }
  # (mtpgguf: the checkpoint has no MTP experts (Intel's MTP block is BF16): layer 40 from the Unsloth GGUF, which then
  #  comes down first)
  "qwen4-ar4-intel" = @{ repo = "intel-ai/Qwen4-35B-A3B-W4A16-AutoRound"; revision = "4cfff8f7c9e6208f679c7a5b2edffae74fe53a35"
                         q4repo = "unsloth/Qwen4-35B-A3B-GGUF"; q4folder = "UD-IQ4_XS"; mmproj = "mmproj-BF16.gguf"
                         name = "Qwen4-35B-A3B-AutoRound-Intel-INT4"; gb = 20; mtpgguf = $true }
}
function Get-AutoRoundModel([string]$Key) {
  $c = $ArModels[$Key]
  if (-not $c) { throw "unknown AutoRound model '$Key' (flash-ar4, qwen4-ar4, qwen4-ar4-intel)" }
  return $c
}

function Get-AutoRoundDir([string]$Key = "flash-ar4") { Join-Path (Get-AppDir) ("zero\models\" + (Get-AutoRoundModel $Key).name) }
function Test-AutoRound([string]$Key = "flash-ar4") {
  $d = Get-AutoRoundDir $Key
  $n = (Get-AutoRoundModel $Key).name
  return (Test-Path (Join-Path $d "$n.gguf")) -and (Test-Path (Join-Path $d "$n.experts"))
}

function Install-AutoRound([string]$Key = "flash-ar4", [switch]$DeleteSource, [switch]$Yes) {
  $c = Get-AutoRoundModel $Key
  $ArRepo = $c.repo; $ArRevision = $c.revision; $Q4Repo = $c.q4repo; $Q4Folder = $c.q4folder; $ArName = $c.name
  $dir = Get-AutoRoundDir $Key
  $gguf = Join-Path $dir "$ArName.gguf"
  $experts = Join-Path $dir "$ArName.experts"
  if (Test-AutoRound $Key) { Write-Host "    $ArName is there: $dir"; return $dir }

  # the importer and the packer: two exes of the package (built here from the sources when missing). No Python
  # (the importer was tools\import_autoround_experts.py until 2026-11-15; the C++ one writes the same file, byte for byte)
  # (the programs' output to the screen, | Out-Host: callers discard this function's output, $null = Install-AutoRound,
  #  and the importer's progress lines went with it)
  $tools = @{}
  foreach ($t in "import_autoround_experts", "import_autoround_pack") {
    $exe = Join-Path $ArRoot "bin\$t.exe"
    if (-not (Test-Path $exe)) {
      Write-Host "    building bin\$t.exe"
      & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ArRoot "build.ps1") "tools\$t.cpp" | Out-Host
      if (-not (Test-Path $exe)) { throw "bin\$t.exe could not be built (it needs Visual Studio's C++ tools, or a package from the releases page)" }
    }
    $tools[$t] = $exe
  }
  $pack = $tools["import_autoround_pack"]
  New-Item -ItemType Directory -Force $dir | Out-Null

  # the Unsloth GGUF (UD-Q4_K_XL / UD-IQ4_XS): the rest of the model; before the import when that reads its MTP layer
  $q4Snap = $null
  $first = $null
  if ($c.mtpgguf -and -not (Test-Path $experts)) {
    Write-Host "    0/4 the rest of the model first (the import reads its MTP layer): $Q4Repo $Q4Folder"
    $q4Snap = Get-HfFiles $Q4Repo @("$Q4Folder/", $c.mmproj)
    $first = @(Get-ChildItem (Join-Path $q4Snap $Q4Folder) -Filter "*-00001-of-*.gguf")[0]
    if (-not $first) { throw "$Q4Repo ${Q4Folder}: its first part was not found in $q4Snap" }
  }

  # 1 + 2: the expert file (skipped when a run before made it)
  $arSnap = $null
  if (-not (Test-Path $experts)) {
    Write-Host "    1/4 the AutoRound checkpoint's experts ($ArRepo at $($ArRevision.Substring(0, 7)))"
    $arSnap = Get-HfFiles $ArRepo @("config.json", "model.safetensors.index.json") -Revision $ArRevision
    # (the shards that hold experts, from the index (Flash Next: shard 16, ~102 GB of other weights, is not needed;
    #  Qwen4: its MTP block's experts are in model_extra_tensors.safetensors, which the pattern takes too)
    #  (a regex, not ConvertFrom-Json: Windows PowerShell's stops at ~2 MB of JSON, the index is 20 MB)
    $index = [IO.File]::ReadAllText((Join-Path $arSnap "model.safetensors.index.json"))
    $shards = @([regex]::Matches($index, '"[^"]*\.mlp\.experts\.[^"]*"\s*:\s*"([^"/\\]+\.safetensors)"') |
        ForEach-Object { $_.Groups[1].Value } | Sort-Object -Unique)
    if (-not $shards) { throw "$ArRepo`: no expert shards found in its index" }
    $null = Get-HfFiles $ArRepo $shards -Revision $ArRevision
    # (model-info.json: each file's size and SHA-256 as the API gives them, which the importer checks every shard against)
    $token = Get-HfToken
    $hdr = @{}
    if ($token) { $hdr.Authorization = "Bearer $token" }
    $info = Invoke-RestMethod "https://huggingface.co/api/models/$ArRepo/revision/$ArRevision`?blobs=true" -Headers $hdr -TimeoutSec 60
    [IO.File]::WriteAllText((Join-Path $arSnap "model-info.json"), ($info | ConvertTo-Json -Depth 20))
    Write-Host "    2/4 importing the INT4 experts into $experts (reads ~$($c.gb) GB, checks every code and scale)"
    $mtpArgs = @()
    if ($c.mtpgguf) { $mtpArgs = @("--mtp-gguf", $first.FullName) }
    & $tools["import_autoround_experts"] $arSnap $experts --experimental-format @mtpArgs | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $experts)) { throw "the expert import failed (run this again: the downloads stay)" }
  } else { Write-Host "    1-2/4 the expert file is there: $experts" }

  # 3 + 4: the rest of the model from the Unsloth GGUF (UD-Q4_K_XL / UD-IQ4_XS), and the package GGUF
  if (-not $first) {
    Write-Host "    3/4 the rest of the model: $Q4Repo $Q4Folder"
    $q4Snap = Get-HfFiles $Q4Repo @("$Q4Folder/", $c.mmproj)
    $first = @(Get-ChildItem (Join-Path $q4Snap $Q4Folder) -Filter "*-00001-of-*.gguf")[0]
    if (-not $first) { throw "$Q4Repo ${Q4Folder}: its first part was not found in $q4Snap" }
  }
  Write-Host "    4/4 the package: $gguf"
  if (Test-Path $gguf) { Remove-Item $gguf }  # (only a package this step wrote: the folder is its own)
  & $pack $first.FullName $gguf "$ArName.experts" $ArRevision
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $gguf)) { throw "writing the package failed" }
  Copy-Item (Join-Path $q4Snap $c.mmproj) (Join-Path $dir $c.mmproj) -Force  # (images)

  # the AutoRound shards: not needed any more
  if ($DeleteSource -or -not $Yes) {
    $arBase = Join-Path (Get-HfHub) ("models--" + ($ArRepo -replace "/", "--"))
    if (-not $arSnap) { $arSnap = Join-Path $arBase "snapshots\$ArRevision" }
    $st = @(Get-ChildItem $arSnap -Filter "*.safetensors" -ErrorAction SilentlyContinue)
    if ($st) {
      # (the files that go: each shard, and for a shard that is a link, huggingface_hub's layout, the blob it points to.
      #  The link's target is relative to the link's own folder (..\..\blobs\<sha>); Remove-Item took it from the
      #  current folder, so the blob stayed and another file could go. Only a file inside this model's blobs folder is
      #  deleted; the size is that of the files removed, a blob's and not its link's 0)
      $blobs = [IO.Path]::GetFullPath((Join-Path $arBase "blobs")).TrimEnd('\') + '\'
      $rm = @()
      foreach ($f in $st) {
        $it = Get-Item -LiteralPath $f.FullName
        $rm += $it
        if ($it.LinkType -eq "SymbolicLink" -and $it.Target) {
          try {
            $t = [IO.Path]::GetFullPath([IO.Path]::Combine($it.DirectoryName, [string]@($it.Target)[0]))
            if ($t.StartsWith($blobs, [StringComparison]::OrdinalIgnoreCase) -and (Test-Path -LiteralPath $t -PathType Leaf) -and
                -not ($rm | Where-Object { $_.FullName -ieq $t })) { $rm += Get-Item -LiteralPath $t }
          } catch {}  # (a target that is no path: the blob stays)
        }
      }
      $gb = ($rm | Measure-Object Length -Sum).Sum / 1e9
      $del = [bool]$DeleteSource
      if (-not $del) {
        $a = Read-Host ("    Delete the AutoRound checkpoint's {0} shards ({1:N1} GB)? inferzero reads only the expert file now [Y/n]" -f $st.Count, $gb)
        $del = $a -eq "" -or $a -match '^[yY]'
      }
      if ($del) {
        $freed = [int64]0
        foreach ($x in $rm) {
          try { Remove-Item -LiteralPath $x.FullName -ErrorAction Stop; $freed += $x.Length }
          catch { Write-Host "    could not delete $($x.FullName): $($_.Exception.Message)" }
        }
        Write-Host ("    deleted {0:N1} GB of AutoRound shards" -f ($freed / 1e9))
      }
    }
  }
  Write-Host "    ready: zero-server start -Model $Key (or pick it in the launcher)"
  return $dir
}
