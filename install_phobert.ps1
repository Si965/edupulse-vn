param(
    [Parameter(Mandatory = $true)]
    [string]$ZipPath
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$resolvedZip = (Resolve-Path -LiteralPath $ZipPath).Path
$destination = Join-Path $projectRoot "artifacts\phobert"
$temporary = Join-Path $projectRoot ".tmp\phobert-import"

if (-not [System.IO.Path]::GetExtension($resolvedZip).Equals(".zip", [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Tệp đầu vào phải có định dạng .zip"
}

New-Item -ItemType Directory -Force -Path $temporary | Out-Null
Expand-Archive -LiteralPath $resolvedZip -DestinationPath $temporary -Force

$requiredFile = Join-Path $temporary "model\config.json"
if (-not (Test-Path -LiteralPath $requiredFile)) {
    throw "Gói mô hình không hợp lệ: không tìm thấy model\config.json"
}

New-Item -ItemType Directory -Force -Path $destination | Out-Null
Copy-Item -LiteralPath (Join-Path $temporary "model") -Destination $destination -Recurse -Force
foreach ($fileName in @("metrics.json", "test_predictions.csv")) {
    $source = Join-Path $temporary $fileName
    if (Test-Path -LiteralPath $source) {
        Copy-Item -LiteralPath $source -Destination (Join-Path $destination $fileName) -Force
    }
}

Write-Output "PhoBERT model installed at: $destination\model"
Write-Output "Restart Streamlit to enable PhoBERT-base-v2."

