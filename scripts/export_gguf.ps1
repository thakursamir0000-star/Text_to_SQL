param(
    [Parameter(Mandatory=$true)][string]$MergedModel,
    [Parameter(Mandatory=$true)][string]$LlamaCpp,
    [Parameter(Mandatory=$true)][string]$OutputDirectory
)

$ErrorActionPreference = "Stop"
$resolvedModel = (Resolve-Path -LiteralPath $MergedModel).Path
$resolvedLlama = (Resolve-Path -LiteralPath $LlamaCpp).Path
$resolvedOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $resolvedOutput | Out-Null

$f16 = Join-Path $resolvedOutput "t2sql-f16.gguf"
python (Join-Path $resolvedLlama "convert_hf_to_gguf.py") $resolvedModel --outfile $f16 --outtype f16
& (Join-Path $resolvedLlama "llama-quantize.exe") $f16 (Join-Path $resolvedOutput "t2sql-q4_k_m.gguf") Q4_K_M
& (Join-Path $resolvedLlama "llama-quantize.exe") $f16 (Join-Path $resolvedOutput "t2sql-q8_0.gguf") Q8_0
