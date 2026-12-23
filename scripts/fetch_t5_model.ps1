$ErrorActionPreference = "Stop"

$FastDir = Join-Path $PSScriptRoot "..\src-tauri\resources\fast"
New-Item -ItemType Directory -Force -Path $FastDir | Out-Null

$Files = @(
    @{ Name = "encoder_model_quantized.onnx"; Url = "https://huggingface.co/Xenova/flan-t5-small/resolve/main/onnx/encoder_model_quantized.onnx" },
    @{ Name = "decoder_model_quantized.onnx"; Url = "https://huggingface.co/Xenova/flan-t5-small/resolve/main/onnx/decoder_model_quantized.onnx" },
    @{ Name = "tokenizer.json";               Url = "https://huggingface.co/Xenova/flan-t5-small/resolve/main/tokenizer.json" },
    @{ Name = "tokenizer_config.json";        Url = "https://huggingface.co/Xenova/flan-t5-small/resolve/main/tokenizer_config.json" }
)

foreach ($f in $Files) {
    $dest = Join-Path $FastDir $f.Name
    if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 1024)) {
        Write-Host "[OK] Already present: $($f.Name)"
        continue
    }
    Write-Host "[DL] Downloading $($f.Name) from Hugging Face (Xenova/flan-t5-small)..."
    Invoke-WebRequest -Uri $f.Url -OutFile $dest -UseBasicParsing
    $sizeMB = [math]::Round((Get-Item $dest).Length / 1MB, 2)
    Write-Host "[OK] Saved $($f.Name) ($sizeMB MB)"
}

Write-Host "All FLAN-T5 ONNX files are ready in src-tauri\resources\fast."
