param(
    [Parameter(Mandatory = $true)]
    [string]$UserName,

    [string]$RemoteHost = "grace.hprc.tamu.edu",
    [string]$RemoteModelsDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $RemoteModelsDir) {
    $RemoteModelsDir = "/scratch/user/$UserName/Semantic_ID_Recommender/models"
}

$Remote = "$UserName@$RemoteHost"

$remoteScript = @"
set -e

MODELS_DIR="$RemoteModelsDir"

check_file() {
  local path="$1"
  if [ -f "$path" ]; then
    local size
    size=\$(du -h "$path" | cut -f1)
    echo "OK   \$path (\$size)"
  else
    echo "MISS \$path"
  fi
}

echo "Checking models under: \$MODELS_DIR"
echo

echo "[flan-t5-xl]"
check_file "\$MODELS_DIR/flan-t5-xl/config.json"
check_file "\$MODELS_DIR/flan-t5-xl/generation_config.json"
check_file "\$MODELS_DIR/flan-t5-xl/model-00001-of-00002.safetensors"
check_file "\$MODELS_DIR/flan-t5-xl/model-00002-of-00002.safetensors"
check_file "\$MODELS_DIR/flan-t5-xl/model.safetensors.index.json"
check_file "\$MODELS_DIR/flan-t5-xl/special_tokens_map.json"
check_file "\$MODELS_DIR/flan-t5-xl/spiece.model"
check_file "\$MODELS_DIR/flan-t5-xl/tokenizer.json"
check_file "\$MODELS_DIR/flan-t5-xl/tokenizer_config.json"
echo

echo "[Qwen2.5-7B]"
check_file "\$MODELS_DIR/Qwen2.5-7B/config.json"
check_file "\$MODELS_DIR/Qwen2.5-7B/generation_config.json"
check_file "\$MODELS_DIR/Qwen2.5-7B/model-00001-of-00004.safetensors"
check_file "\$MODELS_DIR/Qwen2.5-7B/model-00002-of-00004.safetensors"
check_file "\$MODELS_DIR/Qwen2.5-7B/model-00003-of-00004.safetensors"
check_file "\$MODELS_DIR/Qwen2.5-7B/model-00004-of-00004.safetensors"
check_file "\$MODELS_DIR/Qwen2.5-7B/model.safetensors.index.json"
check_file "\$MODELS_DIR/Qwen2.5-7B/merges.txt"
check_file "\$MODELS_DIR/Qwen2.5-7B/tokenizer.json"
check_file "\$MODELS_DIR/Qwen2.5-7B/tokenizer_config.json"
check_file "\$MODELS_DIR/Qwen2.5-7B/vocab.json"
echo

if [ -d "\$MODELS_DIR/flan-t5-xl" ]; then
  FLAN_TOTAL=\$(du -sh "\$MODELS_DIR/flan-t5-xl" | cut -f1)
  echo "flan-t5-xl total: \$FLAN_TOTAL"
fi

if [ -d "\$MODELS_DIR/Qwen2.5-7B" ]; then
  QWEN_TOTAL=\$(du -sh "\$MODELS_DIR/Qwen2.5-7B" | cut -f1)
  echo "Qwen2.5-7B total: \$QWEN_TOTAL"
fi
"@

Write-Host "Checking model files on $Remote ..."
ssh $Remote "bash -lc '$remoteScript'"
