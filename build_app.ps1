# Builds dist\Dumb Chatbot\Dumb Chatbot.exe
#   .\build_app.ps1                 app only (uses the model from the Hugging Face cache)
#   .\build_app.ps1 -WithModel      also copies the model next to the .exe, so the folder works on any PC
#   .\build_app.ps1 -Shortcut       also puts a shortcut on the desktop
param([switch]$WithModel, [switch]$Shortcut)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python scripts/make_icon.py
if ($LASTEXITCODE) { throw "icon failed" }
$exclude = "transformers,tensorflow,matplotlib,pandas,scipy,sklearn,nltk,PIL,tkinter,IPython,torchvision,torchaudio,pytest,onnxruntime,llama_cpp,numba,pyarrow,cv2,tensorboard,customtkinter".Split(",")
$flags = @("--noconfirm", "--clean", "--windowed", "--name", "Dumb Chatbot", "--icon", "build\icon.ico",
    "--add-data", "dialogs.txt;.", "--add-data", "dumbbot\web;dumbbot\web", "--specpath", "build")
$flags[$flags.IndexOf("build\icon.ico")] = "$PSScriptRoot\build\icon.ico"
$flags[$flags.IndexOf("dialogs.txt;.")] = "$PSScriptRoot\dialogs.txt;."
$flags[$flags.IndexOf("dumbbot\web;dumbbot\web")] = "$PSScriptRoot\dumbbot\web;dumbbot\web"
foreach ($m in $exclude) { $flags += @("--exclude-module", $m) }
python -m PyInstaller @flags Chatbot.py
if ($LASTEXITCODE) { throw "build failed" }

$out = Join-Path $PSScriptRoot "dist\Dumb Chatbot"
if ($WithModel) {
    $model = python -c "from dumbbot.llm import find_model; print(find_model() or '')"
    if (-not $model) { throw "Model not found. See README, 'Get the model'." }
    New-Item -ItemType Directory -Force "$out\model" | Out-Null
    foreach ($f in "config.json", "tokenizer.json", "model.safetensors") { Copy-Item "$model\$f" "$out\model\$f" }
}
if ($Shortcut) {
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut(
        (Join-Path ([Environment]::GetFolderPath("Desktop")) "Dumb Chatbot.lnk"))
    $link.TargetPath = "$out\Dumb Chatbot.exe"
    $link.WorkingDirectory = $out
    $link.Save()
}
"Built: $out\Dumb Chatbot.exe"
