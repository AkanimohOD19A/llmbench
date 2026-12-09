# overnight.ps1 - runs the whole CPU benchmark unattended.
# From the project folder (venv does NOT need to be active):
#     powershell -ExecutionPolicy Bypass -File .\overnight.ps1
# Per quant: perplexity (160 chunks) -> start llama-server -> load sweep -> 50-question quiz -> stop server.
# Then Q4 once more as a drift check. Logs go to .\logs. A failed step is logged and the script moves on.

$ErrorActionPreference = "Continue"
$Llama = "C:\Users\AfrologicInsect\llama.cpp"
$Bench = ".\.venv\Scripts\llmbench.exe"
$Url   = "http://127.0.0.1:8081/v1"
New-Item -ItemType Directory -Force -Path logs | Out-Null

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path "logs\overnight.log" -Value $line
}

function Start-Server($gguf) {
    $p = Start-Process -FilePath "$Llama\llama-server.exe" `
        -ArgumentList @("-m", $gguf, "-np", "4", "-c", "4096", "--port", "8081") `
        -RedirectStandardOutput "logs\server-out.txt" -RedirectStandardError "logs\server-err.txt" `
        -PassThru -WindowStyle Hidden
    for ($i = 0; $i -lt 90; $i++) {          # wait up to 3 minutes for the model to load
        Start-Sleep -Seconds 2
        try { Invoke-RestMethod -Uri "http://127.0.0.1:8081/health" -TimeoutSec 3 | Out-Null; return $p } catch {}
    }
    Log "ERROR: server never became healthy for $gguf"
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    return $null
}

function Stop-Server($p) {
    if ($p) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 5
}

$quants = @(
    @{ tag = "q4_k_m"; file = "models\qwen2.5-1.5b-instruct-q4_k_m.gguf"; target = "llamacpp-q4_k_m"; out = "results-night-q4" },
    @{ tag = "q5_k_m"; file = "models\qwen2.5-1.5b-instruct-q5_k_m.gguf"; target = "llamacpp-q5_k_m"; out = "results-night-q5" },
    @{ tag = "q8_0";   file = "models\qwen2.5-1.5b-instruct-q8_0.gguf";   target = "llamacpp-q8_0";   out = "results-night-q8" }
)

Log "=== overnight run started ==="
foreach ($q in $quants) {
    Log "--- $($q.tag): perplexity (server stopped) ---"
    cmd /c "$Llama\llama-perplexity.exe -m $($q.file) -f data\wikitext-2-raw\wiki.test.raw -c 512 --chunks 160 -t 4 > logs\ppl-$($q.tag).txt 2>&1"
    $ppl = $null
    $m = Select-String -Path "logs\ppl-$($q.tag).txt" -Pattern "Final estimate: PPL = ([0-9.]+)" -ErrorAction SilentlyContinue
    if ($m) { $ppl = $m.Matches[0].Groups[1].Value; Log "$($q.tag) perplexity = $ppl" } else { Log "WARNING: no perplexity found for $($q.tag)" }

    Log "--- $($q.tag): server + sweep + quiz ---"
    $srv = Start-Server $q.file
    if ($null -eq $srv) { continue }
    & $Bench run bench.night.yaml --target $q.target --out $q.out *> "logs\sweep-$($q.tag).txt"
    Log "$($q.tag) sweep finished (exit $LASTEXITCODE)"
    $qargs = @("quality", "llamacpp-$($q.tag)", $Url, "data\questions.jsonl", "--out", "data\quality-night.csv")
    if ($ppl) { $qargs += @("--perplexity", $ppl) }
    & $Bench @qargs *> "logs\quiz-$($q.tag).txt"
    Log "$($q.tag) quiz finished (exit $LASTEXITCODE)"
    Stop-Server $srv
}

Log "--- Q4 rerun (drift check) ---"
$srv = Start-Server "models\qwen2.5-1.5b-instruct-q4_k_m.gguf"
if ($srv) {
    & $Bench run bench.night.yaml --target llamacpp-q4_k_m-rerun --out results-night-q4rerun *> "logs\sweep-q4rerun.txt"
    Log "Q4 rerun finished (exit $LASTEXITCODE)"
    Stop-Server $srv
}

Log "--- merging ---"
& $Bench merge results-night-q4 results-night-q5 results-night-q8 results-night-q4rerun --config bench.night.yaml --out results-night-all *> "logs\merge.txt"
Log "=== ALL DONE: open results-night-all\report.html ==="
