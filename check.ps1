# Rebuild the offline artifacts and run every check (PowerShell, from the repository root).
# No GPU or network is needed. Stops at the first failing step.
$ErrorActionPreference = 'Stop'
function Step($name, [scriptblock]$cmd) {
  Write-Host "== $name"
  & $cmd
  if ($LASTEXITCODE -ne 0) { Write-Error "$name failed (exit $LASTEXITCODE)"; exit $LASTEXITCODE }
}
Step 'build bundle (before calibration)' { python build_lab.py }
Step 'calibrate against public measurements' { python calibrate.py }
Step 'build bundle (with calibrated params)' { python build_lab.py }
Step 'audit published and deployed predictions' { python audit_calibration.py }
Step 'mixed hardware transfer checks' { python mixed_experiment.py }
Step 'layer search without reference measurements' { node run_layers.js }
Step 'score saved predictions' { python score_layers.py }
Step 'bundle layer comparison' { python build_lab.py }
Step 'live pressure traces' { node run_live.js }
Step 'bundle pressure results' { python build_lab.py }
Step 'research replay sweep' { python research.py }
Step 'kernel evolution offline loop + report' { python kernel_evo.py; if ($LASTEXITCODE -eq 0) { python kernel_evo.py --report } }
Step 'python unit tests' { python -m unittest }
Step 'node planner tests' { node --test test_lab.js test_layers.js test_live.js test_learning.js test_hybrid.js test_async.js test_prefetch.js test_telemetry.js test_cost.js test_fine.js test_stress.js test_replay_fine.js test_tensor.js test_rig.js test_moe.js }
Step 'paired migration results' { node verify_fine.js }
Step 'mixed precision tests' { node --test test_precision.js }
Write-Host 'All offline checks passed.'
