#Requires -Version 5.1
<#
.SYNOPSIS
    Configures Windows 11 Hybrid Scheduling + Process Lasso soft P-core CPU Sets
    so Antigravity, Claude Code, Rust/MSVC toolchains, and FreeSpeech run on
    P-cores FIRST while keeping E-cores available as an automatic overflow bonus.

.DESCRIPTION
    Run from an elevated (Administrator) PowerShell:
      powershell -ExecutionPolicy Bypass -File scripts\windows\boost-pcores-admin.ps1

    What it changes (all backed up and reversible):
    1. Creates a timestamped backup of C:\ProgramData\ProcessLasso\config\.
    2. Sets active Windows power scheme Heterogeneous scheduling policy:
       - HETEROPOLICY = 4 (strict OS scheduler adherence to SCHEDPOLICY)
       - SCHEDPOLICY = 2 (Prefer performant processors)
       - SHORTSCHEDPOLICY = 2 (Prefer performant processors)
       - HETEROCONTAINMENTPOLICY = 0 (do not trap background builds on E-cores)
    3. Updates BOTH C:\ProgramData\ProcessLasso\config\prolasso.ini AND
       C:\ProgramData\ProcessLasso\config\Blank\prolasso.ini (whichever profile
       ProcessGovernor loads):
       - Sets UpdateSpeedCore=100 for fast reaction to short-lived rustc/cl spawns
       - Clears hard DefaultAffinitiesEx= (so E-cores are NEVER hard-locked out)
       - Sets soft CPUSets= to the dynamically detected P-core range (e.g. (0-11))
         so P-cores are always primary and E-cores act as extra overflow bonus
       - Sets EfficiencyMode=...,0 (OFF) and removes invalid system/csrss.exe rules
         that spammed processlasso.log
       - Sets High priority for interactive/audio/AI tools (Antigravity, Claude,
         FreeSpeech, llama-server, audiodg) and Above Normal for compilers/builds
         (cargo, rustc, cl, sccache, lld, cmake, ninja, bun, node)
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# 1. Require Administrator elevation cleanly
$principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error "Administrator privileges are required to update Process Lasso (C:\ProgramData\ProcessLasso\config) and Windows powercfg HETEROPOLICY. Re-run from an elevated PowerShell."
    exit 1
}

# 2. Detect P-core logical processor indices dynamically via GetSystemCpuSetInformation
Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

public class HybridTopology {
    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_POWER_THROTTLING_STATE {
        public uint Version;
        public uint ControlMask;
        public uint StateMask;
    }

    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool GetSystemCpuSetInformation(IntPtr Info, uint BufLen, out uint RetLen, IntPtr Process, uint Flags);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool SetProcessDefaultCpuSets(IntPtr hProc, uint[] ids, uint count);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool GetProcessDefaultCpuSets(IntPtr hProc, uint[] ids, uint count, out uint req);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool SetProcessInformation(IntPtr hProc, int infoClass, ref PROCESS_POWER_THROTTLING_STATE info, uint size);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool CloseHandle(IntPtr h);

    public static void GetPCores(out int[] pLps, out uint[] pIds, out int eCount) {
        uint len = 0;
        GetSystemCpuSetInformation(IntPtr.Zero, 0, out len, IntPtr.Zero, 0);
        IntPtr buf = Marshal.AllocHGlobal((int)len);
        try {
            if (!GetSystemCpuSetInformation(buf, len, out len, IntPtr.Zero, 0)) {
                pLps = new int[0]; pIds = new uint[0]; eCount = 0; return;
            }
            var items = new List<Tuple<int, uint, byte>>();
            byte maxEff = 0, minEff = 255;
            int off = 0;
            while (off < len) {
                uint size = (uint)Marshal.ReadInt32(buf, off);
                uint type = (uint)Marshal.ReadInt32(buf, off + 4);
                if (type == 0) {
                    uint id = (uint)Marshal.ReadInt32(buf, off + 8);
                    byte lp = Marshal.ReadByte(buf, off + 14);
                    byte eff = Marshal.ReadByte(buf, off + 18);
                    items.Add(Tuple.Create((int)lp, id, eff));
                    if (eff > maxEff) maxEff = eff;
                    if (eff < minEff) minEff = eff;
                }
                off += (int)size;
            }
            var lps = new List<int>();
            var ids = new List<uint>();
            int ec = 0;
            if (maxEff > minEff) {
                foreach (var t in items) {
                    if (t.Item3 == maxEff) { lps.Add(t.Item1); ids.Add(t.Item2); }
                    else { ec++; }
                }
            }
            lps.Sort();
            pLps = lps.ToArray();
            pIds = ids.ToArray();
            eCount = ec;
        } finally { Marshal.FreeHGlobal(buf); }
    }

    public static bool ApplySoftPCores(int pid, uint[] pIds) {
        IntPtr h = OpenProcess(0x3000, false, pid);
        if (h == IntPtr.Zero) return false;
        try {
            var st = new PROCESS_POWER_THROTTLING_STATE { Version = 1, ControlMask = 1, StateMask = 0 };
            SetProcessInformation(h, 4, ref st, (uint)Marshal.SizeOf(st));
            return SetProcessDefaultCpuSets(h, pIds, (uint)pIds.Length);
        } finally { CloseHandle(h); }
    }
}
"@

function Format-CoreRange([int[]]$Lps) {
    if ($Lps.Length -eq 0) { return "" }
    $parts = New-Object System.Collections.Generic.List[string]
    $start = $Lps[0]
    $prev = $Lps[0]
    for ($i = 1; $i -lt $Lps.Length; $i++) {
        if ($Lps[$i] -eq $prev + 1) {
            $prev = $Lps[$i]
        } else {
            $parts.Add($(if ($start -eq $prev) { "$start" } else { "$start-$prev" }))
            $start = $Lps[$i]; $prev = $Lps[$i]
        }
    }
    $parts.Add($(if ($start -eq $prev) { "$start" } else { "$start-$prev" }))
    return "(" + ($parts -join ';') + ")"
}

$pLps = $null; $pIds = $null; $eCount = 0
[HybridTopology]::GetPCores([ref]$pLps, [ref]$pIds, [ref]$eCount)
if ($pLps.Length -eq 0) {
    Write-Warning "No hybrid P-core / E-core topology detected on this CPU. Skipping CPU Set changes."
    exit 0
}
$pRange = Format-CoreRange $pLps
Write-Host "Detected hybrid CPU: $($pLps.Length) P-core LPs $pRange + $eCount E-core LPs." -ForegroundColor Cyan

# 3. Configure Windows Power Plan Heterogeneous Scheduling Policy (AC & DC)
Write-Host "`n=== Step 1: Updating Windows High Performance Hetero Policy ===" -ForegroundColor Cyan
$subProc = '54533251-82be-4824-96c1-47b60b740d00'
$settings = @(
    @{ Name = 'HETEROPOLICY (4 = strict OS preference)'; Guid = '7f2f5cfa-f10c-4823-b5e1-e93ae85f46b5'; Val = 4 },
    @{ Name = 'SCHEDPOLICY (2 = Prefer performant)';     Guid = '93b8b6dc-0698-4d1c-9ee4-0644e900c85d'; Val = 2 },
    @{ Name = 'SHORTSCHEDPOLICY (2 = Prefer performant)';Guid = 'bae08b81-2d5e-4688-ad6a-13243356654b'; Val = 2 },
    @{ Name = 'HETEROCONTAINMENTPOLICY (0 = Disabled)';  Guid = '60fbe21b-efd9-49f2-b066-8674d8e9f423'; Val = 0 }
)
foreach ($s in $settings) {
    Write-Host "  Setting $($s.Name) -> $($s.Val)"
    & powercfg /setacvalueindex SCHEME_CURRENT $subProc $s.Guid $s.Val
    & powercfg /setdcvalueindex SCHEME_CURRENT $subProc $s.Guid $s.Val
}
& powercfg /setactive SCHEME_CURRENT

# 4. Update Process Lasso configs (both root and Blank profile) with backup
$plRoot = 'C:\ProgramData\ProcessLasso'
$plConfigDir = Join-Path $plRoot 'config'
if (Test-Path $plConfigDir) {
    Write-Host "`n=== Step 2: Backing up & Updating Process Lasso Configs ===" -ForegroundColor Cyan
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $backupDir = Join-Path $plRoot "backup-pcores-$stamp"
    Copy-Item -Path $plConfigDir -Destination $backupDir -Recurse -Force
    Write-Host "  Backup saved to: $backupDir"

    # Close Process Lasso GUI if running so it cannot overwrite the INI on exit
    $plGui = Get-Process -Name 'ProcessLasso' -ErrorAction SilentlyContinue
    if ($plGui) {
        Write-Host "  Closing ProcessLasso GUI cleanly before editing config..."
        $plGui | ForEach-Object { $_.CloseMainWindow() | Out-Null }
        Start-Sleep -Milliseconds 800
        Get-Process -Name 'ProcessLasso' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }

    $govSvc = Get-Service -Name 'ProcessGovernor' -ErrorAction SilentlyContinue
    if ($govSvc -and $govSvc.Status -eq 'Running') {
        Write-Host "  Stopping ProcessGovernor service..."
        Stop-Service -Name 'ProcessGovernor' -Force
        Start-Sleep -Milliseconds 500
    }

    $interactiveHigh = @(
        'antigravity.exe', 'language_server.exe', 'claude.exe',
        'freespeech.exe', 'freespeech-cli.exe', 'freespeech-spike.exe',
        'llama-server.exe', 'fastsh.exe',
        'audiodg.exe', 'voicemeeterpro_x64.exe', 'rtkauduservice64.exe',
        'noodle.exe', 'ndvbcd.exe', 'ndvbcd-editor.exe', 'audiocpp_server.exe'
    )
    $buildAboveNormal = @(
        'cargo.exe', 'rustc.exe', 'sccache.exe', 'cl.exe',
        'rust-lld.exe', 'lld-link.exe', 'link.exe', 'lib.exe', 'clang-cl.exe',
        'clippy-driver.exe', 'cargo-clippy.exe', 'cargo-fmt.exe', 'rustfmt.exe',
        'rustdoc.exe', 'rustup.exe', 'xtask.exe', 'build_script_main.exe',
        'cmake.exe', 'ninja.exe', 'bun.exe', 'node.exe', 'vite.exe',
        'python.exe', 'uv.exe', 'uvx.exe', 'git.exe', 'git-remote-https.exe',
        'sh.exe', 'bash.exe', 'powershell.exe', 'pwsh.exe',
        'windowsterminal.exe', 'conhost.exe', 'openconsole.exe',
        'makensis.exe', 'nvcc.exe', 'cicc.exe', 'ptxas.exe', 'cudafe++.exe',
        'fatbinary.exe', 'rust-analyzer.exe', 'rust-analyzer-proc-macro-srv.exe'
    )
    $allPCoreTargets = $interactiveHigh + $buildAboveNormal
    $invalidEcoNames = @('system', 'csrss.exe', 'secure system')

    function Merge-PairList([string]$Existing, [hashtable]$Updates, [string[]]$RemoveKeys = @()) {
        $map = [ordered]@{}
        if (-not [string]::IsNullOrWhiteSpace($Existing)) {
            $tokens = $Existing -split ','
            for ($i = 0; $i + 1 -lt $tokens.Length; $i += 2) {
                $k = $tokens[$i].Trim().ToLowerInvariant()
                $v = $tokens[$i + 1].Trim()
                if ($k -and ($RemoveKeys -notcontains $k)) {
                    $map[$k] = $v
                }
            }
        }
        foreach ($k in $Updates.Keys) {
            $map[$k.ToLowerInvariant()] = $Updates[$k]
        }
        $out = New-Object System.Collections.Generic.List[string]
        foreach ($entry in $map.GetEnumerator()) {
            $out.Add("$($entry.Key),$($entry.Value)")
        }
        return ($out -join ',')
    }

    $ecoUpdates = [ordered]@{}
    $priUpdates = [ordered]@{}
    $ioUpdates  = [ordered]@{}
    $gpuUpdates = [ordered]@{}
    $cpuSetUpdates = [ordered]@{}

    foreach ($p in $interactiveHigh) {
        $ecoUpdates[$p]    = '0'
        $priUpdates[$p]    = 'high'
        $ioUpdates[$p]     = '3'
        $gpuUpdates[$p]    = '4'
        $cpuSetUpdates[$p] = $pRange
    }
    foreach ($p in $buildAboveNormal) {
        $ecoUpdates[$p]    = '0'
        $priUpdates[$p]    = 'above normal'
        $ioUpdates[$p]     = '3'
        $cpuSetUpdates[$p] = $pRange
    }

    $iniFiles = @(
        (Join-Path $plConfigDir 'prolasso.ini'),
        (Join-Path $plConfigDir 'Blank\prolasso.ini')
    ) | Where-Object { Test-Path $_ }

    foreach ($ini in $iniFiles) {
        Write-Host "  Patching $ini ..."
        $bytes = [System.IO.File]::ReadAllBytes($ini)
        $encoding = if ($bytes.Length -ge 2 -and $bytes[0] -eq 0xFF -and $bytes[1] -eq 0xFE) {
            [System.Text.Encoding]::Unicode
        } else {
            New-Object System.Text.UTF8Encoding($false)
        }
        $lines = [System.IO.File]::ReadAllLines($ini, $encoding)
        for ($i = 0; $i -lt $lines.Length; $i++) {
            $line = $lines[$i]
            if ($line -match '^UpdateSpeedCore=') {
                $lines[$i] = 'UpdateSpeedCore=100'
            } elseif ($line -match '^EfficiencyMode=(.*)$') {
                $lines[$i] = 'EfficiencyMode=' + (Merge-PairList $Matches[1] $ecoUpdates $invalidEcoNames)
            } elseif ($line -match '^DefaultPriorities=(.*)$') {
                $lines[$i] = 'DefaultPriorities=' + (Merge-PairList $Matches[1] $priUpdates)
            } elseif ($line -match '^DefaultIOPriorities=(.*)$') {
                $lines[$i] = 'DefaultIOPriorities=' + (Merge-PairList $Matches[1] $ioUpdates)
            } elseif ($line -match '^DefaultGPUPriorities=(.*)$') {
                $lines[$i] = 'DefaultGPUPriorities=' + (Merge-PairList $Matches[1] $gpuUpdates)
            } elseif ($line -match '^DefaultAffinitiesEx=') {
                # Clear hard affinities so E-cores remain available as automatic overflow bonus
                $lines[$i] = 'DefaultAffinitiesEx='
            } elseif ($line -match '^CPUSets=(.*)$') {
                $lines[$i] = 'CPUSets=' + (Merge-PairList $Matches[1] $cpuSetUpdates)
            }
        }
        [System.IO.File]::WriteAllLines($ini, $lines, $encoding)
    }

    if ($govSvc) {
        Write-Host "  Starting ProcessGovernor service..."
        Start-Service -Name 'ProcessGovernor'
        Start-Sleep -Seconds 2
        $statusFile = Join-Path $plRoot 'logs\governor-status.json'
        if (Test-Path $statusFile) {
            Write-Host "  governor-status.json:"
            Get-Content $statusFile | Write-Host
        }
    }
} else {
    Write-Warning "Process Lasso config directory not found at $plConfigDir; only Windows powercfg was updated."
}

# 5. Apply live soft P-core CPU Sets to already-running dev/FreeSpeech processes immediately
Write-Host "`n=== Step 3: Applying Soft P-Core CPU Sets to Live Processes ===" -ForegroundColor Cyan
$pat = '^(Antigravity|language_server|claude|node|bun|cargo|rustc|sccache|cl|rust-lld|lld-link|link|clippy-driver|cargo-clippy|fastsh|xtask|powershell|pwsh|freespeech.*|llama-server|git|cmake|ninja)$'
$count = 0
Get-Process | Where-Object { $_.ProcessName -match $pat } | ForEach-Object {
    if ([HybridTopology]::ApplySoftPCores($_.Id, $pIds)) { $count++ }
}
Write-Host "Applied soft P-core CPU Sets $pRange + High QoS to $count live process(es)." -ForegroundColor Green
Write-Host "Done! P-cores $pRange are now primary; E-cores remain available as automatic overflow bonus." -ForegroundColor Green
