# Build

**MANDATORY before every owner handoff ("run X.bat"): run the build command
below in the SAME turn, then prove the binary is fresh — `ls -l` the exe and
the edited sources, the exe mtime must be newer than the last source write,
and grep the new log-marker strings out of the exe (strings | grep). A green
build line in an old message is not evidence.**

**The installed compiler is VS 2026 (v18) Enterprise. There is NO VS 2022,
NO Community edition, no vcvars probing: do not look for "2022" install dirs,
do not try Community paths, do not run cmd //c batch tricks. The command
below is the ONLY working build path — use it as-is, every time.**

VS 2026 (v18) Enterprise. Working command (verified 2026-12-19, incremental relink of the whole solution in ~40 s when only one .cu changes):

    "C:\Program Files\Microsoft Visual Studio\18\Enterprise\MSBuild\Current\Bin\MSBuild.exe" fnx.sln -p:Configuration=Release -p:Platform=x64 -m -v:m -nodeReuse:false

- If you want to build only one project, like ktest, use target switch: -t:fnx_ktest
- Always prefer incremental builds, for speed reasons. Use full build ONLY if you need it.
- Do not combine build command with autopilot or grep lines. Use them all separately!
- Do NOT redirect VS build output to a log file!! It causes Strata re-read it and then causes a prompt-reading wait for minutes!
Read the tool output only.

From git-bash use the /c/... path form and `-p:` switches (NOT `/p:` — MSBuild.exe rejects the doubled slash that git-bash produces).
**`-nodeReuse:false` is required:** without it MSBuild's worker nodes linger in
Task Manager after the build and hold RAM (2026-12-22: ten leftover MSBuild.exe
nodes had to be killed manually; kill leftovers with
`taskkill /IM MSBuild.exe /F`).
**NEVER omit `-p:Configuration=Release`.** Without it each project picks its
own default config (apps default to Debug, ultrallm's include dirs exist only
in the Release item groups) and the result is a mix of Debug/Release objects
in `bin\fnx_core.lib` -> LNK2038/LNK1319 failures on every app link and
"cannot open nlohmann/json.hpp" in ultrallm. Recovery: one full
`-t:Rebuild -p:Configuration=Release` pass (2026-12-20/21).



CUDA toolkit used by the project: v13.4 (picked up automatically by the vcxproj).

## fnx_ktest (kernel tests, no model - safe to run)
Source: `apps\fnx_ktest\fnx_ktest.vcxproj` (renamed from apps\ktest on
2026-12-29). Build: same MSBuild command as above (fnx_ktest is in fnx.sln).
Run: `bin\fnx_ktest.exe` - runs engine kernel selftests (incl.
qsa_pool) + fast-math probe, exit code = number of failures.
NOTE: the target's real output is fnx_ktest.exe; `bin\ktest.exe` is a
stale leftover that is never rebuilt - running it shows a fake-green.
Never loads the model; does NOT replace the p11* engine test bats.
