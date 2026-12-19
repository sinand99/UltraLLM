# Build

VS 2026 (v18) Enterprise. Working command (verified 2026-12-19, incremental relink of the whole solution in ~40 s when only one .cu changes):

    "C:\Program Files\Microsoft Visual Studio\18\Enterprise\MSBuild\Current\Bin\MSBuild.exe" fnx.sln -p:Configuration=Release -p:Platform=x64 -m -v:m

From git-bash use the /c/... path form and `-p:` switches (NOT `/p:` — MSBuild.exe rejects the doubled slash that git-bash produces). Log to a file: `> logs\build_now.txt 2>&1`, then check `exit=0` and tail.

CUDA toolkit used by the project: v13.4 (picked up automatically by the vcxproj).
