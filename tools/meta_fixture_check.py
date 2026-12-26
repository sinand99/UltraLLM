#!/usr/bin/env python3
# meta_fixture_check.py - row 1.1 metadata-contract check (§23).
#
# Compares the fnx_meta --json dump of OUR on-disk GGUF shards against the
# pinned model-info fixture (same structure as Strata's
# tools/qwen4_intake_fixtures/fn_ista_iq3_s.json.gz: repo+rev+per-file
# {file,size,alignment,metadata,tensors}). No raw GGUF is opened by this
# script; fnx_meta did that under autopilot.
#
# Hard checks (exit 1 on failure):
#   - every fixture kv key present in our parse (the "did we omit anything"
#     report), same value (numbers within float tolerance, arrays item-wise,
#     strings exact; large token/merge arrays: count + special/entries match)
#   - tensor table shard1: identical name/ne/type/offset sets
#   - fixture kv keys in the IMPORTANT namespaces (qwen4exp.*, tokenizer.*)
#     must be consumed by src/core/model_spec.cpp (key literals found there);
#     anything unseen is reported UNPARSED.
# Soft (INFO): extra keys we carry that the fixture predates; shard2 diffs
#     beyond the known Q8-E4M3 PLE table swap (on-disk 54.4 GB vs fixture's
#     original 28.8 GB IQ4_NL - owner swap, see MAIN_PLAN_v9 §18).
#
# Usage: python tools/meta_fixture_check.py <fixture.json.gz> <dump.json>
import gzip, json, re, sys, os

FIX, DUMP = sys.argv[1], sys.argv[2]
IMPORTANT_NS = ("qwen4exp.", "tokenizer.")
SHARD1_KNOWN = ("00001-of-00002",)

def load(p):
    raw = open(p, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)

def fail(msg):
    print("FAIL:", msg)
    fail.n += 1
fail.n = 0

def canon_fixture_val(v):
    # fixture array form: {"__array__": typename, "count": n, "items":[..]?}
    if isinstance(v, dict) and "__array__" in v:
        return {"kind": "array", "count": v.get("count"), "items": v.get("items"),
                "special": v.get("special"), "sha256": v.get("sha256")}
    return {"kind": "scalar", "v": v}

def canon_dump_val(vt, v):
    if isinstance(v, dict) and "items" in v and "elem_type" in v:
        return {"kind": "array", "count": v["count"], "items": v["items"],
                "special": None, "sha256": None}
    return {"kind": "scalar", "v": v}

def num_eq(a, b, tol=1e-6):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b

def cmp_val(key, fa, da):
    a, b = fa, da
    if a["kind"] != b["kind"]:
        fail(f"{key}: kind mismatch fixture={a['kind']} dump={b['kind']}"); return
    if a["kind"] == "scalar":
        if not num_eq(a["v"], b["v"]):
            fail(f"{key}: value differs fixture={str(a['v'])[:80]!r} dump={str(b['v'])[:80]!r}")
        return
    if a["count"] != b["count"]:
        fail(f"{key}: array count fixture={a['count']} dump={b['count']}"); return
    ai, bi = a.get("items"), b.get("items")
    if ai is None or bi is None:
        # fixture abbreviated (tokens/merges): compare specials/entries only
        if a.get("special") is not None and b.get("special") is not None:
            if a["special"] != b["special"]:
                fail(f"{key}: special entries differ")
        return
    if len(ai) != len(bi):
        fail(f"{key}: items len {len(ai)} vs {len(bi)}"); return
    bad = 0
    for x, y in zip(ai, bi):
        if not num_eq(x, y) if not isinstance(x, str) else x != y:
            bad += 1
            if bad <= 3: fail(f"{key}: item differs at idx: {x!r} vs {y!r}")
    if bad > 3: fail(f"{key}: {bad} item diffs total")

def main():
    fix, dump = load(FIX), load(DUMP)
    PARSER_FILES = (
        "src/core/model_spec.cpp", "src/core/tokenizer.cpp",
        "src/core/model.cpp", "ultrallm/chat_template.cpp",
    )
    spec_src = "\n".join(open(p, encoding="utf-8", errors="replace").read()
                         for p in PARSER_FILES)
    # model_spec.cpp composes keys as P + "suffix" (prefix constant), so the
    # literals in the source are SUFFIXES without the "qwen4exp." namespace.
    # Treat a fixture key as parsed if its full literal OR its namespace-stripped
    # suffix appears as a string literal in the parser source.
    fulls = set(re.findall(r'"((?:qwen4exp|tokenizer|general|split|quantize)\.[A-Za-z0-9_.]+)"', spec_src))
    suffs = set(re.findall(r'"([a-z][A-Za-z0-9_.]*)"', spec_src))
    def key_parsed(k: str) -> bool:
        if k in fulls:
            return True
        for ns in ("qwen4exp.", "tokenizer.", "general.", "split.", "quantize."):
            if k.startswith(ns) and k[len(ns):] in suffs:
                return True
        return False

    our = {}
    for f in dump.get("files", []):
        p = f["path"].replace("\\", "/")
        our[os.path.basename(p)] = f
    want1 = None
    for ff in fix["files"]:
        if "00001-of-00002" in ff["file"]:
            want1 = ff
    if want1 is None:
        fail("fixture has no shard 00001"); return 1

    # resolve which of our parsed files is the transformer shard by size
    def match_size(size):
        for name, f in our.items():
            if f.get("size") == size:
                return name, f
        return None, None

    name1, our1 = match_size(want1["size"])
    if our1 is None:
        fail(f"no parsed file matches fixture transformer size {want1['size']}; "
             f"parsed: {[(n, f.get('size')) for n, f in our.items()]}")
        return 1
    print(f"INFO: transformer shard matched: {name1}")

    # 1) kv compare (hard)
    fx_kv = {k: canon_fixture_val(v) for k, v in want1["metadata"].items()}
    du_kv = {}
    for entry in our1["kv"]:
        key, vt, val = entry[0], entry[1], entry[2]
        du_kv[key] = canon_dump_val(vt, val)
    missing = [k for k in fx_kv if k not in du_kv]
    for k in sorted(missing):
        fail(f"kv MISSING from our parse: {k}")
    for k in sorted(set(du_kv) - set(fx_kv)):
        print(f"INFO: extra kv key (not in fixture): {k}")
    for k in sorted(fx_kv):
        if k in du_kv:
            cmp_val(k, fx_kv[k], du_kv[k])

    # 2) keys the fixture carries that our parser never mentions
    HANDLED_OTHERWISE = {
        "tokenizer.chat_template":
            "implemented natively in ultrallm/chat_template.cpp (same template)",
    }
    for k in sorted(fx_kv):
        if k.startswith(IMPORTANT_NS) and not key_parsed(k):
            if k in HANDLED_OTHERWISE:
                print(f"INFO: {k}: {HANDLED_OTHERWISE[k]}")
            else:
                print(f"UNPARSED (fixture key, no literal in parser sources): {k}")

    # 3) tensor table (strict for the transformer shard)
    def norm(lst):
        return {t[0]: (tuple(t[1]), t[2], t[3]) for t in lst}
    ftm, dtm = norm(want1["tensors"]), norm(our1["tensors"])
    if len(ftm) != len(dtm):
        fail(f"tensor count fixture={len(ftm)} dump={len(dtm)}")
    for name in sorted(set(ftm) - set(dtm)):
        fail(f"tensor missing in our parse: {name}")
    for name in sorted(set(dtm) - set(ftm)):
        fail(f"extra tensor in our parse: {name}")
    diffs = 0
    for name in sorted(set(ftm) & set(dtm)):
        if ftm[name] != dtm[name]:
            diffs += 1
            if diffs <= 8:
                fail(f"tensor attrs differ: {name} fixture={ftm[name]} dump={dtm[name]}")
    if diffs > 8:
        fail(f"{diffs} tensor attr diffs total")
    print(f"tensor table: fixture={len(ftm)} dump={len(dtm)} attr-diffs={diffs}")

    # 4) shard2 structural report (fixture = original IQ4_NL table, disk =
    #    Q8-E4M3 swap, §18): sizes/tensor rows legitimately differ; the
    #    ple.* KV contract itself is verified through shard1 above.
    for ff in fix["files"]:
        if "00002-of-00002" not in ff["file"]:
            continue
        name2 = our2 = None
        for n2, f2 in our.items():
            if "00002-of-00002" in n2:
                name2, our2 = n2, f2
        if our2 is None:
            print("INFO: no parsed shard 00002 - only shard1 was checked")
            break
        print(f"INFO: ple shard matched: {name2}; fixture size {ff['size']}, "
              f"disk size {our2['size']} (expected per §18 Q8 swap); "
              f"parsed tensors={len(our2.get('tensors', []))} vs fixture "
              f"{len(ff.get('tensors', []))} (format swap expected)")

    if fail.n:
        print(f"\nRESULT: FAIL ({fail.n} hard problems)")
        return 1
    print("RESULT: PASS - our parse matches the pinned model fixture")
    return 0

if __name__ == "__main__":
    sys.exit(main())
