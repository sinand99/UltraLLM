// fnx_meta - self-contained GGUF metadata / tensor-layout dumper.
// Depends only on log.h from fnx_core; parses the GGUF header directly so it
// does not couple to the GgufFile API.
//
//   fnx_meta <shard1.gguf> [shard2.gguf] [--all-tensors] [--json FILE]
//
// --json writes a machine-readable dump (ALL kv values in full, tensor table)
// for the §23 row-1.1 metadata-contract check vs the pinned model-info fixture
// (tools/meta_fixture_check.py consumes it). Never logged, never truncated.
//
// Default output: header, every KV value (big arrays truncated), type census,
// non-block tensors, blk.0 + blk.1 in full, per-layer suffix census, and any
// numeric array whose length equals the layer count (the GDN/QSA layer map).

#include "log.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <algorithm>

using namespace fnx;

// ------------------------------------------------------------------ reader
static bool g_ok = true;
// Raw chat template, captured before any escaping or truncation. Jinja
// indentation is semantic, so the display path must never be the source.
static std::string g_chat_template;
static std::string g_tpl_out, g_tpl_cmp, g_json_out;

static uint8_t  rd_u8 (FILE* f){ uint8_t  v=0; if(fread(&v,1,1,f)!=1) g_ok=false; return v; }
static uint16_t rd_u16(FILE* f){ uint16_t v=0; if(fread(&v,2,1,f)!=1) g_ok=false; return v; }
static uint32_t rd_u32(FILE* f){ uint32_t v=0; if(fread(&v,4,1,f)!=1) g_ok=false; return v; }
static uint64_t rd_u64(FILE* f){ uint64_t v=0; if(fread(&v,8,1,f)!=1) g_ok=false; return v; }
static float    rd_f32(FILE* f){ float    v=0; if(fread(&v,4,1,f)!=1) g_ok=false; return v; }
static double   rd_f64(FILE* f){ double   v=0; if(fread(&v,8,1,f)!=1) g_ok=false; return v; }

static std::string rd_str(FILE* f){
    uint64_t n = rd_u64(f);
    if(!g_ok || n > (1ull<<32)){ g_ok=false; return std::string(); }
    std::string s((size_t)n, '\0');
    if(n && fread(&s[0],1,(size_t)n,f) != (size_t)n) g_ok=false;
    return s;
}
static void skip_bytes(FILE* f, uint64_t n){
    if(!g_ok || !n) return;
    if(_fseeki64(f,(long long)n,SEEK_CUR)!=0) g_ok=false;
}

static int elem_size(uint32_t t){
    switch(t){
        case 0: case 1: case 7:  return 1;
        case 2: case 3:          return 2;
        case 4: case 5: case 6:  return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;                 // 8 = string, 9 = array
    }
}
static const char* kv_type_name(uint32_t t){
    switch(t){
        case 0: return "u8";   case 1: return "i8";   case 2: return "u16";
        case 3: return "i16";  case 4: return "u32";  case 5: return "i32";
        case 6: return "f32";  case 7: return "bool"; case 8: return "str";
        case 9: return "arr";  case 10:return "u64";  case 11:return "i64";
        case 12:return "f64";  default: return "?";
    }
}

static void skip_array(FILE* f, uint32_t et, uint64_t n){
    if(et==8){
        for(uint64_t i=0;i<n && g_ok;i++){ uint64_t L=rd_u64(f); skip_bytes(f,L); }
    } else if(et==9){
        for(uint64_t i=0;i<n && g_ok;i++){
            uint32_t e2=rd_u32(f); uint64_t c2=rd_u64(f); skip_array(f,e2,c2);
        }
    } else {
        int es=elem_size(et);
        if(es==0){ g_ok=false; return; }
        skip_bytes(f, n*(uint64_t)es);
    }
}
static void skip_value(FILE* f, uint32_t t){
    if(t==8){ uint64_t L=rd_u64(f); skip_bytes(f,L); }
    else if(t==9){ uint32_t et=rd_u32(f); uint64_t n=rd_u64(f); skip_array(f,et,n); }
    else { int es=elem_size(t); if(es==0){ g_ok=false; return; } skip_bytes(f,(uint64_t)es); }
}

static std::string esc(const std::string& s){
    std::string o; o.reserve(s.size()+16);
    for(char c : s){
        if(c=='\n') o += "\\n";
        else if(c=='\r') o += "\\r";
        else if(c=='\t') o += "\\t";
        else o += c;
    }
    return o;
}
static std::string trunc(const std::string& s, size_t n){
    if(s.size()<=n) return s;
    char buf[64]; snprintf(buf,sizeof buf,"...<%zu bytes total>", s.size());
    return s.substr(0,n) + buf;
}

static std::string scalar_str(FILE* f, uint32_t t){
    char buf[80];
    switch(t){
        case 0:  snprintf(buf,sizeof buf,"%u",(unsigned)rd_u8(f)); break;
        case 1:  snprintf(buf,sizeof buf,"%d",(int)(int8_t)rd_u8(f)); break;
        case 2:  snprintf(buf,sizeof buf,"%u",(unsigned)rd_u16(f)); break;
        case 3:  snprintf(buf,sizeof buf,"%d",(int)(int16_t)rd_u16(f)); break;
        case 4:  snprintf(buf,sizeof buf,"%u",rd_u32(f)); break;
        case 5:  snprintf(buf,sizeof buf,"%d",(int32_t)rd_u32(f)); break;
        case 6:  snprintf(buf,sizeof buf,"%.9g",(double)rd_f32(f)); break;
        case 7:  snprintf(buf,sizeof buf,"%s", rd_u8(f) ? "true":"false"); break;
        case 8:  return rd_str(f);
        case 10: snprintf(buf,sizeof buf,"%llu",(unsigned long long)rd_u64(f)); break;
        case 11: snprintf(buf,sizeof buf,"%lld",(long long)(int64_t)rd_u64(f)); break;
        case 12: snprintf(buf,sizeof buf,"%.17g",rd_f64(f)); break;
        default: snprintf(buf,sizeof buf,"<unhandled type %u>",t); g_ok=false; break;
    }
    return std::string(buf);
}

// ------------------------------------------------------------------ ggml types
static const char* ggml_type_name(uint32_t t){
    switch(t){
        case 0: return "F32";     case 1: return "F16";
        case 2: return "Q4_0";    case 3: return "Q4_1";
        case 6: return "Q5_0";    case 7: return "Q5_1";
        case 8: return "Q8_0";    case 9: return "Q8_1";
        case 10:return "Q2_K";    case 11:return "Q3_K";
        case 12:return "Q4_K";    case 13:return "Q5_K";
        case 14:return "Q6_K";    case 15:return "Q8_K";
        case 16:return "IQ2_XXS"; case 17:return "IQ2_XS";
        case 18:return "IQ3_XXS"; case 19:return "IQ1_S";
        case 20:return "IQ4_NL";  case 21:return "IQ3_S";
        case 22:return "IQ2_S";   case 23:return "IQ4_XS";
        case 24:return "I8";      case 25:return "I16";
        case 26:return "I32";     case 27:return "I64";
        case 28:return "F64";     case 29:return "IQ1_M";
        case 30:return "BF16";    case 34:return "TQ1_0";
        case 35:return "TQ2_0";   case 39:return "MXFP4";
        case 40:return "NVFP4";   case 41:return "Q1_0";
        case 42:return "Q2_0";    case 43:return "F8_E4M3";
        default: return "UNKNOWN";
    }
}
static int blck_size(uint32_t t){
    switch(t){
        case 0: case 1: case 24: case 25: case 26:
        case 27: case 28: case 30: case 43: return 1;
        case 2: case 3: case 6: case 7: case 8:
        case 9: case 20: case 39:           return 32;
        case 40: case 42:                   return 64;
        case 41:                            return 128;
        default:                            return 256;
    }
}
static int type_bytes(uint32_t t){
    switch(t){
        case 0: return 4;   case 1: return 2;   case 30:return 2;
        case 2: return 18;  case 3: return 20;  case 6: return 22;
        case 7: return 24;  case 8: return 34;  case 9: return 36;
        case 10:return 84;  case 11:return 110; case 12:return 144;
        case 13:return 176; case 14:return 210; case 15:return 292;
        case 16:return 66;  case 17:return 74;  case 18:return 98;
        case 19:return 50;  case 20:return 18;  case 21:return 110;
        case 22:return 82;  case 23:return 136; case 24:return 1;
        case 25:return 2;   case 26:return 4;   case 27:return 8;
        case 28:return 8;   case 29:return 56;  case 34:return 54;
        case 35:return 66;  case 39:return 17;  case 40:return 36;
        case 41:return 18;  case 42:return 18;  case 43:return 1;
        default: return 0;
    }
}

// ------------------------------------------------------------------ structures
struct TInfo {
    std::string          name;
    std::vector<uint64_t> ne;
    uint32_t             type = 0;
    uint64_t             offs = 0;
    uint64_t             nelem = 0;
    uint64_t             nbytes = 0;
};

static bool split_blk(const std::string& n, int& layer, std::string& suffix){
    if(n.size()<5 || n.compare(0,4,"blk.")!=0) return false;
    size_t i=4, d0=4;
    while(i<n.size() && n[i]>='0' && n[i]<='9') i++;
    if(i==d0 || i>=n.size() || n[i]!='.') return false;
    layer  = atoi(n.substr(d0,i-d0).c_str());
    suffix = n.substr(i+1);
    return true;
}

static void print_tensor(const TInfo& t){
    char dims[128]; dims[0]=0;
    std::string d;
    for(size_t i=0;i<t.ne.size();i++){
        char b[32]; snprintf(b,sizeof b,"%s%llu", i?",":"", (unsigned long long)t.ne[i]);
        d += b;
    }
    (void)dims;
    LOGI("  %-46s %-8s ne=[%-24s] n=%-12llu bytes=%-12llu off=%llu",
         t.name.c_str(), ggml_type_name(t.type), d.c_str(),
         (unsigned long long)t.nelem, (unsigned long long)t.nbytes,
         (unsigned long long)t.offs);
}

// ------------------------------------------------------------------ per-file dump
static bool dump_file(const std::string& path, bool all_tensors){
    g_ok = true;
    FILE* f = fopen(path.c_str(),"rb");
    if(!f){ LOGE("cannot open %s", path.c_str()); return false; }

    LOGI("==================================================================");
    LOGI("FILE: %s", path.c_str());
    LOGI("==================================================================");

    char magic[4];
    if(fread(magic,1,4,f)!=4 || memcmp(magic,"GGUF",4)!=0){
        LOGE("bad magic (not a GGUF file)"); fclose(f); return false;
    }
    uint32_t version      = rd_u32(f);
    uint64_t tensor_count = rd_u64(f);
    uint64_t kv_count     = rd_u64(f);
    LOGI("gguf v%u  tensors=%llu  kv=%llu", version,
         (unsigned long long)tensor_count, (unsigned long long)kv_count);

    // ---- KV section ----
    uint32_t alignment = 32;
    std::map<std::string, std::vector<int64_t>> small_num_arrays;

    LOGI("--- KV (%llu entries) ---", (unsigned long long)kv_count);
    for(uint64_t k=0;k<kv_count && g_ok;k++){
        std::string key = rd_str(f);
        uint32_t    vt  = rd_u32(f);
        if(!g_ok){ LOGE("read failure at kv %llu", (unsigned long long)k); break; }

        if(vt==9){
            uint32_t et = rd_u32(f);
            uint64_t n  = rd_u64(f);
            LOGI("  %-50s : arr<%s>[%llu]", key.c_str(), kv_type_name(et),
                 (unsigned long long)n);

            if(et==8){
                uint64_t show = n<8 ? n : 8;
                for(uint64_t i=0;i<show && g_ok;i++){
                    std::string s = rd_str(f);
                    LOGI("      [%llu] \"%s\"", (unsigned long long)i, trunc(esc(s),160).c_str());
                }
                if(n>show) for(uint64_t i=show;i<n && g_ok;i++){ uint64_t L=rd_u64(f); skip_bytes(f,L); }
            } else if(et==9){
                for(uint64_t i=0;i<n && g_ok;i++){
                    uint32_t e2=rd_u32(f); uint64_t c2=rd_u64(f); skip_array(f,e2,c2);
                }
                LOGI("      <nested arrays skipped>");
            } else {
                int es = elem_size(et);
                if(es==0){ g_ok=false; break; }
                if(n<=256){
                    std::vector<int64_t> vals;
                    std::string line; int on_line=0;
                    for(uint64_t i=0;i<n && g_ok;i++){
                        std::string v = scalar_str(f,et);
                        if(et!=6 && et!=12) vals.push_back((int64_t)strtoll(v.c_str(),nullptr,10));
                        if(on_line==0){ char b[48]; snprintf(b,sizeof b,"      [%3llu] ",(unsigned long long)i); line += b; }
                        line += v; line += ", ";
                        if(++on_line==16 || i+1==n){ LOGI("%s", line.c_str()); line.clear(); on_line=0; }
                    }
                    if(!vals.empty()) small_num_arrays[key] = vals;
                } else {
                    LOGI("      <%llu elements skipped>", (unsigned long long)n);
                    skip_bytes(f, n*(uint64_t)es);
                }
            }
        } else {
            std::string v = scalar_str(f, vt);
            if (key == "tokenizer.chat_template" && vt == 8) g_chat_template = v;
            if (vt == 8) LOGI("  %-50s : str  = \"%s\"", key.c_str(), trunc(esc(v), 200).c_str());
            else      LOGI("  %-50s : %-4s = %s", key.c_str(), kv_type_name(vt), v.c_str());
            if(key=="general.alignment" && vt!=8) alignment = (uint32_t)strtoul(v.c_str(),nullptr,10);
        }
    }
    if(!g_ok){ LOGE("KV parse failed"); fclose(f); return false; }
    if(alignment==0) alignment=32;

    // ---- tensor info section ----
    std::vector<TInfo> tensors;
    tensors.reserve((size_t)tensor_count);
    for(uint64_t i=0;i<tensor_count && g_ok;i++){
        TInfo t;
        t.name = rd_str(f);
        uint32_t nd = rd_u32(f);
        if(nd>8){ LOGE("bad n_dims %u for tensor %llu", nd, (unsigned long long)i); g_ok=false; break; }
        t.ne.resize(nd);
        t.nelem = 1;
        for(uint32_t d=0;d<nd;d++){ t.ne[d]=rd_u64(f); t.nelem *= t.ne[d]; }
        t.type = rd_u32(f);
        t.offs = rd_u64(f);
        int bs = blck_size(t.type), tb = type_bytes(t.type);
        t.nbytes = (bs>0 && tb>0) ? (t.nelem/(uint64_t)bs)*(uint64_t)tb : 0;
        tensors.push_back(t);
    }
    if(!g_ok){ LOGE("tensor-info parse failed"); fclose(f); return false; }

    long long after_info = _ftelli64(f);
    long long data_off   = ((after_info + alignment - 1)/alignment)*alignment;
    LOGI("--- layout ---");
    LOGI("  alignment      = %u", alignment);
    LOGI("  tensor-info end= %lld", after_info);
    LOGI("  data section   = %lld", data_off);
    fclose(f);

    // ---- type census ----
    std::map<uint32_t,int>      type_count;
    std::map<uint32_t,uint64_t> type_bytes_sum;
    uint64_t total_bytes=0, total_elems=0;
    for(const auto& t : tensors){
        type_count[t.type]++;
        type_bytes_sum[t.type] += t.nbytes;
        total_bytes += t.nbytes;
        total_elems += t.nelem;
    }
    LOGI("--- tensor type census ---");
    for(auto& kv : type_count){
        LOGI("  %-8s x%-5d  elems=%-14llu bytes=%llu (%.2f GiB)",
             ggml_type_name(kv.first), kv.second,
             (unsigned long long)0, // placeholder replaced below
             (unsigned long long)type_bytes_sum[kv.first],
             (double)type_bytes_sum[kv.first]/(1024.0*1024.0*1024.0));
    }
    LOGI("  TOTAL   tensors=%zu elems=%llu bytes=%llu (%.2f GiB)",
         tensors.size(), (unsigned long long)total_elems,
         (unsigned long long)total_bytes, (double)total_bytes/(1024.0*1024.0*1024.0));

    // ---- non-block tensors ----
    LOGI("--- non-block tensors ---");
    for(const auto& t : tensors){
        int L; std::string sfx;
        if(!split_blk(t.name,L,sfx)) print_tensor(t);
    }

    // ---- layer census ----
    std::set<int> layers;
    std::map<std::string,int> sfx_count;
    std::map<std::string,const TInfo*> sfx_example;
    for(const auto& t : tensors){
        int L; std::string sfx;
        if(split_blk(t.name,L,sfx)){
            layers.insert(L);
            sfx_count[sfx]++;
            if(!sfx_example[sfx]) sfx_example[sfx]=&t;
        }
    }
    LOGI("--- layer census ---");
    LOGI("  distinct layer indices: %zu  (min=%d max=%d)",
         layers.size(), layers.empty()?-1:*layers.begin(), layers.empty()?-1:*layers.rbegin());

    LOGI("--- per-layer tensor suffixes (%zu distinct) ---", sfx_count.size());
    for(auto& kv : sfx_count){
        const TInfo* ex = sfx_example[kv.first];
        std::string d;
        for(size_t i=0;i<ex->ne.size();i++){
            char b[32]; snprintf(b,sizeof b,"%s%llu", i?",":"", (unsigned long long)ex->ne[i]);
            d += b;
        }
        LOGI("  %-40s x%-4d  %-8s ne=[%s]", kv.first.c_str(), kv.second,
             ggml_type_name(ex->type), d.c_str());
    }

    // ---- arrays sized to layer count ----
    LOGI("--- numeric arrays with length == layer count (%zu) ---", layers.size());
    bool any=false;
    for(auto& kv : small_num_arrays){
        if(kv.second.size()==layers.size()){
            any=true;
            std::string line;
            for(size_t i=0;i<kv.second.size();i++){
                char b[24]; snprintf(b,sizeof b,"%lld%s",(long long)kv.second[i], i+1<kv.second.size()?",":"");
                line += b;
            }
            LOGI("  %s =", kv.first.c_str());
            LOGI("      %s", line.c_str());
        }
    }
    if(!any) LOGI("  (none)");

    // ---- blk.0 and blk.1 in full ----
    for(int want=0; want<=1; want++){
        LOGI("--- blk.%d tensors ---", want);
        int n=0;
        for(const auto& t : tensors){
            int L; std::string sfx;
            if(split_blk(t.name,L,sfx) && L==want){ print_tensor(t); n++; }
        }
        if(!n) LOGI("  (none in this shard)");
    }

    // ---- optional full dump ----
    if(all_tensors){
        LOGI("--- ALL %zu tensors ---", tensors.size());
        for(const auto& t : tensors) print_tensor(t);
    }
    return true;
}

// ------------------------------------------------------------------ json dump
// Second, independent parse pass for the row-1.1 metadata-contract check:
// machine-readable JSON, ALL kv values in full (never truncated).
// Consumed by tools/meta_fixture_check.py against the pinned model fixture.

static bool jw_scalar(FILE* f, FILE* o, uint32_t t){
    switch(t){
        case 0:  fprintf(o,"%u",(unsigned)rd_u8(f)); break;
        case 1:  fprintf(o,"%d",(int)(int8_t)rd_u8(f)); break;
        case 2:  fprintf(o,"%u",(unsigned)rd_u16(f)); break;
        case 3:  fprintf(o,"%d",(int)(int16_t)rd_u16(f)); break;
        case 4:  fprintf(o,"%u",rd_u32(f)); break;
        case 5:  fprintf(o,"%d",(int32_t)rd_u32(f)); break;
        case 6:  fprintf(o,"%.9g",(double)rd_f32(f)); break;
        case 7:  fputs(rd_u8(f)?"true":"false",o); break;
        case 10: fprintf(o,"%llu",(unsigned long long)rd_u64(f)); break;
        case 11: fprintf(o,"%lld",(long long)(int64_t)rd_u64(f)); break;
        case 12: fprintf(o,"%.17g",rd_f64(f)); break;
        default: g_ok=false; break;
    }
    return g_ok;
}
static void jw_str(FILE* f, FILE* o){
    uint64_t n = rd_u64(f);
    std::string s(n ? std::string() : std::string());
    s.resize((size_t)n);
    if(n && fread(&s[0],1,(size_t)n,f)!=(size_t)n) g_ok=false;
    fputc('"',o);
    for(unsigned char c : s){
        switch(c){
            case '"':  fputs("\\\"",o); break;
            case '\\': fputs("\\\\",o); break;
            case '\n': fputs("\\n",o);  break;
            case '\r': fputs("\\r",o);  break;
            case '\t': fputs("\\t",o);  break;
            default:
                if(c<0x20) fprintf(o,"\\u%04x",c); else fputc((int)c,o);
        }
    }
    fputc('"',o);
}
static bool jw_value(FILE* f, FILE* o, uint32_t t){
    if(t==8){ jw_str(f,o); return g_ok; }
    if(t==9){
        uint32_t et = rd_u32(f); uint64_t n = rd_u64(f);
        fprintf(o,"{\"elem_type\":%u,\"count\":%llu,\"items\":[",
                (unsigned)et,(unsigned long long)n);
        for(uint64_t i=0;i<n && g_ok;i++){ if(i) fputc(',',o); if(!jw_value(f,o,et)) return false; }
        fputs("]}",o); return g_ok;
    }
    return jw_scalar(f,o,t);
}
static void jw_lit(FILE* o, const std::string& s){
    // JSON-escape an in-memory string (same escaping as jw_str, no file read)
    fputc('"',o);
    for(unsigned char c : s){
        switch(c){
            case '"':  fputs("\\\"",o); break;
            case '\\': fputs("\\\\",o); break;
            case '\n': fputs("\\n",o);  break;
            case '\r': fputs("\\r",o);  break;
            case '\t': fputs("\\t",o);  break;
            default:
                if(c<0x20) fprintf(o,"\\u%04x",c); else fputc((int)c,o);
        }
    }
    fputc('"',o);
}
static bool dump_json_file(FILE* o, const std::string& path){
    g_ok = true;
    FILE* f = fopen(path.c_str(),"rb");
    if(!f){ LOGE("json: cannot open %s", path.c_str()); return false; }
    char magic[4];
    bool okh = fread(magic,1,4,f)==4 && memcmp(magic,"GGUF",4)==0;
    if(!okh){ LOGE("json: bad magic %s", path.c_str()); fclose(f); return false; }
    uint32_t version = rd_u32(f);
    uint64_t n_tensors = rd_u64(f), n_kv = rd_u64(f);
    uint64_t fsize = 0;
    { _fseeki64(f,0,SEEK_END); fsize=(uint64_t)_ftelli64(f); _fseeki64(f,24,SEEK_SET); }
    fprintf(o,"{\"path\":"); jw_lit(o, path);
    fprintf(o,",\"size\":%llu,\"gguf_version\":%u", (unsigned long long)fsize, (unsigned)version);
    fprintf(o,",\"kv\":[");
    for(uint64_t k=0;k<n_kv && g_ok;k++){
        std::string key = rd_str(f);
        uint32_t vt = rd_u32(f);
        if(!g_ok) break;
        if(k) fputc(',',o);
        fprintf(o,"["); jw_lit(o,key); fprintf(o,",%u,", (unsigned)vt);
        if(!jw_value(f,o,vt)) break;
        fprintf(o,"]");
    }
    fprintf(o,"],\"tensors\":[");
    for(uint64_t i=0;i<n_tensors && g_ok;i++){
        std::string name = rd_str(f);
        uint32_t nd = rd_u32(f);
        if(nd>8){ LOGE("json: bad n_dims %u", (unsigned)nd); g_ok=false; break; }
        uint64_t ne[8]={0};
        for(uint32_t d=0;d<nd;d++) ne[d]=rd_u64(f);
        uint32_t ttype = rd_u32(f);
        uint64_t offs  = rd_u64(f);
        if(!g_ok) break;
        if(i) fputc(',',o);
        fprintf(o,"["); jw_lit(o,name); fprintf(o,",[");
        for(uint32_t d=0;d<nd;d++) fprintf(o,"%s%llu", d?",":"", (unsigned long long)ne[d]);
        fprintf(o,"],%u,%llu]", (unsigned)ttype, (unsigned long long)offs);
    }
    fputs("]}",o);
    fclose(f);
    if(!g_ok){ LOGE("json: parse failed %s", path.c_str()); return false; }
    return true;
}

int main(int argc, char** argv){
    Log::inst().open("meta");
    if(argc<2){
        printf("usage: fnx_meta <shard1.gguf> [shard2.gguf] [--all-tensors]\n"
            "                [--chat-template OUT] [--compare-template FILE]\n");
        Log::inst().close();
        return 1;
    }
    bool all = false;
    std::vector<std::string> files;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--all-tensors") == 0) all = true;
        else if (strcmp(argv[i], "--chat-template") == 0 && i + 1 < argc) g_tpl_out = argv[++i];
        else if (strcmp(argv[i], "--compare-template") == 0 && i + 1 < argc) g_tpl_cmp = argv[++i];
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) g_json_out = argv[++i];
        else files.push_back(argv[i]);
    }
    int rc = 0;
    for (const auto& p : files) if (!dump_file(p, all)) rc = 2;

    if(!g_json_out.empty()){
        FILE* o = nullptr; fopen_s(&o, g_json_out.c_str(), "wb");
        if(!o){ LOGE("cannot write %s", g_json_out.c_str()); rc = 5; }
        else {
            fputs("{\"tool\":\"fnx_meta\",\"version\":1,\"files\":[", o);
            bool jok = true;
            for(size_t i=0;i<files.size();i++){
                if(i) fputc(',',o);
                if(!dump_json_file(o, files[i])) jok=false;
            }
            fputs("]}",o);
            fclose(o);
            LOGI("json: %s (%zu files, %s)", g_json_out.c_str(), files.size(),
                 jok?"complete":"INCOMPLETE (see errors)");
            if(!jok) rc = 5;
        }
    }

    if (!g_tpl_out.empty()) {
        if (g_chat_template.empty()) { LOGE("no tokenizer.chat_template found"); rc = 3; }
        else {
            FILE* o = nullptr; fopen_s(&o, g_tpl_out.c_str(), "wb");
            if (!o) { LOGE("cannot write %s", g_tpl_out.c_str()); rc = 3; }
            else {
                fwrite(g_chat_template.data(), 1, g_chat_template.size(), o);
                fclose(o);
                LOGI("chat_template: %zu bytes -> %s (raw, unmodified)",
                    g_chat_template.size(), g_tpl_out.c_str());
            }
        }
    }
    if (!g_tpl_cmp.empty()) {
        FILE* c = nullptr; fopen_s(&c, g_tpl_cmp.c_str(), "rb");
        if (!c) { LOGE("cannot open %s", g_tpl_cmp.c_str()); rc = 3; }
        else {
            std::string have; char b[8192]; size_t n;
            while ((n = fread(b, 1, sizeof b, c)) > 0) have.append(b, n);
            fclose(c);
            auto strip_cr = [](const std::string& s) {
                std::string o; o.reserve(s.size());
                for (char c : s) if (c != '\r') o += c;
                return o;
                };
            if (have == g_chat_template) {
                LOGI("chat_template COMPARE: IDENTICAL (%zu bytes)", have.size());
            }
            else if (strip_cr(have) == strip_cr(g_chat_template)) {
                LOGI("chat_template COMPARE: IDENTICAL after CR strip "
                    "(model=%zu file=%zu, %zu CR bytes -- CRLF checkout)",
                    g_chat_template.size(), have.size(),
                    have.size() - g_chat_template.size());
            }
            else {
                size_t i = 0; while (i < have.size() && i < g_chat_template.size() && have[i] == g_chat_template[i]) ++i;
                LOGE("chat_template COMPARE: DIFFER  model=%zu file=%zu  first diff at byte %zu",
                    g_chat_template.size(), have.size(), i);
                const size_t a = i > 40 ? i - 40 : 0;
                LOGE("  model: ...%s...", esc(g_chat_template.substr(a, 120)).c_str());
                LOGE("  file : ...%s...", esc(have.substr(a, 120)).c_str());
                rc = 4;
            }
        }
    }
    LOGI("exit code %d", rc);
    Log::inst().close();
    return rc;
}