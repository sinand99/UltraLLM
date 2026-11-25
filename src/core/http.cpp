// http.cpp
#include "http.h"
#include "metrics.h"
#include "log.h"
#include <winsock2.h>
#include <ws2tcpip.h>
#include <sstream>
#include <algorithm>
#include <cstring>
#pragma comment(lib, "ws2_32.lib")

namespace fnx {
static const char* kHtml = R"FNX(<!doctype html><html><head><meta charset="utf-8"><title>fnx</title>
<style>
body{background:#0d1117;color:#c9d1d9;font:14px/1.45 Consolas,monospace;margin:24px}
h1{color:#58a6ff;font-size:18px} .grid{display:flex;gap:16px;flex-wrap:wrap}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px 18px;min-width:190px}
.big{font-size:34px;color:#3fb950;font-weight:bold} .lbl{color:#8b949e;font-size:12px;text-transform:uppercase}
.sub{color:#8b949e;font-size:12px} canvas{background:#161b22;border:1px solid #30363d;border-radius:8px;margin-top:16px}
pre{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;max-height:320px;overflow:auto;font-size:12px}
.bar{height:8px;background:#21262d;border-radius:4px;overflow:hidden;margin-top:6px}.bar>i{display:block;height:8px;background:#58a6ff}
</style></head><body>
<h1>fnx — live engine monitor</h1>
<div class="grid">
 <div class="card"><div class="lbl">Prefill tok/s</div><div class="big" id="pf">0</div></div>
 <div class="card"><div class="lbl">Decode tok/s</div><div class="big" id="dc">0</div></div>
 <div class="card"><div class="lbl">Phase</div><div id="ph" style="font-size:20px">-</div><div class="sub" id="ttft"></div></div>
 <div class="card"><div class="lbl">Context</div><div id="ctx" style="font-size:20px">0</div><div class="bar"><i id="ctxb"></i></div></div>
 <div class="card"><div class="lbl">Prefix cache hit</div><div id="ch" style="font-size:20px">0%</div><div class="sub" id="ct"></div></div>
 <div class="card"><div class="lbl">Expert cache</div><div id="eh" style="font-size:20px">0%</div><div class="sub" id="ec"></div></div>
 <div class="card"><div class="lbl">VRAM</div><div id="vr" style="font-size:16px">-</div><div class="bar"><i id="vrb"></i></div></div>
 <div class="card"><div class="lbl">RAM</div><div id="rm" style="font-size:16px">-</div><div class="bar"><i id="rmb"></i></div></div>
 <div class="card"><div class="lbl">Tensor TFLOPS (F16/BF16/TF32)</div><div id="mma" style="font-size:16px">-</div><div class="sub" id="pcie"></div></div>
 <div class="card"><div class="lbl">PLE rows</div><div id="ple" style="font-size:16px">-</div></div>
</div>
<canvas id="cv" width="1100" height="220"></canvas>
<pre id="log"></pre>
<script>
const $=id=>document.getElementById(id);
function draw(s){const c=$('cv'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
 if(!s.length)return;let mx=10;for(const p of s)mx=Math.max(mx,p[1],p[2]);
 x.strokeStyle='#30363d';x.beginPath();x.moveTo(0,c.height-20);x.lineTo(c.width,c.height-20);x.stroke();
 const line=(idx,col)=>{x.strokeStyle=col;x.beginPath();s.forEach((p,i)=>{const X=i/(s.length-1||1)*c.width,Y=c.height-20-(p[idx]/mx)*(c.height-30);i?x.lineTo(X,Y):x.moveTo(X,Y)});x.stroke()};
 line(1,'#58a6ff');line(2,'#3fb950');x.fillStyle='#8b949e';x.fillText('peak '+mx.toFixed(0)+' tok/s  (blue=prefill, green=decode)',8,14);}
const es=new EventSource('/events');
es.onmessage=e=>{const m=JSON.parse(e.data);
 $('pf').textContent=m.prefill.toFixed(1);$('dc').textContent=m.decode.toFixed(1);
 $('ph').textContent=m.phase;$('ttft').textContent='TTFT '+m.ttft_ms.toFixed(0)+' ms';
 $('ctx').textContent=m.ctx.toLocaleString()+' / '+m.ctx_max.toLocaleString();
 $('ctxb').style.width=(100*m.ctx/m.ctx_max)+'%';
 $('ch').textContent=m.cache_hit_pct.toFixed(1)+'%';$('ct').textContent=m.cached_tokens.toLocaleString()+' / '+m.prompt_tokens.toLocaleString()+' prompt tok';
 $('eh').textContent=m.expert_hit_pct.toFixed(1)+'%';$('ec').textContent=m.expert_count+' experts, '+m.expert_mb+' MiB';
 $('vr').textContent=(m.vram_used_mb/1024).toFixed(2)+' / '+(m.vram_total_mb/1024).toFixed(2)+' GiB';
 $('vrb').style.width=(100*m.vram_used_mb/(m.vram_total_mb||1))+'%';
 $('rm').textContent=(m.ram_used_mb/1024).toFixed(1)+' / '+(m.ram_total_mb/1024).toFixed(1)+' GiB';
 $('rmb').style.width=(100*m.ram_used_mb/(m.ram_total_mb||1))+'%';
 $('mma').textContent=m.mma_f16.toFixed(1)+' / '+m.mma_bf16.toFixed(1)+' / '+m.mma_tf32.toFixed(1);
 $('pcie').textContent='PCIe '+m.pcie_gbps.toFixed(1)+' GB/s';
 $('ple').textContent=m.ple_hit_pct.toFixed(1)+'% hit, '+m.ple_lat_us.toFixed(0)+' µs/token';
 $('log').textContent=m.log.join('\n');$('log').scrollTop=$('log').scrollHeight;draw(m.samples);};
</script></body></html>)FNX";

static bool send_all(SOCKET s, const char* p, size_t n) {
    while (n) { int k = send(s, p, (int)std::min<size_t>(n, 1<<16), 0); if (k <= 0) return false; p += k; n -= k; }
    return true;
}
static void send_resp(SOCKET s, const char* ctype, const std::string& body, const char* extra = "") {
    char hdr[512];
    snprintf(hdr, sizeof(hdr), "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n",
             ctype, body.size(), extra);
    send_all(s, hdr, strlen(hdr)); send_all(s, body.data(), body.size());
}

bool Dashboard::start(int port) {
    WSADATA w; WSAStartup(MAKEWORD(2,2), &w);
    port_ = port;
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((u_short)port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    int one = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));
    if (bind(ls, (sockaddr*)&a, sizeof(a)) == SOCKET_ERROR) { LOGE("dashboard: bind :%d failed (%d)", port, WSAGetLastError()); closesocket(ls); return false; }
    listen(ls, 16); listen_ = (uintptr_t)ls; run_ = true;
    th_ = std::thread([this]{ accept_loop(); });
    LOGI("dashboard: http://127.0.0.1:%d  (SSE /events, JSON /api/metrics)", port);
    return true;
}
void Dashboard::stop() {
    if (!run_.exchange(false)) return;
    if (listen_ != (uintptr_t)~0ull) closesocket((SOCKET)listen_);
    if (th_.joinable()) th_.join();
}
void Dashboard::accept_loop() {
    while (run_) {
        SOCKET c = accept((SOCKET)listen_, nullptr, nullptr);
        if (c == INVALID_SOCKET) break;
        std::thread([this, c]{ client((void*)c); }).detach();
    }
}
void Dashboard::client(void* vs) {
    SOCKET s = (SOCKET)vs;
    char req[4096]; int n = recv(s, req, sizeof(req)-1, 0);
    if (n <= 0) { closesocket(s); return; }
    req[n] = 0;
    std::string path = "/";
    if (!strncmp(req, "GET ", 4)) { char* sp = strchr(req+4, ' '); if (sp) path.assign(req+4, sp); }
    LOGD("http: %s", path.c_str());
    if (path == "/" || path == "/index.html") send_resp(s, "text/html; charset=utf-8", kHtml);
    else if (path == "/api/metrics") send_resp(s, "application/json", Metrics::inst().json(), "Access-Control-Allow-Origin: *\r\n");
    else if (path == "/health") send_resp(s, "text/plain", "ok");
    else if (path == "/events") {
        const char* h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n";
        if (send_all(s, h, strlen(h))) {
            while (run_) {
                std::string j = "data: " + Metrics::inst().json() + "\n\n";
                if (!send_all(s, j.data(), j.size())) break;
                Sleep(250);
            }
        }
    } else send_resp(s, "text/plain", "not found");
    closesocket(s);
}
} // namespace fnx