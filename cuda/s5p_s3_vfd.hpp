#pragma once
// ============================================================================
// Native C++ Zero-Disk S3 HTTP-Range HDF5 Virtual File Driver (s5p_s3_vfd.hpp)
//
// Streams Copernicus Data Space Ecosystem (CDSE) Sentinel-5P L1B/L2 NetCDF4
// files directly from s3://eodata/Sentinel-5P/... into RAM over persistent
// HTTP/1.1 Keep-Alive Range GETs with:
//   - AWS Signature Version 4 (OpenSSL HMAC-SHA256)
//   - Coalesced 8 MB (configurable via DISAMAR_S3_PAGE_MB) x 8-slot LRU cache
//     (64 MB RAM max/file -> ~20 consecutive scanlines per GET, 0.00 GB disk!)
//   - Automatic fallback to ~/.cdse_s3.env when AWS_* env vars are unset
//   - Transparent pass-through to normal H5Fopen() for local filesystem paths!
// ============================================================================
#include <hdf5.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <deque>
#include <atomic>
#include <algorithm>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

#ifdef HAVE_S3_VFD
#include <curl/curl.h>
#include <openssl/hmac.h>
#include <openssl/sha.h>
#endif

namespace s5p_s3 {

inline bool is_remote_url(const std::string& p) {
    return (p.rfind("s3://", 0) == 0) || (p.rfind("https://", 0) == 0) || (p.rfind("http://", 0) == 0);
}

#ifdef HAVE_S3_VFD

struct S3Creds {
    std::string access_key;
    std::string secret_key;
    std::string region = "default";
    std::string endpoint = "eodata.dataspace.copernicus.eu";
    bool loaded = false;
};

inline std::string trim_quotes(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t i = 0; while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    s = s.substr(i);
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

inline const S3Creds& get_creds() {
    static S3Creds creds;
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
    if (creds.loaded) return creds;

    auto read_env = [](const char* k) -> std::string {
        const char* v = getenv(k);
        return v ? std::string(v) : std::string();
    };
    creds.access_key = read_env("AWS_ACCESS_KEY_ID");
    creds.secret_key = read_env("AWS_SECRET_ACCESS_KEY");
    std::string reg  = read_env("AWS_DEFAULT_REGION");
    std::string ep   = read_env("S3_ENDPOINT_URL");
    if (!reg.empty()) creds.region = reg;
    if (!ep.empty()) {
        if (ep.rfind("https://", 0) == 0) ep = ep.substr(8);
        else if (ep.rfind("http://", 0) == 0) ep = ep.substr(7);
        while (!ep.empty() && ep.back() == '/') ep.pop_back();
        creds.endpoint = ep;
    }

    // Fallback: parse ~/.cdse_s3.env if credentials are not in process env
    if (creds.access_key.empty() || creds.secret_key.empty()) {
        const char* home = getenv("HOME");
        if (home) {
            std::ifstream fin(std::string(home) + "/.cdse_s3.env");
            std::string line;
            while (std::getline(fin, line)) {
                if (line.rfind("export ", 0) == 0) line = line.substr(7);
                size_t eq = line.find('=');
                if (eq == std::string::npos) continue;
                std::string k = trim_quotes(line.substr(0, eq));
                std::string v = trim_quotes(line.substr(eq + 1));
                if (k == "AWS_ACCESS_KEY_ID" && creds.access_key.empty()) creds.access_key = v;
                else if (k == "AWS_SECRET_ACCESS_KEY" && creds.secret_key.empty()) creds.secret_key = v;
                else if (k == "AWS_DEFAULT_REGION" && reg.empty() && !v.empty()) creds.region = v;
                else if (k == "S3_ENDPOINT_URL" && ep.empty() && !v.empty()) {
                    if (v.rfind("https://", 0) == 0) v = v.substr(8);
                    while (!v.empty() && v.back() == '/') v.pop_back();
                    creds.endpoint = v;
                }
            }
        }
    }
    creds.loaded = true;
    return creds;
}

inline std::string to_hex(const unsigned char* data, size_t len) {
    static const char* H = "0123456789abcdef";
    std::string out(len * 2, '0');
    for (size_t i = 0; i < len; ++i) {
        out[2 * i]     = H[(data[i] >> 4) & 0xF];
        out[2 * i + 1] = H[data[i] & 0xF];
    }
    return out;
}

inline std::string sha256_hex(const std::string& s) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(s.data()), s.size(), hash);
    return to_hex(hash, SHA256_DIGEST_LENGTH);
}

inline std::vector<unsigned char> hmac_sha256(const void* key, int key_len, const std::string& msg) {
    std::vector<unsigned char> out(EVP_MAX_MD_SIZE);
    unsigned int out_len = 0;
    HMAC(EVP_sha256(), key, key_len,
         reinterpret_cast<const unsigned char*>(msg.data()), msg.size(),
         out.data(), &out_len);
    out.resize(out_len);
    return out;
}

inline void sign_aws_v4(
    const std::string& method,
    const std::string& host,
    const std::string& canonical_uri,
    const S3Creds& creds,
    std::string& out_amz_date,
    std::string& out_payload_hash,
    std::string& out_auth)
{
    static const std::string EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    out_payload_hash = EMPTY_SHA256;

    time_t now = time(nullptr);
    struct tm gmt{};
    gmtime_r(&now, &gmt);
    char d_iso[32], d_short[16];
    strftime(d_iso, sizeof(d_iso), "%Y%m%dT%H%M%SZ", &gmt);
    strftime(d_short, sizeof(d_short), "%Y%m%d", &gmt);
    out_amz_date = d_iso;
    std::string date_stamp = d_short;

    std::string canonical_headers =
        "host:" + host + "\n" +
        "x-amz-content-sha256:" + EMPTY_SHA256 + "\n" +
        "x-amz-date:" + out_amz_date + "\n";
    std::string signed_headers = "host;x-amz-content-sha256;x-amz-date";
    std::string canonical_request =
        method + "\n" +
        canonical_uri + "\n" +
        "\n" +
        canonical_headers + "\n" +
        signed_headers + "\n" +
        EMPTY_SHA256;

    std::string scope = date_stamp + "/" + creds.region + "/s3/aws4_request";
    std::string string_to_sign =
        "AWS4-HMAC-SHA256\n" +
        out_amz_date + "\n" +
        scope + "\n" +
        sha256_hex(canonical_request);

    std::string k_init = "AWS4" + creds.secret_key;
    auto k_date    = hmac_sha256(k_init.data(), (int)k_init.size(), date_stamp);
    auto k_region  = hmac_sha256(k_date.data(), (int)k_date.size(), creds.region);
    auto k_service = hmac_sha256(k_region.data(), (int)k_region.size(), "s3");
    auto k_signing = hmac_sha256(k_service.data(), (int)k_service.size(), "aws4_request");
    auto sig       = hmac_sha256(k_signing.data(), (int)k_signing.size(), string_to_sign);

    out_auth = "AWS4-HMAC-SHA256 Credential=" + creds.access_key + "/" + scope +
               ", SignedHeaders=" + signed_headers +
               ", Signature=" + to_hex(sig.data(), sig.size());
}

struct SharedPageSlot {
    std::string url;
    uint64_t page_idx = UINT64_MAX;
    uint64_t lru_tick = 0;
    size_t   valid_len = 0;
    std::vector<uint8_t> data;
};

struct PageKey {
    std::string url;
    uint64_t page_idx;
    bool operator==(const PageKey& o) const { return page_idx == o.page_idx && url == o.url; }
};
struct PageKeyHash {
    size_t operator()(const PageKey& k) const {
        return std::hash<std::string>{}(k.url) ^ (std::hash<uint64_t>{}(k.page_idx) * 11400714819323198485ull);
    }
};

struct SharedPageCache {
    static constexpr size_t MAX_SLOTS = 64; // 64 x 8 MB = 512 MB RAM max across entire process!
    std::mutex mtx;
    std::condition_variable cv;
    uint64_t tick = 0;
    std::vector<SharedPageSlot> slots;
    std::unordered_set<PageKey, PageKeyHash> inflight;
    SharedPageCache() : slots(MAX_SLOTS) {}
};

inline SharedPageCache& shared_cache() {
    static SharedPageCache c;
    return c;
}

struct StreamCursor {
    uint64_t last_pg = UINT64_MAX;
    uint64_t touch = 0;
    int streak = 0;
};

struct S3VfdFile {
    H5FD_t pub; // MUST be first field for HDF5 VFL!
    std::string orig_url;
    std::string url;
    std::string host;
    std::string canonical_uri;
    bool use_sigv4 = true;
    haddr_t eoa = 0;
    haddr_t eof = 0;
    size_t page_size = 8ull * 1024ull * 1024ull; // 8 MB coalesced read-ahead
    uint64_t n_gets = 0;
    uint64_t n_hits = 0;
    uint64_t bytes_fetched = 0;
    StreamCursor streams[4];
    uint64_t stream_tick = 0;
    CURL* curl = nullptr;
    std::mutex curl_mtx;
};

inline std::atomic<uint64_t>& global_s3_gets()  { static std::atomic<uint64_t> v{0}; return v; }
inline std::atomic<uint64_t>& global_s3_bytes() { static std::atomic<uint64_t> v{0}; return v; }

struct UrlFetchStats {
    uint64_t gets = 0;
    uint64_t bytes = 0;
};
inline std::mutex& url_stats_mtx() { static std::mutex m; return m; }
inline std::unordered_map<std::string, UrlFetchStats>& url_stats_map() {
    static std::unordered_map<std::string, UrlFetchStats> m;
    return m;
}

inline size_t curl_write_vec(void* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t n = size * nmemb;
    auto* buf = static_cast<std::vector<uint8_t>*>(userdata);
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    buf->insert(buf->end(), p, p + n);
    return n;
}

inline size_t curl_discard(void*, size_t size, size_t nmemb, void*) {
    return size * nmemb;
}

inline const std::string& get_earthdata_token() {
    static std::string tok;
    static bool init = false;
    if (!init) {
        init = true;
        if (const char* e = getenv("EARTHDATA_TOKEN")) {
            tok = e;
        } else if (const char* h = getenv("HOME")) {
            FILE* f = fopen((std::string(h) + "/.earthdata_token").c_str(), "rb");
            if (f) {
                char buf[4096];
                size_t n = fread(buf, 1, sizeof(buf) - 1, f);
                fclose(f);
                buf[n] = '\0';
                tok = buf;
            }
        }
        while (!tok.empty() && (tok.back() == '\n' || tok.back() == '\r' || tok.back() == ' ')) tok.pop_back();
    }
    return tok;
}

inline size_t curl_header_content_range(char* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t n = size * nmemb;
    std::string line(ptr, n);
    // Match "Content-Range: bytes 0-0/1873265994" (case-insensitive)
    for (char& c : line) c = (char)tolower((unsigned char)c);
    auto pos = line.find("content-range:");
    if (pos != std::string::npos) {
        auto sl = line.find('/', pos);
        if (sl != std::string::npos) {
            uint64_t tot = strtoull(line.c_str() + sl + 1, nullptr, 10);
            if (tot > 0) *static_cast<uint64_t*>(userdata) = tot;
        }
    }
    return n;
}

inline bool s3_http_head_size(S3VfdFile* f, uint64_t& out_size) {
    const auto& creds = get_creds();
    const auto& ed_tok = get_earthdata_token();
    bool is_earthdata = (!f->use_sigv4 && !ed_tok.empty() && f->url.find("earthdatacloud.nasa.gov") != std::string::npos);

    for (int attempt = 0; attempt < 3; ++attempt) {
        curl_easy_reset(f->curl);
        curl_easy_setopt(f->curl, CURLOPT_URL, f->url.c_str());
        curl_easy_setopt(f->curl, CURLOPT_WRITEFUNCTION, curl_discard);
        curl_easy_setopt(f->curl, CURLOPT_CONNECTTIMEOUT, 20L);
        curl_easy_setopt(f->curl, CURLOPT_TIMEOUT, 60L);
        curl_easy_setopt(f->curl, CURLOPT_TCP_KEEPALIVE, 1L);
        curl_easy_setopt(f->curl, CURLOPT_FOLLOWLOCATION, 1L);

        uint64_t cr_total = 0;
        struct curl_slist* hdrs = nullptr;
        if (is_earthdata) {
            // Earthdata Cloud redirects GET Range: bytes=0-0 to a presigned S3 URL!
            curl_easy_setopt(f->curl, CURLOPT_HEADERFUNCTION, curl_header_content_range);
            curl_easy_setopt(f->curl, CURLOPT_HEADERDATA, &cr_total);
            hdrs = curl_slist_append(hdrs, "Range: bytes=0-0");
            hdrs = curl_slist_append(hdrs, ("Authorization: Bearer " + ed_tok).c_str());
            curl_easy_setopt(f->curl, CURLOPT_HTTPHEADER, hdrs);
        } else {
            curl_easy_setopt(f->curl, CURLOPT_NOBODY, 1L);
            if (f->use_sigv4 && !creds.access_key.empty()) {
                std::string amz_date, payload_hash, auth;
                sign_aws_v4("HEAD", f->host, f->canonical_uri, creds, amz_date, payload_hash, auth);
                hdrs = curl_slist_append(hdrs, ("x-amz-date: " + amz_date).c_str());
                hdrs = curl_slist_append(hdrs, ("x-amz-content-sha256: " + payload_hash).c_str());
                hdrs = curl_slist_append(hdrs, ("Authorization: " + auth).c_str());
                curl_easy_setopt(f->curl, CURLOPT_HTTPHEADER, hdrs);
            }
        }

        CURLcode rc = curl_easy_perform(f->curl);
        long http_code = 0;
        curl_off_t cl = -1;
        char* eff_url = nullptr;
        curl_easy_getinfo(f->curl, CURLINFO_RESPONSE_CODE, &http_code);
        curl_easy_getinfo(f->curl, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &cl);
        curl_easy_getinfo(f->curl, CURLINFO_EFFECTIVE_URL, &eff_url);
        if (hdrs) curl_slist_free_all(hdrs);

        if (rc == CURLE_OK && http_code >= 200 && http_code < 300) {
            if (is_earthdata && cr_total > 0) {
                out_size = cr_total;
                if (eff_url && eff_url[0]) f->url = eff_url; // cache presigned S3 URL!
                return true;
            }
            if (cl > 0) {
                out_size = (uint64_t)cl;
                if (eff_url && eff_url[0] && !f->use_sigv4) f->url = eff_url;
                return true;
            }
        }
        if (attempt == 2) {
            fprintf(stderr, "[S3-VFD] HEAD/probe failed for %s: curl=%d (%s) http=%ld cl=%lld cr=%llu\n",
                    f->url.c_str(), (int)rc, curl_easy_strerror(rc), http_code, (long long)cl, (unsigned long long)cr_total);
        }
    }
    return false;
}

inline bool s3_http_get_range_raw(
    CURL* curl,
    const std::string& url,
    const std::string& host,
    const std::string& canonical_uri,
    bool use_sigv4,
    uint64_t off,
    uint64_t len,
    std::vector<uint8_t>& out)
{
    if (len == 0) { out.clear(); return true; }
    const auto& creds = get_creds();
    char range_hdr[96];
    snprintf(range_hdr, sizeof(range_hdr), "Range: bytes=%llu-%llu",
             (unsigned long long)off, (unsigned long long)(off + len - 1));

    for (int attempt = 0; attempt < 4; ++attempt) {
        out.clear();
        out.reserve(len);
        curl_easy_reset(curl);
        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_vec);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &out);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 20L);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 120L);
        curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

        struct curl_slist* hdrs = nullptr;
        hdrs = curl_slist_append(hdrs, range_hdr);
        if (use_sigv4 && !creds.access_key.empty()) {
            std::string amz_date, payload_hash, auth;
            sign_aws_v4("GET", host, canonical_uri, creds, amz_date, payload_hash, auth);
            hdrs = curl_slist_append(hdrs, ("x-amz-date: " + amz_date).c_str());
            hdrs = curl_slist_append(hdrs, ("x-amz-content-sha256: " + payload_hash).c_str());
            hdrs = curl_slist_append(hdrs, ("Authorization: " + auth).c_str());
        }
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);

        CURLcode rc = curl_easy_perform(curl);
        long http_code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
        curl_slist_free_all(hdrs);

        if (rc == CURLE_OK && (http_code == 206 || http_code == 200) && out.size() >= len) {
            global_s3_gets().fetch_add(1, std::memory_order_relaxed);
            global_s3_bytes().fetch_add(out.size(), std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> sm(url_stats_mtx());
                auto& st = url_stats_map()[url];
                st.gets++;
                st.bytes += out.size();
            }
            return true;
        }
        if (attempt == 3) {
            fprintf(stderr, "[S3-VFD] GET %s failed for %s: curl=%d (%s) http=%ld got=%zu/%llu\n",
                    range_hdr, url.c_str(), (int)rc, curl_easy_strerror(rc), http_code,
                    out.size(), (unsigned long long)len);
        }
    }
    return false;
}

inline bool s3_http_get_range(S3VfdFile* f, uint64_t off, uint64_t len, std::vector<uint8_t>& out) {
    bool ok = s3_http_get_range_raw(f->curl, f->url, f->host, f->canonical_uri, f->use_sigv4, off, len, out);
    if (ok) {
        f->n_gets++;
        f->bytes_fetched += out.size();
    }
    return ok;
}

// Persistent 5-thread parallel S3 Range prefetch pool (saturates full bandwidth on sequential streams!)
struct PrefetchTask {
    std::string url, host, canonical_uri;
    bool use_sigv4 = true;
    uint64_t page_idx = 0;
    uint64_t p_start = 0;
    uint64_t p_len = 0;
};

struct S3PrefetchPool {
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<PrefetchTask> queue;
    std::vector<std::thread> workers;
    bool stopping = false;
    int n_threads = 6;

    S3PrefetchPool() {
        // Ensure shared singletons are constructed BEFORE workers so C++ tears down workers FIRST!
        (void)shared_cache();
        (void)url_stats_mtx();
        (void)url_stats_map();
        if (const char* env_t = getenv("DISAMAR_S3_THREADS")) {
            int v = atoi(env_t);
            if (v >= 0 && v <= 12) n_threads = v;
        }
        workers.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }
    ~S3PrefetchPool() {
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            stopping = true;
        }
        q_cv.notify_all();
        for (auto& t : workers) if (t.joinable()) t.join();
    }

    void worker_loop() {
        CURL* curl = curl_easy_init();
        if (!curl) return;
        auto& sc = shared_cache();
        while (true) {
            PrefetchTask task;
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [this]() { return stopping || !queue.empty(); });
                if (stopping && queue.empty()) break;
                task = std::move(queue.front());
                queue.pop_front();
            }
            std::vector<uint8_t> fetched;
            bool ok = s3_http_get_range_raw(curl, task.url, task.host, task.canonical_uri,
                                            task.use_sigv4, task.p_start, task.p_len, fetched);
            {
                std::lock_guard<std::mutex> lk(sc.mtx);
                if (ok) {
                    int lru_slot = 0;
                    uint64_t min_tick = UINT64_MAX;
                    for (int i = 0; i < (int)sc.slots.size(); ++i) {
                        if (sc.slots[i].page_idx == task.page_idx && sc.slots[i].url == task.url) {
                            lru_slot = i; break;
                        }
                        if (sc.slots[i].page_idx == UINT64_MAX) { lru_slot = i; break; }
                        if (sc.slots[i].lru_tick < min_tick) { min_tick = sc.slots[i].lru_tick; lru_slot = i; }
                    }
                    sc.slots[lru_slot].url       = task.url;
                    sc.slots[lru_slot].page_idx  = task.page_idx;
                    sc.slots[lru_slot].valid_len = fetched.size();
                    sc.slots[lru_slot].lru_tick  = ++sc.tick;
                    sc.slots[lru_slot].data.swap(fetched);
                }
                sc.inflight.erase(PageKey{task.url, task.page_idx});
            }
            sc.cv.notify_all();
        }
        curl_easy_cleanup(curl);
    }

    void maybe_prefetch(const S3VfdFile* f, uint64_t next_pg) {
        if (n_threads <= 0) return;
        uint64_t p_start = next_pg * f->page_size;
        if (p_start >= (uint64_t)f->eof) return;
        uint64_t p_len = std::min((uint64_t)f->page_size, (uint64_t)f->eof - p_start);
        auto& sc = shared_cache();
        PageKey pk{f->url, next_pg};
        {
            std::lock_guard<std::mutex> lk(sc.mtx);
            for (const auto& s : sc.slots) {
                if (s.page_idx == next_pg && s.url == f->url) return; // already cached
            }
            if (sc.inflight.count(pk)) return; // already in-flight
            sc.inflight.insert(pk);
        }
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            queue.push_back(PrefetchTask{f->url, f->host, f->canonical_uri, f->use_sigv4, next_pg, p_start, p_len});
        }
        q_cv.notify_one();
    }
};

inline S3PrefetchPool& prefetch_pool() {
    static S3PrefetchPool pool;
    return pool;
}

// ---------- HDF5 VFL callbacks ----------
inline H5FD_t* vfd_open(const char* name, unsigned flags, hid_t /*fapl*/, haddr_t maxaddr) {
    if (!name || (flags & (H5F_ACC_RDWR | H5F_ACC_CREAT | H5F_ACC_TRUNC))) {
        fprintf(stderr, "[S3-VFD] Only read-only access is supported for remote S3 HDF5 files\n");
        return nullptr;
    }
    static std::once_flag curl_init_flag;
    std::call_once(curl_init_flag, []() { curl_global_init(CURL_GLOBAL_ALL); });

    const auto& creds = get_creds();
    auto* f = new S3VfdFile();
    memset(&f->pub, 0, sizeof(H5FD_t));
    f->orig_url = name;
    f->curl = curl_easy_init();
    if (!f->curl) { delete f; return nullptr; }

    // Parse s3://bucket/key  OR  https://host/path
    if (f->orig_url.rfind("s3://", 0) == 0) {
        std::string rest = f->orig_url.substr(5); // bucket/key
        while (!rest.empty() && rest.front() == '/') rest.erase(rest.begin());
        f->host = creds.endpoint;
        f->canonical_uri = "/" + rest;
        f->url = "https://" + f->host + f->canonical_uri;
        f->use_sigv4 = true;
    } else if (f->orig_url.rfind("https://", 0) == 0 || f->orig_url.rfind("http://", 0) == 0) {
        size_t p0 = f->orig_url.find("://") + 3;
        size_t sl = f->orig_url.find('/', p0);
        f->host = (sl == std::string::npos) ? f->orig_url.substr(p0) : f->orig_url.substr(p0, sl - p0);
        f->canonical_uri = (sl == std::string::npos) ? "/" : f->orig_url.substr(sl);
        f->url = f->orig_url;
        f->use_sigv4 = (f->host == creds.endpoint && !creds.access_key.empty());
    } else {
        curl_easy_cleanup(f->curl);
        delete f;
        return nullptr;
    }

    // Cache HEAD Content-Length per URL across repeated opens in the same process!
    static std::mutex head_mtx;
    static std::unordered_map<std::string, uint64_t> head_cache;
    uint64_t sz = 0;
    {
        std::lock_guard<std::mutex> lk(head_mtx);
        auto it = head_cache.find(f->url);
        if (it != head_cache.end()) sz = it->second;
    }
    if (sz == 0) {
        if (!s3_http_head_size(f, sz) || sz == 0 || (maxaddr != HADDR_UNDEF && sz > maxaddr)) {
            curl_easy_cleanup(f->curl);
            delete f;
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(head_mtx);
        head_cache[f->url] = sz;
    }
    f->eof = (haddr_t)sz;
    f->eoa = (haddr_t)sz;

    // Configurable coalesced page size (default 8 MB x 32 shared RAM slots = 256 MB max!)
    size_t page_mb = 8;
    if (const char* env_mb = getenv("DISAMAR_S3_PAGE_MB")) {
        int v = atoi(env_mb);
        if (v >= 1 && v <= 64) page_mb = (size_t)v;
    }
    f->page_size = std::min<size_t>((size_t)sz, page_mb * (size_t)(1024 * 1024));
    if (f->page_size < 65536) f->page_size = (size_t)sz;

    // Basename for concise telemetry
    size_t bpos = f->orig_url.find_last_of('/');
    std::string bname = (bpos != std::string::npos) ? f->orig_url.substr(bpos + 1) : f->orig_url;
    printf("[S3-VFD] Opened zero-disk stream %s (%.1f MB remote, %zu MB pages x %d prefetch threads, 0.00 GB disk)\n",
           bname.c_str(), sz / (1024.0 * 1024.0), std::max<size_t>(1, (f->page_size + 524288) / (1024 * 1024)), prefetch_pool().n_threads);
    return reinterpret_cast<H5FD_t*>(f);
}

inline herr_t vfd_close(H5FD_t* _file) {
    auto* f = reinterpret_cast<S3VfdFile*>(_file);
    if (!f) return 0;
    size_t bpos = f->orig_url.find_last_of('/');
    std::string bname = (bpos != std::string::npos) ? f->orig_url.substr(bpos + 1) : f->orig_url;
    uint64_t tot_gets = f->n_gets, tot_bytes = f->bytes_fetched;
    {
        std::lock_guard<std::mutex> sm(url_stats_mtx());
        auto it = url_stats_map().find(f->url);
        if (it != url_stats_map().end()) {
            tot_gets = std::max(tot_gets, it->second.gets);
            tot_bytes = std::max(tot_bytes, it->second.bytes);
        }
    }
    double dl_mb  = tot_bytes / (1024.0 * 1024.0);
    double tot_mb = (double)f->eof / (1024.0 * 1024.0);
    double pct    = (tot_mb > 0.0) ? (100.0 * dl_mb / tot_mb) : 0.0;
    printf("[S3-VFD] Closed %s | %llu HTTP GETs, %.1f / %.1f MB streamed (%.1f%% of file, %.1f%% traffic saved, 0.00 GB disk!)\n",
           bname.c_str(), (unsigned long long)tot_gets, dl_mb, tot_mb, pct, std::max(0.0, 100.0 - pct));
    if (f->curl) curl_easy_cleanup(f->curl);
    delete f;
    return 0;
}

inline int vfd_cmp(const H5FD_t* _f1, const H5FD_t* _f2) {
    const auto* f1 = reinterpret_cast<const S3VfdFile*>(_f1);
    const auto* f2 = reinterpret_cast<const S3VfdFile*>(_f2);
    if (f1->url < f2->url) return -1;
    if (f1->url > f2->url) return 1;
    return 0;
}

inline herr_t vfd_query(const H5FD_t*, unsigned long* flags) {
    if (flags) *flags = H5FD_FEAT_DATA_SIEVE;
    return 0;
}

inline haddr_t vfd_get_eoa(const H5FD_t* _file, H5FD_mem_t) {
    return reinterpret_cast<const S3VfdFile*>(_file)->eoa;
}
inline herr_t vfd_set_eoa(H5FD_t* _file, H5FD_mem_t, haddr_t addr) {
    reinterpret_cast<S3VfdFile*>(_file)->eoa = addr;
    return 0;
}
inline haddr_t vfd_get_eof(const H5FD_t* _file, H5FD_mem_t) {
    return reinterpret_cast<const S3VfdFile*>(_file)->eof;
}

inline herr_t vfd_read(H5FD_t* _file, H5FD_mem_t, hid_t, haddr_t addr, size_t size, void* buf) {
    auto* f = reinterpret_cast<S3VfdFile*>(_file);
    if (!f || !buf) return -1;
    if (size == 0) return 0;
    if (addr >= f->eof) {
        memset(buf, 0, size);
        return 0;
    }

    auto& sc = shared_cache();
    uint8_t* dst = static_cast<uint8_t*>(buf);
    uint64_t cur = (uint64_t)addr;
    size_t rem = size;

    while (rem > 0) {
        if (cur >= (uint64_t)f->eof) {
            memset(dst, 0, rem);
            break;
        }
        uint64_t pg = cur / f->page_size;
        size_t pg_off = (size_t)(cur % f->page_size);

        // Multi-stream sequential read-ahead detector (4 independent cursors so interleaved
        // HDF5 datasets: radiance / radiance_noise / quality_level each keep streaming in parallel!)
        {
            int match = -1;
            int oldest = 0;
            uint64_t min_touch = UINT64_MAX;
            for (int si = 0; si < 4; ++si) {
                uint64_t lp = f->streams[si].last_pg;
                if (lp != UINT64_MAX && pg >= lp && pg <= lp + 2) {
                    match = si;
                    break;
                }
                if (f->streams[si].touch < min_touch) {
                    min_touch = f->streams[si].touch;
                    oldest = si;
                }
            }
            if (match >= 0) {
                auto& c = f->streams[match];
                c.touch = ++f->stream_tick;
                if (pg > c.last_pg) {
                    c.streak = std::min(16, c.streak + 1);
                    c.last_pg = pg;
                    int depth = std::min(6, c.streak + 1);
                    auto& pool = prefetch_pool();
                    for (int d = 1; d <= depth; ++d) pool.maybe_prefetch(f, pg + (uint64_t)d);
                }
            } else {
                f->streams[oldest] = StreamCursor{pg, ++f->stream_tick, 0};
            }
        }

        // 1. Check shared process-wide LRU cache (waiting cleanly if a prefetch worker is already fetching pg!)
        bool got_hit = false;
        size_t take = 0;
        PageKey pk{f->url, pg};
        {
            std::unique_lock<std::mutex> lk(sc.mtx);
            while (sc.inflight.count(pk)) {
                sc.cv.wait(lk);
            }
            for (int i = 0; i < (int)sc.slots.size(); ++i) {
                if (sc.slots[i].page_idx == pg && sc.slots[i].url == f->url) {
                    sc.slots[i].lru_tick = ++sc.tick;
                    f->n_hits++;
                    size_t avail = (pg_off < sc.slots[i].valid_len) ? (sc.slots[i].valid_len - pg_off) : 0;
                    take = std::min(rem, avail);
                    if (take > 0) memcpy(dst, sc.slots[i].data.data() + pg_off, take);
                    got_hit = true;
                    break;
                }
            }
            if (!got_hit) sc.inflight.insert(pk);
        }
        if (got_hit) {
            if (take == 0) { memset(dst, 0, rem); break; }
            dst += take; cur += take; rem -= take;
            continue;
        }

        // 2. Cache miss -> fetch coalesced 8 MB page from S3 (outside global cache lock!)
        uint64_t p_start = pg * f->page_size;
        uint64_t p_len = std::min((uint64_t)f->page_size, (uint64_t)f->eof - p_start);
        std::vector<uint8_t> fetched;
        bool ok_fetch = false;
        {
            std::lock_guard<std::mutex> clk(f->curl_mtx);
            ok_fetch = s3_http_get_range(f, p_start, p_len, fetched);
        }
        if (!ok_fetch) {
            {
                std::lock_guard<std::mutex> lk(sc.mtx);
                sc.inflight.erase(pk);
            }
            sc.cv.notify_all();
            return -1;
        }
        size_t avail = (pg_off < fetched.size()) ? (fetched.size() - pg_off) : 0;
        take = std::min(rem, avail);
        if (take > 0) memcpy(dst, fetched.data() + pg_off, take);

        // 3. Insert into shared LRU cache & release inflight
        {
            std::lock_guard<std::mutex> lk(sc.mtx);
            int lru_slot = 0;
            uint64_t min_tick = UINT64_MAX;
            for (int i = 0; i < (int)sc.slots.size(); ++i) {
                if (sc.slots[i].page_idx == pg && sc.slots[i].url == f->url) { lru_slot = i; break; }
                if (sc.slots[i].page_idx == UINT64_MAX) { lru_slot = i; break; }
                if (sc.slots[i].lru_tick < min_tick) { min_tick = sc.slots[i].lru_tick; lru_slot = i; }
            }
            sc.slots[lru_slot].url       = f->url;
            sc.slots[lru_slot].page_idx  = pg;
            sc.slots[lru_slot].valid_len = fetched.size();
            sc.slots[lru_slot].lru_tick  = ++sc.tick;
            sc.slots[lru_slot].data.swap(fetched);
            sc.inflight.erase(pk);
        }
        sc.cv.notify_all();

        if (take == 0) { memset(dst, 0, rem); break; }
        dst += take; cur += take; rem -= take;
    }
    return 0;
}

inline herr_t vfd_write(H5FD_t*, H5FD_mem_t, hid_t, haddr_t, size_t, const void*) {
    return -1; // Read-only VFD
}

inline hid_t get_vfd_id() {
    static hid_t id = -1;
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
    if (id >= 0) return id;

    static H5FD_class_t cls{};
    memset(&cls, 0, sizeof(cls));
    cls.name       = "disamar_s3_range";
    cls.maxaddr    = HADDR_MAX - 1;
    cls.fc_degree  = H5F_CLOSE_WEAK;
    cls.open       = vfd_open;
    cls.close      = vfd_close;
    cls.cmp        = vfd_cmp;
    cls.query      = vfd_query;
    cls.get_eoa    = vfd_get_eoa;
    cls.set_eoa    = vfd_set_eoa;
    cls.get_eof    = vfd_get_eof;
    cls.read       = vfd_read;
    cls.write      = vfd_write;
    for (int i = 0; i < H5FD_MEM_NTYPES; ++i) cls.fl_map[i] = H5FD_MEM_DEFAULT;

    id = H5FDregister(&cls);
    return id;
}

#endif // HAVE_S3_VFD

// Universal drop-in replacement for H5Fopen(path, H5F_ACC_RDONLY, fapl):
// Local paths -> standard H5Fopen (0 overhead). s3:// or https:// -> zero-disk S3 Range VFD!
inline hid_t open_h5_readonly(const std::string& path, hid_t fapl = H5P_DEFAULT) {
    if (!is_remote_url(path)) {
        return H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl);
    }
#ifdef HAVE_S3_VFD
    hid_t drv = get_vfd_id();
    if (drv < 0) {
        fprintf(stderr, "[S3-VFD] Failed to register custom HDF5 S3 VFD\n");
        return -1;
    }
    hid_t my_fapl = (fapl == H5P_DEFAULT) ? H5Pcreate(H5P_FILE_ACCESS) : H5Pcopy(fapl);
    H5Pset_driver(my_fapl, drv, nullptr);
    hid_t fid = H5Fopen(path.c_str(), H5F_ACC_RDONLY, my_fapl);
    H5Pclose(my_fapl);
    return fid;
#else
    fprintf(stderr, "[S3-VFD] Remote URL '%s' requested, but binary was built without libcurl/openssl (-DHAVE_S3_VFD)!\n", path.c_str());
    return -1;
#endif
}

} // namespace s5p_s3
