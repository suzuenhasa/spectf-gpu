// Zero-disk NASA EMIT L1B_RAD + L2A_MASK training-spectra extractor for 1D-CNN distillation
#include <hdf5.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "s5p_s3_vfd.hpp"

static constexpr uint32_t SPECTF_MAGIC = 0x53505446u;
static constexpr int NB_FULL = 285;
static constexpr int S_BANDS = 268;

static float compute_sza_and_es2(int year, int month, int day, int hour, int minute, int second,
                                 double lat_deg, double lon_deg, float& out_es2) {
    static const int mdays[12] = {0,31,59,90,120,151,181,212,243,273,304,334};
    int doy = mdays[std::max(0, std::min(11, month - 1))] + day;
    double B = 2.0 * M_PI * (doy - 1) / 365.0;
    double inv_es2 = 1.00011 + 0.034221 * cos(B) + 0.00128 * sin(B) + 0.000719 * cos(2*B) + 0.000077 * sin(2*B);
    out_es2 = (float)(1.0 / inv_es2);
    double utc_h = hour + minute / 60.0 + second / 3600.0;
    double gam = 2.0 * M_PI / 365.0 * (doy - 1 + (utc_h - 12.0) / 24.0);
    double eqtime = 229.18 * (0.000075 + 0.001868*cos(gam) - 0.032077*sin(gam) - 0.014615*cos(2*gam) - 0.040849*sin(2*gam));
    double decl = 0.006918 - 0.399912*cos(gam) + 0.070257*sin(gam) - 0.006758*cos(2*gam) + 0.000907*sin(2*gam) - 0.002697*cos(3*gam) + 0.00148*sin(3*gam);
    double tst = fmod(utc_h * 60.0 + eqtime + 4.0 * lon_deg + 1440.0, 1440.0);
    double ha = (tst / 4.0 - 180.0) * M_PI / 180.0;
    double lr = lat_deg * M_PI / 180.0;
    double csz = std::max(-1.0, std::min(1.0, sin(lr)*sin(decl) + cos(lr)*cos(decl)*cos(ha)));
    return (float)(acos(csz) * 180.0 / M_PI);
}

static bool parse_emit_timestamp(const std::string& path, int& Y, int& M, int& D, int& h, int& m, int& s) {
    size_t pos = path.find("_20");
    while (pos != std::string::npos && pos + 16 < path.size()) {
        if (path[pos + 9] == 'T' && std::isdigit(path[pos + 1])) {
            if (sscanf(path.c_str() + pos + 1, "%4d%2d%2dT%2d%2d%2d", &Y, &M, &D, &h, &m, &s) == 6) return true;
        }
        pos = path.find("_20", pos + 1);
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: extract-toa <rad_url> <mask_nc> <weights_bin> <out_bin> [n_slabs=16] [slab_rows=16] [col_stride=2]\n");
        return 1;
    }
    std::string rad_url = argv[1];
    std::string mask_nc = argv[2];
    std::string w_path  = argv[3];
    std::string out_bin = argv[4];
    int n_slabs    = (argc > 5) ? atoi(argv[5]) : 16;
    int slab_rows  = (argc > 6) ? atoi(argv[6]) : 16;
    int col_stride = (argc > 7) ? atoi(argv[7]) : 2;

    float wl_285[NB_FULL], irr_285[NB_FULL];
    int keep_idx[S_BANDS];
    {
        FILE* fw = fopen(w_path.c_str(), "rb");
        if (!fw) { fprintf(stderr, "Cannot open %s\n", w_path.c_str()); return 1; }
        uint32_t hdr[8];
        if (fread(hdr, 4, 8, fw) != 8 || hdr[0] != SPECTF_MAGIC) { fclose(fw); return 1; }
        if (fread(wl_285, 4, NB_FULL, fw) != NB_FULL ||
            fread(irr_285, 4, NB_FULL, fw) != NB_FULL ||
            fread(keep_idx, 4, S_BANDS, fw) != S_BANDS) { fclose(fw); return 1; }
        fclose(fw);
    }

    // Read local L2A_MASK Band 4 (SpecTf prob) & Band 5 (SpecTf flag)
    int Hm = 0, Wm = 0;
    std::vector<float> mask_prob;
    {
        hid_t fm = H5Fopen(mask_nc.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (fm < 0) { fprintf(stderr, "Cannot open mask %s\n", mask_nc.c_str()); return 1; }
        hid_t dm = H5Dopen2(fm, "mask", H5P_DEFAULT);
        hid_t sm = H5Dget_space(dm);
        hsize_t dims[3] = {0, 0, 0};
        H5Sget_simple_extent_dims(sm, dims, nullptr);
        Hm = (int)dims[0]; Wm = (int)dims[1];
        std::vector<float> mall((size_t)Hm * Wm * dims[2]);
        H5Dread(dm, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, mall.data());
        H5Sclose(sm); H5Dclose(dm); H5Fclose(fm);
        mask_prob.resize((size_t)Hm * Wm);
        for (size_t i = 0; i < (size_t)Hm * Wm; ++i) mask_prob[i] = mall[i * dims[2] + 4];
    }

    hid_t fid = s5p_s3::open_h5_readonly(rad_url);
    if (fid < 0) { fprintf(stderr, "Cannot open %s\n", rad_url.c_str()); return 1; }

    auto rd2d = [&](const char* p, std::vector<double>& v, int& Hr, int& Wr) {
        hid_t d = H5Dopen2(fid, p, H5P_DEFAULT); if (d < 0) return false;
        hid_t s = H5Dget_space(d); hsize_t dims[2]; H5Sget_simple_extent_dims(s, dims, nullptr);
        Hr = (int)dims[0]; Wr = (int)dims[1]; v.resize((size_t)Hr * Wr);
        herr_t e = H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Sclose(s); H5Dclose(d); return e >= 0;
    };
    std::vector<double> lat, lon;
    int H = 0, W = 0;
    if (!rd2d("location/lat", lat, H, W) || !rd2d("location/lon", lon, H, W) || H != Hm || W != Wm) {
        fprintf(stderr, "Shape mismatch or lat/lon err\n"); H5Fclose(fid); return 1;
    }

    int Y=2024, Mo=4, Da=1, hr=12, mn=0, sc=0;
    parse_emit_timestamp(rad_url, Y, Mo, Da, hr, mn, sc);

    hid_t dr = H5Dopen2(fid, "radiance", H5P_DEFAULT);
    hid_t fsp = H5Dget_space(dr);

    std::vector<float> slab((size_t)slab_rows * W * NB_FULL);
    std::vector<float> out_toa;
    std::vector<float> out_prob;
    out_toa.reserve((size_t)n_slabs * slab_rows * (W / col_stride) * S_BANDS);
    out_prob.reserve((size_t)n_slabs * slab_rows * (W / col_stride));

    int step = std::max(slab_rows, (H - slab_rows) / std::max(1, n_slabs - 1));
    for (int si = 0; si < n_slabs; ++si) {
        int ry = std::min(H - slab_rows, si * step);
        hsize_t start[3] = {(hsize_t)ry, 0, 0};
        hsize_t count[3] = {(hsize_t)slab_rows, (hsize_t)W, (hsize_t)NB_FULL};
        H5Sselect_hyperslab(fsp, H5S_SELECT_SET, start, nullptr, count, nullptr);
        hid_t msp = H5Screate_simple(3, count, nullptr);
        herr_t e = H5Dread(dr, H5T_NATIVE_FLOAT, msp, fsp, H5P_DEFAULT, slab.data());
        H5Sclose(msp);
        if (e < 0) { fprintf(stderr, "Slab read fail at %d\n", ry); break; }

        for (int dy = 0; dy < slab_rows; ++dy) {
            int y = ry + dy;
            for (int x = 0; x < W; x += col_stride) {
                size_t p = (size_t)y * W + x;
                float tp = mask_prob[p];
                if (!std::isfinite(tp) || tp < 0.0f || tp > 1.0f) continue;
                const float* R = slab.data() + ((size_t)dy * W + x) * NB_FULL;
                if (!std::isfinite(R[0]) || R[0] <= -9990.0f) continue;
                float es2 = 1.0f;
                float sza = compute_sza_and_es2(Y, Mo, Da, hr, mn, sc, lat[p], lon[p], es2);
                float mus = std::max(0.05f, cosf(sza * 0.0174532925f));
                float k_toa = 3.14159265f * es2 / mus;
                for (int s = 0; s < S_BANDS; ++s) {
                    int bk = keep_idx[s];
                    float rv = R[bk];
                    float toa = (std::isfinite(rv) && rv > -9990.0f) ? (rv * k_toa / irr_285[bk]) : 0.0f;
                    out_toa.push_back(toa);
                }
                out_prob.push_back(tp);
            }
        }
    }
    H5Sclose(fsp); H5Dclose(dr); H5Fclose(fid);

    uint32_t N = (uint32_t)out_prob.size();
    FILE* fo = fopen(out_bin.c_str(), "wb");
    if (!fo) { fprintf(stderr, "Cannot write %s\n", out_bin.c_str()); return 1; }
    uint32_t hdr[2] = { N, (uint32_t)S_BANDS };
    fwrite(hdr, 4, 2, fo);
    fwrite(out_toa.data(), 4, out_toa.size(), fo);
    fwrite(out_prob.data(), 4, out_prob.size(), fo);
    fclose(fo);
    size_t n_cld = 0;
    for (float p : out_prob) if (p > 0.51f) n_cld++;
    printf("[EXTRACT] %s -> N=%u valid spectra (cloud=%.1f%%, %.1f MB)\n",
           out_bin.c_str(), N, 100.0 * n_cld / std::max<uint32_t>(1, N), (8.0 + out_toa.size()*4.0 + out_prob.size()*4.0)/1e6);
    return 0;
}
