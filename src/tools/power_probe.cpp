#include "power_probe.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <dirent.h>

namespace {

bool read_ll_file(const char *path, long long *out) {
    if (path == nullptr || out == nullptr) {
        return false;
    }
    FILE *fp = std::fopen(path, "r");
    if (fp == nullptr) {
        return false;
    }
    long long v = 0;
    const int n = std::fscanf(fp, "%lld", &v);
    std::fclose(fp);
    if (n != 1) {
        return false;
    }
    *out = v;
    return true;
}

bool read_trimmed_line(const char *path, char *buf, size_t buflen) {
    if (path == nullptr || buf == nullptr || buflen == 0) {
        return false;
    }
    FILE *fp = std::fopen(path, "r");
    if (fp == nullptr) {
        return false;
    }
    if (std::fgets(buf, static_cast<int>(buflen), fp) == nullptr) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);
    size_t n = std::strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return n > 0;
}

// 在一个 ina3221 hwmon 目录里找 label 为 VDD_IN 的通道。
// jtop 的 Power TOT 用这一路整机输入，不要把 CPU/GPU 轨和 SOC 轨再加进去。
bool query_vdd_in_mw(const char *hwmon_dir, double *out_mw) {
    for (int ch = 1; ch <= 8; ++ch) {
        char label_path[512];
        char label[64];
        std::snprintf(label_path, sizeof(label_path), "%s/in%d_label", hwmon_dir, ch);
        if (!read_trimmed_line(label_path, label, sizeof(label))) {
            continue;
        }
        if (std::strcmp(label, "VDD_IN") != 0) {
            continue;
        }
        char volt_path[512];
        char curr_path[512];
        std::snprintf(volt_path, sizeof(volt_path), "%s/in%d_input", hwmon_dir, ch);
        std::snprintf(curr_path, sizeof(curr_path), "%s/curr%d_input", hwmon_dir, ch);
        long long mv = 0;
        long long ma = 0;
        if (!read_ll_file(volt_path, &mv) || !read_ll_file(curr_path, &ma)) {
            return false;
        }
        if (mv <= 0 || ma < 0) {
            return false;
        }
        // 毫伏乘毫安再除以 1000 得到毫瓦。
        *out_mw = static_cast<double>(mv) * static_cast<double>(ma) / 1000.0;
        return true;
    }
    return false;
}

} // namespace

int power_probe_query_mw(double *out_mw) {
    if (out_mw == nullptr) {
        return -1;
    }
    DIR *dir = opendir("/sys/class/hwmon");
    if (dir == nullptr) {
        return -1;
    }
    int rc = -1;
    while (const dirent *ent = readdir(dir)) {
        if (ent->d_name[0] == '.') {
            continue;
        }
        char hwmon_dir[512];
        std::snprintf(hwmon_dir, sizeof(hwmon_dir), "/sys/class/hwmon/%s", ent->d_name);
        char name_path[540];
        char name[64];
        std::snprintf(name_path, sizeof(name_path), "%s/name", hwmon_dir);
        if (!read_trimmed_line(name_path, name, sizeof(name))) {
            continue;
        }
        if (std::strcmp(name, "ina3221") != 0) {
            continue;
        }
        double mw = 0.0;
        if (query_vdd_in_mw(hwmon_dir, &mw)) {
            *out_mw = mw;
            rc = 0;
            break;
        }
    }
    closedir(dir);
    return rc;
}
