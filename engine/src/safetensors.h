// Reads a .safetensors file: 8-byte header length, a JSON header, then every tensor's raw bytes.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

struct TensorInfo {
    std::string dtype;            // "BF16", "F32", "U8", ...
    std::vector<int64_t> shape;
    uint64_t begin = 0, end = 0;  // byte range inside `data`
    uint64_t bytes() const { return end - begin; }
};

struct SafetensorsFile {
    std::map<std::string, TensorInfo> tensors;
    std::vector<uint8_t> data;
};

// Just enough JSON for the header: objects, arrays, strings, whole numbers.
namespace st_detail {

inline void skip_spaces(const char*& p) {
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') p++;
}

inline bool expect(const char*& p, char c) {
    skip_spaces(p);
    if (*p != c) return false;
    p++;
    return true;
}

inline bool read_string(const char*& p, std::string& out) {
    if (!expect(p, '"')) return false;
    out.clear();
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        out += *p++;
    }
    return *p++ == '"';
}

inline bool read_int(const char*& p, int64_t& out) {
    skip_spaces(p);
    char* after;
    out = strtoll(p, &after, 10);
    if (after == p) return false;
    p = after;
    return true;
}

inline bool read_int_array(const char*& p, std::vector<int64_t>& out) {
    if (!expect(p, '[')) return false;
    out.clear();
    skip_spaces(p);
    if (*p == ']') { p++; return true; }   // shape [] = a single number
    while (true) {
        int64_t v;
        if (!read_int(p, v)) return false;
        out.push_back(v);
        skip_spaces(p);
        if (*p == ',') { p++; continue; }
        return expect(p, ']');
    }
}

inline bool skip_value(const char*& p) {   // for "__metadata__" and keys we don't use
    skip_spaces(p);
    if (*p == '"') { std::string s; return read_string(p, s); }
    if (*p == '{' || *p == '[') {
        int depth = 0;
        bool in_string = false;
        do {
            if (in_string) {
                if (*p == '\\') p++;
                else if (*p == '"') in_string = false;
            } else if (*p == '"') in_string = true;
            else if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') depth--;
            if (!*p) return false;
            p++;
        } while (depth > 0);
        return true;
    }
    while (*p && *p != ',' && *p != '}') p++;
    return true;
}

}  // namespace st_detail

// Returns "" on success, otherwise what went wrong.
inline std::string load_safetensors(const std::string& path, SafetensorsFile& out) {
    using namespace st_detail;

    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return "could not open " + path;

    uint64_t header_len = 0;
    if (fread(&header_len, 8, 1, f) != 1) { fclose(f); return "file too short"; }
    if (header_len > 100000000) { fclose(f); return "header length looks wrong"; }

    std::string header(header_len, '\0');
    if (fread(&header[0], 1, header_len, f) != header_len) { fclose(f); return "header cut off"; }

    fseek(f, 0, SEEK_END);
#ifdef _WIN32
    int64_t file_size = _ftelli64(f);   // plain ftell breaks past 2 GB on Windows
#else
    int64_t file_size = ftello(f);
#endif
    uint64_t data_len = file_size - 8 - header_len;
    fseek(f, (long)(8 + header_len), SEEK_SET);
    out.data.resize(data_len);
    if (fread(out.data.data(), 1, data_len, f) != data_len) { fclose(f); return "data cut off"; }
    fclose(f);

    const char* p = header.c_str();
    if (!expect(p, '{')) return "header doesn't start with {";
    skip_spaces(p);
    if (*p == '}') return "";
    while (true) {
        std::string name;
        if (!read_string(p, name) || !expect(p, ':')) return "bad header near a tensor name";

        if (name == "__metadata__") {
            if (!skip_value(p)) return "bad __metadata__";
        } else {
            TensorInfo t;
            if (!expect(p, '{')) return "bad entry for " + name;
            while (true) {
                std::string key;
                if (!read_string(p, key) || !expect(p, ':')) return "bad key in " + name;
                if (key == "dtype") {
                    if (!read_string(p, t.dtype)) return "bad dtype in " + name;
                } else if (key == "shape") {
                    if (!read_int_array(p, t.shape)) return "bad shape in " + name;
                } else if (key == "data_offsets") {
                    std::vector<int64_t> off;
                    if (!read_int_array(p, off) || off.size() != 2) return "bad data_offsets in " + name;
                    t.begin = off[0];
                    t.end = off[1];
                } else if (!skip_value(p)) {
                    return "bad value in " + name;
                }
                skip_spaces(p);
                if (*p == ',') { p++; continue; }
                if (!expect(p, '}')) return "entry not closed: " + name;
                break;
            }
            if (t.end > out.data.size() || t.begin > t.end) return "offsets out of range for " + name;
            out.tensors[name] = t;
        }
        skip_spaces(p);
        if (*p == ',') { p++; continue; }
        if (!expect(p, '}')) return "header not closed";
        return "";
    }
}

inline int dtype_size(const std::string& dtype) {
    if (dtype == "F32" || dtype == "I32") return 4;
    if (dtype == "BF16" || dtype == "F16" || dtype == "I16") return 2;
    if (dtype == "U8" || dtype == "I8" || dtype == "BOOL") return 1;
    if (dtype == "F64" || dtype == "I64") return 8;
    return 0;
}
