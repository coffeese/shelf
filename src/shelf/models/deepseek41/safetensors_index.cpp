#include <shelf/models/deepseek41/safetensors_index.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace shelf::deepseek41 {
namespace {

using Json = nlohmann::json;

Result<TensorDType> parse_dtype(const std::string& s) {
    if (s == "BF16") return TensorDType::BF16;
    if (s == "F16") return TensorDType::F16;
    if (s == "F32") return TensorDType::F32;
    if (s == "I8") return TensorDType::I8;
    if (s == "U8") return TensorDType::U8;
    if (s == "I32") return TensorDType::I32;
    if (s == "I64") return TensorDType::I64;
    if (s == "F8_E4M3") return TensorDType::F8_E4M3;
    if (s == "F8_E8M0") return TensorDType::F8_E8M0;
    return Status::unsupported("deepseek41: unsupported safetensors dtype", __FILE__, __LINE__).with_context(s);
}

Status pread_all(int fd, void* dst, std::size_t bytes, std::uint64_t offset) {
    auto* out = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Status::invalid_state("deepseek41: pread failed", __FILE__, __LINE__);
        }
        if (n == 0) {
            return Status::invalid_argument("deepseek41: unexpected EOF during pread", __FILE__, __LINE__);
        }
        done += static_cast<std::size_t>(n);
    }
    return Status::make_ok();
}

}

SafetensorsIndex::~SafetensorsIndex() noexcept {
    close();
}

SafetensorsIndex::SafetensorsIndex(SafetensorsIndex&& other) noexcept
    : shards_(std::move(other.shards_)), entries_(std::move(other.entries_)) {
    other.shards_.clear();
    other.entries_.clear();
}

SafetensorsIndex& SafetensorsIndex::operator=(SafetensorsIndex&& other) noexcept {
    if (this != &other) {
        close();
        shards_ = std::move(other.shards_);
        entries_ = std::move(other.entries_);
        other.shards_.clear();
        other.entries_.clear();
    }
    return *this;
}

void SafetensorsIndex::close() noexcept {
    for (auto& s : shards_) {
        if (s.mmap_base != nullptr && s.mmap_base != MAP_FAILED) {
            ::munmap(s.mmap_base, static_cast<std::size_t>(s.mmap_size));
            s.mmap_base = nullptr;
            s.mmap_size = 0;
        }
        if (s.fd >= 0) {
            ::close(s.fd);
            s.fd = -1;
        }
    }
    shards_.clear();
    entries_.clear();
}

Result<SafetensorsIndex> SafetensorsIndex::open(const std::string& model_dir) {
    SafetensorsIndex idx;
    std::vector<std::string> shard_paths;

    const std::string index_path = model_dir + "/model.safetensors.index.json";
    if (std::filesystem::exists(index_path)) {
        try {
            std::ifstream f(index_path);
            if (!f.is_open()) {
                return Status::invalid_argument("deepseek41: cannot open model.safetensors.index.json", __FILE__, __LINE__);
            }
            const auto root = Json::parse(f);
            const auto& wm = root.at("weight_map");
            std::unordered_map<std::string, bool> seen;
            for (const auto& [k, v] : wm.items()) {
                const std::string rel = v.get<std::string>();
                if (seen.emplace(rel, true).second) {
                    shard_paths.push_back(model_dir + "/" + rel);
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        } catch (const std::exception& e) {
            return Status::invalid_argument(e.what(), __FILE__, __LINE__).with_context("safetensors index");
        }
    } else {
        for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                shard_paths.push_back(entry.path().string());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());
    }

    if (shard_paths.empty()) {
        return Status::invalid_argument("deepseek41: no safetensors shards found", __FILE__, __LINE__);
    }

    idx.shards_.reserve(shard_paths.size());
    for (std::size_t si = 0; si < shard_paths.size(); ++si) {
        const std::string& path = shard_paths[si];
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return Status::invalid_argument("deepseek41: cannot open shard", __FILE__, __LINE__).with_context(path);
        }
        struct stat st{};
        if (::fstat(fd, &st) < 0 || st.st_size < 8) {
            ::close(fd);
            return Status::invalid_argument("deepseek41: invalid shard stat", __FILE__, __LINE__).with_context(path);
        }

        std::uint64_t header_len = 0;
        Status st_read = pread_all(fd, &header_len, sizeof(header_len), 0);
        if (!st_read.ok() || header_len == 0 || 8 + header_len > static_cast<std::uint64_t>(st.st_size)) {
            ::close(fd);
            return Status::invalid_argument("deepseek41: invalid safetensors header length", __FILE__, __LINE__).with_context(path);
        }

        std::string header_buf(static_cast<std::size_t>(header_len), '\0');
        st_read = pread_all(fd, header_buf.data(), static_cast<std::size_t>(header_len), 8);
        if (!st_read.ok()) {
            ::close(fd);
            return st_read;
        }

        const std::uint64_t data_base = 8 + header_len;
        ShardHandle sh{};
        sh.path = path;
        sh.fd = fd;
        sh.file_size = static_cast<std::uint64_t>(st.st_size);
        idx.shards_.push_back(std::move(sh));

        try {
            const auto header = Json::parse(header_buf);
            for (const auto& [name, val] : header.items()) {
                if (name == "__metadata__") {
                    continue;
                }
                auto dt = parse_dtype(val.at("dtype").get<std::string>());
                if (!dt.ok()) {
                    return dt.status();
                }
                const auto& offs = val.at("data_offsets");
                const std::uint64_t b = offs.at(0).get<std::uint64_t>();
                const std::uint64_t e = offs.at(1).get<std::uint64_t>();
                if (e < b || data_base + e > static_cast<std::uint64_t>(st.st_size)) {
                    return Status::invalid_argument("deepseek41: tensor offsets out of bounds", __FILE__, __LINE__).with_context(name);
                }
                TensorEntry te{};
                te.shard_index = static_cast<std::uint32_t>(si);
                te.dtype = dt.value();
                te.file_offset = data_base + b;
                te.byte_length = e - b;
                for (const auto& d : val.at("shape")) {
                    te.shape.push_back(d.get<std::uint64_t>());
                }
                idx.entries_.emplace(name, std::move(te));
            }
        } catch (const std::exception& e) {
            return Status::invalid_argument(e.what(), __FILE__, __LINE__).with_context("safetensors header: " + path);
        }
    }

    return idx;
}

bool SafetensorsIndex::has(const std::string& name) const noexcept {
    return entries_.find(name) != entries_.end();
}

Result<TensorEntry> SafetensorsIndex::find(const std::string& name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) {
        return Status::invalid_argument("deepseek41: missing tensor", __FILE__, __LINE__).with_context(name);
    }
    return it->second;
}

Status SafetensorsIndex::read_tensor(const std::string& name, void* dst, std::size_t dst_bytes) const {
    auto te = find(name);
    if (!te.ok()) {
        return te.status();
    }
    if (te.value().byte_length != dst_bytes) {
        return Status::invalid_argument("deepseek41: tensor byte size mismatch", __FILE__, __LINE__).with_context(name);
    }
    return read_slice(te.value(), 0, dst, dst_bytes, false);
}

Status SafetensorsIndex::read_slice(const TensorEntry& entry, std::uint64_t rel_offset,
                                    void* dst, std::size_t bytes, bool advise_dontneed) const {
    if (entry.shard_index >= shards_.size()) {
        return Status::invalid_argument("deepseek41: invalid shard index", __FILE__, __LINE__);
    }
    if (rel_offset + bytes > entry.byte_length) {
        return Status::invalid_argument("deepseek41: slice out of tensor bounds", __FILE__, __LINE__);
    }
    const auto& sh = shards_[entry.shard_index];
    const std::uint64_t abs_off = entry.file_offset + rel_offset;
    Status st = pread_all(sh.fd, dst, bytes, abs_off);
    if (!st.ok()) {
        return st;
    }
    if (advise_dontneed) {
        constexpr std::uint64_t kPage = 4096;
        const std::uint64_t aligned_off = abs_off & ~(kPage - 1);
        const std::uint64_t aligned_end = (abs_off + bytes + kPage - 1) & ~(kPage - 1);
        ::posix_fadvise(sh.fd, static_cast<off_t>(aligned_off),
                        static_cast<off_t>(aligned_end - aligned_off), POSIX_FADV_DONTNEED);
    }
    return Status::make_ok();
}

Result<const void*> SafetensorsIndex::mmap_ptr(const TensorEntry& entry) {
    if (entry.shard_index >= shards_.size()) {
        return Status::invalid_argument("deepseek41: invalid shard index", __FILE__, __LINE__);
    }
    auto& sh = shards_[entry.shard_index];
    if (sh.mmap_base == nullptr) {
        void* p = ::mmap(nullptr, static_cast<std::size_t>(sh.file_size), PROT_READ, MAP_PRIVATE, sh.fd, 0);
        if (p == MAP_FAILED) {
            return Status::invalid_state("deepseek41: mmap failed for shard", __FILE__, __LINE__).with_context(sh.path);
        }
        sh.mmap_base = p;
        sh.mmap_size = sh.file_size;
    }
    const auto* base = static_cast<const std::uint8_t*>(sh.mmap_base);
    return static_cast<const void*>(base + entry.file_offset);
}

Status SafetensorsIndex::advise_shard_dontneed(std::uint32_t shard_index) const {
    if (shard_index >= shards_.size()) {
        return Status::invalid_argument("deepseek41: invalid shard index", __FILE__, __LINE__);
    }
    const auto& sh = shards_[shard_index];
    if (sh.fd >= 0) {
        ::posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (sh.mmap_base != nullptr && sh.mmap_base != MAP_FAILED) {
        ::madvise(sh.mmap_base, static_cast<std::size_t>(sh.mmap_size), MADV_DONTNEED);
    }
    return Status::make_ok();
}

Status SafetensorsIndex::advise_tensor_dontneed(const TensorEntry& entry) const {
    if (entry.shard_index >= shards_.size()) {
        return Status::invalid_argument("deepseek41: invalid shard index", __FILE__, __LINE__);
    }
    const auto& sh = shards_[entry.shard_index];
    constexpr std::uint64_t kPage = 4096u;
    const std::uint64_t start = (entry.file_offset + kPage - 1u) & ~(kPage - 1u);
    const std::uint64_t end = (entry.file_offset + entry.byte_length) & ~(kPage - 1u);
    if (end > start) {
        if (sh.mmap_base != nullptr && sh.mmap_base != MAP_FAILED && end <= sh.mmap_size) {
            ::madvise(static_cast<std::uint8_t*>(sh.mmap_base) + start,
                      static_cast<std::size_t>(end - start), MADV_DONTNEED);
        }
        if (sh.fd >= 0) {
            ::posix_fadvise(sh.fd, static_cast<off_t>(start), static_cast<off_t>(end - start),
                            POSIX_FADV_DONTNEED);
        }
    }
    return Status::make_ok();
}

const ShardHandle& SafetensorsIndex::shard(std::uint32_t shard_index) const noexcept {
    return shards_[shard_index];
}

}
