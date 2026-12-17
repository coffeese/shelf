#pragma once

#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace shelf::deepseek41 {

enum class TensorDType : std::uint8_t {
    BF16 = 0,
    F16 = 1,
    F32 = 2,
    I8 = 3,
    U8 = 4,
    I32 = 5,
    I64 = 6,
    F8_E4M3 = 7,
    F8_E8M0 = 8,
};

struct TensorEntry {
    std::uint32_t shard_index = 0;
    TensorDType dtype = TensorDType::BF16;
    std::vector<std::uint64_t> shape;
    std::uint64_t file_offset = 0;
    std::uint64_t byte_length = 0;
};

struct ShardHandle {
    std::string path;
    int fd = -1;
    std::uint64_t file_size = 0;
    void* mmap_base = nullptr;
    std::uint64_t mmap_size = 0;
};

class SafetensorsIndex {
  public:
    SafetensorsIndex() = default;
    ~SafetensorsIndex() noexcept;

    SafetensorsIndex(const SafetensorsIndex&) = delete;
    SafetensorsIndex& operator=(const SafetensorsIndex&) = delete;
    SafetensorsIndex(SafetensorsIndex&& other) noexcept;
    SafetensorsIndex& operator=(SafetensorsIndex&& other) noexcept;

    static Result<SafetensorsIndex> open(const std::string& model_dir);

    void close() noexcept;

    bool has(const std::string& name) const noexcept;
    Result<TensorEntry> find(const std::string& name) const;
    Status read_tensor(const std::string& name, void* dst, std::size_t dst_bytes) const;
    Status read_slice(const TensorEntry& entry, std::uint64_t rel_offset, void* dst,
                      std::size_t bytes, bool advise_dontneed = false) const;
    Result<const void*> mmap_ptr(const TensorEntry& entry);
    Status advise_shard_dontneed(std::uint32_t shard_index) const;
    Status advise_tensor_dontneed(const TensorEntry& entry) const;
    const ShardHandle& shard(std::uint32_t shard_index) const noexcept;
    std::size_t num_shards() const noexcept { return shards_.size(); }

  private:
    std::vector<ShardHandle> shards_;
    std::unordered_map<std::string, TensorEntry> entries_;
};

}
