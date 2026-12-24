#pragma once

#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace shelf::deepseek41 {

struct HostMxfp4Matrix {
    const std::uint8_t* codes = nullptr;
    const std::uint8_t* scales = nullptr;
    std::uint32_t out_dim = 0;
    std::uint32_t in_dim = 0;
};

struct HostMxfp4Expert {
    HostMxfp4Matrix w1;
    HostMxfp4Matrix w2;
    HostMxfp4Matrix w3;
};

struct CpuMoeRoute {
    std::uint32_t expert = 0;
    std::uint32_t token = 0;
    float weight = 0.0f;
};

enum class CpuMoePinPolicy : std::uint8_t {
    Seq = 0u,
    L3Spread = 1u,
};

class CpuMxfp4Moe {
  public:
    explicit CpuMxfp4Moe(std::uint32_t threads, CpuMoePinPolicy pin = CpuMoePinPolicy::Seq,
                         bool use_thp = false);
    ~CpuMxfp4Moe();

    CpuMxfp4Moe(const CpuMxfp4Moe&) = delete;
    CpuMxfp4Moe& operator=(const CpuMxfp4Moe&) = delete;

    std::uint32_t threads() const noexcept;
    CpuMoePinPolicy pin_policy() const noexcept;
    bool use_thp() const noexcept;

    Status run(const HostMxfp4Expert* experts, std::uint32_t expert_count,
               const CpuMoeRoute* routes, std::uint32_t route_count,
               const std::uint16_t* input_bf16, std::uint32_t tokens,
               std::uint32_t hidden_size, std::uint32_t inter_size,
               float swiglu_limit, float* output_f32);

    Status add_f32_inplace(float* dst, const float* src, std::size_t count);

    Status sum2_f32(float* dst, const float* src0, const float* src1, std::size_t count);

    Status add2_f32_inplace(float* dst, const float* src0, const float* src1, std::size_t count);

    Status convert_f32_to_bf16(std::uint16_t* dst_bf16, const float* src_f32, std::size_t count);

    Status add_bf16_to_f32_inplace(float* dst_f32, const std::uint16_t* src_bf16,
                                   std::size_t count);

    Status merge_f32_bf16_to_bf16(std::uint16_t* dst_bf16, const float* src_f32,
                                  const std::uint16_t* src_bf16, std::size_t count);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
