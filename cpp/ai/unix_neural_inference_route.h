#ifndef SEVEN_WONDERS_DUEL_CPP_AI_UNIX_NEURAL_INFERENCE_ROUTE_H_
#define SEVEN_WONDERS_DUEL_CPP_AI_UNIX_NEURAL_INFERENCE_ROUTE_H_

#include <filesystem>
#include <memory>

#include "cpp/ai/neural_information_set_search.h"

namespace duel::ai {

inline constexpr std::uint32_t kNeuralInferenceWireMagic = 0x4455494E;
inline constexpr std::uint32_t kNeuralInferenceWireVersion = 1;

std::shared_ptr<NeuralInferenceRoute> OpenUnixNeuralInferenceRoute(
    const std::filesystem::path& socket_path);

}  // namespace duel::ai

#endif
