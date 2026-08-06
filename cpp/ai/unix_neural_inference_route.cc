#include "cpp/ai/unix_neural_inference_route.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "cpp/game/seven_wonders_duel.h"

namespace duel::ai {
namespace {

namespace game = open_spiel::seven_wonders_duel;

static_assert(std::endian::native == std::endian::little,
              "neural inference wire v1 requires little-endian host order");

void WriteAll(int descriptor, const void* data, std::size_t size) {
  const auto* cursor = static_cast<const std::uint8_t*>(data);
  while (size) {
    const ssize_t written = ::send(descriptor, cursor, size, MSG_NOSIGNAL);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) {
      throw std::system_error(errno, std::generic_category(),
                              "cannot write neural inference request");
    }
    cursor += written;
    size -= static_cast<std::size_t>(written);
  }
}

void ReadAll(int descriptor, void* data, std::size_t size) {
  auto* cursor = static_cast<std::uint8_t*>(data);
  while (size) {
    const ssize_t received = ::recv(descriptor, cursor, size, 0);
    if (received < 0 && errno == EINTR) continue;
    if (received <= 0) {
      throw std::runtime_error("neural inference owner closed the route");
    }
    cursor += received;
    size -= static_cast<std::size_t>(received);
  }
}

template <typename Value>
void WriteScalar(int descriptor, const Value& value) {
  WriteAll(descriptor, &value, sizeof(value));
}

template <typename Value>
Value ReadScalar(int descriptor) {
  Value value{};
  ReadAll(descriptor, &value, sizeof(value));
  return value;
}

class UnixNeuralInferenceRoute final : public NeuralInferenceRoute {
 public:
  explicit UnixNeuralInferenceRoute(const std::filesystem::path& socket_path) {
    const std::string path = socket_path.string();
    if (path.empty() || path.size() >= sizeof(sockaddr_un::sun_path)) {
      throw std::invalid_argument("neural inference socket path is invalid");
    }
    descriptor_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (descriptor_ < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "cannot create neural inference socket");
    }
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    if (::connect(descriptor_, reinterpret_cast<sockaddr*>(&address),
                  sizeof(address)) != 0) {
      const int error = errno;
      ::close(descriptor_);
      descriptor_ = -1;
      throw std::system_error(error, std::generic_category(),
                              "cannot connect neural inference owner");
    }
  }

  ~UnixNeuralInferenceRoute() override {
    if (descriptor_ >= 0) ::close(descriptor_);
  }

  NeuralGuideOutput Evaluate(NeuralGuideRequest request) override {
    if (request.information_state.size() !=
            game::kInformationStateTensorSize ||
        request.legal_mask.size() != game::kNumDistinctActions) {
      throw std::invalid_argument("neural inference request shape is invalid");
    }
    WriteScalar(descriptor_, kNeuralInferenceWireMagic);
    WriteScalar(descriptor_, kNeuralInferenceWireVersion);
    WriteScalar(descriptor_, request.game_seed);
    WriteScalar(descriptor_, request.decision_index);
    const std::int32_t worker = request.search_worker;
    WriteScalar(descriptor_, worker);
    WriteScalar(descriptor_, request.simulation_index);
    const std::uint32_t information_count = request.information_state.size();
    const std::uint32_t mask_count = request.legal_mask.size();
    WriteScalar(descriptor_, information_count);
    WriteScalar(descriptor_, mask_count);
    WriteAll(descriptor_, request.information_state.data(),
             request.information_state.size() * sizeof(float));
    WriteAll(descriptor_, request.legal_mask.data(),
             request.legal_mask.size());

    const std::uint32_t magic = ReadScalar<std::uint32_t>(descriptor_);
    const std::uint32_t version = ReadScalar<std::uint32_t>(descriptor_);
    const std::uint32_t status = ReadScalar<std::uint32_t>(descriptor_);
    const std::uint32_t logit_count = ReadScalar<std::uint32_t>(descriptor_);
    const float actor_value = ReadScalar<float>(descriptor_);
    const std::uint32_t message_size = ReadScalar<std::uint32_t>(descriptor_);
    if (magic != kNeuralInferenceWireMagic ||
        version != kNeuralInferenceWireVersion ||
        logit_count > game::kNumDistinctActions ||
        message_size > 1024 * 1024) {
      throw std::runtime_error("neural inference response header is invalid");
    }
    std::vector<float> logits(logit_count);
    if (!logits.empty()) {
      ReadAll(descriptor_, logits.data(), logits.size() * sizeof(float));
    }
    std::string message(message_size, '\0');
    if (!message.empty()) ReadAll(descriptor_, message.data(), message.size());
    if (status != 0) {
      throw std::runtime_error("neural inference owner failed: " + message);
    }
    if (logits.size() != game::kNumDistinctActions || !message.empty()) {
      throw std::runtime_error("neural inference success response is invalid");
    }
    return {std::move(logits), actor_value};
  }

 private:
  int descriptor_ = -1;
};

}  // namespace

std::shared_ptr<NeuralInferenceRoute> OpenUnixNeuralInferenceRoute(
    const std::filesystem::path& socket_path) {
  return std::make_shared<UnixNeuralInferenceRoute>(socket_path);
}

}  // namespace duel::ai
