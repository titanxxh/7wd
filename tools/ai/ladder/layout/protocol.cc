// Offline bridge to the exact random streams used by the evaluation runner.
#include <cstdint>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "cpp/evaluation/protocol.h"

namespace py = pybind11;
namespace protocol = duel::evaluation;

PYBIND11_MODULE(_layout_protocol, m) {
  m.def("policy", [](std::uint64_t root, int seat, int stream, int index,
                     const std::vector<double>& logits) {
    const auto word = protocol::PolicyWord(root, seat, stream, index);
    // Inputs are already the ascending legal columns, or their candidate subset.
    const auto p = protocol::MaskedLogitsToProbabilities(
        logits, std::vector<bool>(logits.size(), true));
    return py::make_tuple(
        word, protocol::SampleIndex(p, protocol::UnitInterval(word)), p);
  });
  m.def("chance", [](std::uint64_t root, std::uint32_t scope,
                     std::uint32_t invocation, const std::vector<std::uint16_t>& ids,
                     const std::vector<double>& probabilities) {
    const auto word = protocol::ChanceWord(root, scope, invocation, ids);
    return py::make_tuple(
        word, protocol::SampleIndex(probabilities, protocol::UnitInterval(word)));
  });
}
