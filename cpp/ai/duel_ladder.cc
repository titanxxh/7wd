// Python owns the games and the per-seat random streams. Keep the hot loops
// over independent states in the same binary as pyspiel's registered types.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cpp/bots/duel_bots.h"
#include "cpp/game/seven_wonders_duel.h"
#include "open_spiel/spiel_bots.h"

namespace open_spiel::seven_wonders_duel {
namespace {

namespace py = pybind11;
using Floats = py::array_t<float, py::array::c_style>;
using Ids = py::array_t<std::int64_t, py::array::c_style>;

// Random.choices(..., k=1) accumulates the float32 NumPy weights as Python
// doubles, then bisects to the right. Keep the original random() stream,
// including its consumption on single-action decisions.
std::size_t Sample(const float* weights, std::size_t n,
                   const py::object& random, std::vector<double>& cumulative) {
  double total = 0;
  cumulative.clear();
  for (std::size_t i = 0; i < n; ++i) {
    if (weights[i] < 0) throw std::invalid_argument("negative sampling weight");
    total += weights[i];
    cumulative.push_back(total);
  }
  if (total <= 0 || !std::isfinite(total)) {
    throw std::invalid_argument("invalid sampling distribution");
  }
  const double target = random().cast<double>() * total;
  return std::upper_bound(cumulative.begin(), cumulative.end() - 1, target) -
         cumulative.begin();
}

// Assign the unknown cards to the first unused slots in projection order.
// Read identities only from the acting player's already-redacted tensor.
void CardOrder(const float* observation, std::int64_t* order) {
  constexpr std::size_t count = generated::kMaterialCount;
  std::array<MaterialIndex, count> hidden;
  std::size_t n = 0;
  std::fill_n(order, count, -1);
  for (std::size_t row = 0; row < count; ++row) {
    const int id = static_cast<int>(
        observation[kObservationHeaderWidth + row * kPlacementTensorWidth + 1]);
    if (id == 0) {
      hidden[n++] = row;
    } else {
      if (id < 1 || static_cast<std::size_t>(id) > count || order[id - 1] != -1) {
        throw std::logic_error("invalid visible material");
      }
      order[id - 1] = row;
    }
  }
  std::size_t rank = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (order[i] < 0) order[i] = hidden[rank++];
  }
}

// PPO uses the original ascending legal list and the position of the
// sampled action in it. Copy each list once; only padding is synthesized.
py::tuple PackActions(const py::list& decisions) {
  const py::ssize_t count = decisions.size();
  std::vector<py::list> legal;
  legal.reserve(count);
  py::ssize_t width = 0;
  py::ssize_t total = 0;
  const py::str legal_field("legal");
  const py::str action_field("action");
  for (const py::handle step : decisions) {
    auto actions = step.attr(legal_field).cast<py::list>();
    const py::ssize_t size = actions.size();
    if (!size) throw std::invalid_argument("empty legal list");
    width = std::max(width, size);
    total += size;
    legal.emplace_back(std::move(actions));
  }
  Ids ids({count, width});
  Ids columns(count);
  for (py::ssize_t i = 0; i < count; ++i) {
    auto* row = ids.mutable_data(i);
    const auto selected = decisions[i].attr(action_field).cast<Action>();
    const py::ssize_t size = legal[i].size();
    py::ssize_t column = -1;
    for (py::ssize_t j = 0; j < size; ++j) {
      const Action action = legal[i][j].cast<Action>();
      if (action == selected && column < 0) column = j;
      row[j] = action;
    }
    if (column < 0) throw std::invalid_argument("illegal PPO action");
    columns.mutable_data()[i] = column;
    std::fill(row + size, row + width, -1);
  }
  return py::make_tuple(ids, columns, total);
}

// Parallel audit replays recorded moves against a fresh state. This is
// independent of Batch, including its legal lists and neural predictions.
std::array<int, 2> Replay(State& state, const py::list& history,
                          const py::object& randbelow) {
  auto& duel = dynamic_cast<DuelState&>(state);
  std::array<int, 2> counts{};
  std::size_t index = 0;
  for (const auto& entry : history) {
    const Action action = entry.cast<Action>();
    const auto& legal = duel.LegalActionList();
    if (duel.IsTerminal() || !std::binary_search(legal.begin(), legal.end(), action)) {
      throw std::invalid_argument("illegal action at index " + std::to_string(index));
    }
    if (duel.IsChanceNode()) {
      const auto outcomes = duel.ChanceOutcomes();
      const auto slot = randbelow(outcomes.size()).cast<std::size_t>();
      if (outcomes.at(slot).first != action) {
        throw std::invalid_argument("wrong chance outcome at index " +
                                    std::to_string(index));
      }
    } else {
      ++counts.at(duel.CurrentPlayer());
    }
    duel.ApplyAction(action);
    ++index;
  }
  return counts;
}

struct Lane {
  py::object lane;
  py::object state;
  DuelState* duel;
  py::object randbelow;
  std::array<py::object, 2> random;
  int learner;
  std::vector<Action> legal;
};

class Batch {
 public:
  Batch(py::list lanes, bool mirror, py::object bots)
      : mirror_(mirror) {
    if (!bots.is_none()) {
      for (Player seat = 0; seat < 2; ++seat) {
        owners_[seat] = bots[py::int_(seat)];
        auto* bot = owners_[seat].cast<Bot*>();
        if (!dynamic_cast<GreedyBot*>(bot) &&
            !dynamic_cast<TunedGreedyBot*>(bot) &&
            !dynamic_cast<OneStepBot*>(bot) &&
            !dynamic_cast<StrategistBot*>(bot)) {
          throw std::invalid_argument("expected a native ladder bot");
        }
        bots_[seat] = bot;
      }
    }
    for (py::handle lane : lanes) {
      py::object state = lane.attr("state");
      auto* duel = dynamic_cast<DuelState*>(state.cast<State*>());
      if (!duel) throw std::invalid_argument("expected a Duel state");
      auto policy = lane.attr("policy");
      lanes_.push_back({py::reinterpret_borrow<py::object>(lane), state, duel,
                        lane.attr("chance").attr("_randbelow"),
                        {policy[py::int_(0)].attr("random"),
                         policy[py::int_(1)].attr("random")},
                        static_cast<int>(lane.attr("seed").cast<std::uint64_t>() % 2),
                        {}});
    }
  }

  bool Advance() {
    if (!groups_[0].empty() || !groups_[1].empty()) {
      throw std::logic_error("unconsumed rollout batch");
    }
    bool active = false;
    for (auto& lane : lanes_) {
      auto& state = *lane.duel;
      while (state.IsChanceNode()) {
        const auto choices = state.ChanceOutcomes();
        const auto index = lane.randbelow(choices.size()).cast<std::size_t>();
        state.ApplyAction(choices.at(index).first);
      }
      if (state.IsTerminal()) continue;
      active = true;
      const Player seat = state.CurrentPlayer();
      if (mirror_ || seat == lane.learner) {
        groups_[0].push_back(&lane);
      } else {
        groups_[1].push_back(&lane);
      }
    }
    if (bots_[0] && !groups_[1].empty()) {
      // A worker exclusively owns its lanes and bots until all searches
      // in this batch finish. The dispatcher can evaluate other batches.
      {
        py::gil_scoped_release release;
        for (auto* lane : groups_[1]) {
          auto& state = *lane->duel;
          auto& bot = *bots_.at(state.CurrentPlayer());
          state.ApplyAction(bot.Step(state));
        }
      }
      groups_[1].clear();
    }
    return active;
  }

  py::object Observe(bool learner) {
    if (pending_) throw std::logic_error("unconsumed observations");
    if (bots_[0] && !groups_[1].empty()) {
      throw std::logic_error("unfinished rule searches");
    }
    auto& group = groups_[learner ? 0 : 1];
    if (group.empty()) return py::none();
    const py::ssize_t count = group.size();
    Floats obs({count, static_cast<py::ssize_t>(kObservationTensorSize)});
    Ids slots({count, static_cast<py::ssize_t>(generated::kMaterialCount)});
    std::size_t width = 0;
    py::list lanes;
    for (std::size_t i = 0; i < group.size(); ++i) {
      auto& lane = *group[i];
      const auto& state = *lane.duel;
      lanes.append(lane.lane);
      state.ObservationTensor(state.CurrentPlayer(),
                              {obs.mutable_data(i), kObservationTensorSize});
      CardOrder(obs.data(i), slots.mutable_data(i));
      lane.legal = state.LegalActionList();
      if (lane.legal.empty()) throw std::logic_error("empty legal set");
      width = std::max(width, lane.legal.size());
    }
    Ids ids({count, static_cast<py::ssize_t>(width)});
    for (std::size_t i = 0; i < group.size(); ++i) {
      const auto& legal = group[i]->legal;
      auto* row = ids.mutable_data(i);
      std::copy(legal.begin(), legal.end(), row);
      std::fill(row + legal.size(), row + width, -1);
    }
    pending_ = &group;
    width_ = width;
    observations_ = obs;
    return py::make_tuple(lanes, obs, ids, slots);
  }

  void Apply(const Floats& weights, const Floats& logp, const Floats& values,
             const py::object& decision) {
    if (!pending_) throw std::logic_error("missing observations");
    const py::ssize_t rows = pending_->size();
    const auto matrix = [&](const Floats& a) {
      return a.ndim() == 2 && a.shape(0) == rows &&
             a.shape(1) == static_cast<py::ssize_t>(width_);
    };
    if (!matrix(weights) || !matrix(logp) ||
        values.ndim() != 1 || values.shape(0) != rows) {
      throw std::invalid_argument("invalid rollout tensor shape");
    }
    std::vector<double> cumulative;
    for (py::ssize_t i = 0; i < rows; ++i) {
      auto& lane = *(*pending_)[i];
      const Player seat = lane.duel->CurrentPlayer();
      const auto column = Sample(weights.data(i), lane.legal.size(),
                                 lane.random.at(seat), cumulative);
      const Action action = lane.legal[column];
      if (!decision.is_none()) {
        lane.lane.attr("decisions").cast<py::list>().append(
            decision(seat, observations_[py::int_(i)], lane.legal, action,
                     logp.at(i, column), values.at(i)));
      }
      lane.duel->ApplyAction(action);
    }
    pending_->clear();
    pending_ = nullptr;
    observations_ = py::none();
  }

 private:
  bool mirror_;
  std::array<py::object, 2> owners_;
  std::array<Bot*, 2> bots_{};
  std::vector<Lane> lanes_;
  std::array<std::vector<Lane*>, 2> groups_;
  std::vector<Lane*>* pending_ = nullptr;
  std::size_t width_ = 0;
  py::object observations_;
};

}  // namespace

PYBIND11_MODULE(_duel_ladder, module) {
  module.def("replay", &Replay);
  module.def("pack_actions", &PackActions);
  py::class_<Batch>(module, "Batch")
      .def(py::init<py::list, bool, py::object>())
      .def("advance", &Batch::Advance)
      .def("observe", &Batch::Observe)
      .def("apply", &Batch::Apply);
}

}  // namespace open_spiel::seven_wonders_duel
