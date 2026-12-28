#pragma once
#include "cpp/ai/ladder_search.h"

namespace open_spiel::seven_wonders_duel::engine16 {
using ladder::Scores;
// Bind the coefficient to the real search, including branches played by its opponent.
struct Node : ladder::Node {
  using ladder::Node::Node;
  double c_scale=0.10;
  Scores Improved() const;
  int Select() const;
  double Scale() const;
};
struct Config {
  int budget, kmax, depth;
  bool operator==(const Config&) const=default;
  static Config Get(int b);
};

struct Halving {
  explicit Halving(Config config): cfg(config) {}
  void Start(const Node& node,std::uint64_t word);
  int Next(const Node& node);
  int Winner(const Node& node) const;
  static int keep(int k){return k>4?(k+1)/2:2;}
  int End() const;
  Config cfg;
  int phases=0,consumed=0,boundary=0;
  Scores perturbed;
  std::vector<int> order;
};
} // namespace open_spiel::seven_wonders_duel::engine16
