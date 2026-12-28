#include "halving.h"
#include "cpp/evaluation/protocol.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>

namespace open_spiel::seven_wonders_duel::engine16 {
namespace protocol=::duel::evaluation;
Config Config::Get(int b) {
  switch(b){
    case 16:return {16,4,5};
    case 32:return {32,8,7};
    case 64:return {64,8,9};
    default:throw std::invalid_argument("unregistered search geometry");
  }
}

static double Gumbel(std::uint64_t word, Action action) {
  const auto bits = protocol::SplitMix64(word ^ action) >> 12;
  const double u = (static_cast<double>(bits) + 0.5) * 0x1p-52;
  return -std::log(-std::log(u));
}

void Halving::Start(const Node& node, std::uint64_t word) {
  perturbed = node.logits;
  order.resize(node.legal.size());
  std::iota(order.begin(), order.end(), 0);
  for (int i : order) perturbed[i] += Gumbel(word, node.legal[i]);
  const auto size = std::min<std::size_t>(cfg.kmax, order.size());
  std::partial_sort(order.begin(), order.begin() + size, order.end(),
                    [&](int a, int b) {
                      return perturbed[a] == perturbed[b] ? a < b
                                                          : perturbed[a] > perturbed[b];
                    });
  order.resize(size);
  phases=1;
  for(int k=size;k>2;k=keep(k))++phases;
  consumed=0;
  boundary=End();
}

static bool Better(const Node& node, const Scores& perturbed, int a, int b) {
  const double scale = node.Scale();
  const auto score = [&](int i) {
    return perturbed[i] + scale * (node.sums.at(i) / node.visits.at(i));
  };
  const auto first = score(a), second = score(b);
  return first == second ? a < b : first > second;
}


int Halving::End() const {
  int k=order.size();
  return k==2?cfg.budget:consumed+k*std::max(1,cfg.budget/(phases*k));
}

int Halving::Next(const Node& node) {
  if(node.count==boundary){
    if(order.size()<=2)throw std::logic_error("simulation overrun");
    std::sort(order.begin(),order.end(),[&](int a,int b){return Better(node,perturbed,a,b);});
    order.resize(keep(order.size()));
    consumed=boundary;
    boundary=End();
    if(boundary<=consumed||boundary>cfg.budget)throw std::logic_error("phase end");
  }
  return order.at((node.count-consumed)%order.size());
}

int Halving::Winner(const Node& node) const {
  if (node.count != cfg.budget || order.size() != 2) {
    throw std::logic_error("unfinished root");
  }
  return Better(node, perturbed, order[0], order[1]) ? order[0] : order[1];
}

} // namespace open_spiel::seven_wonders_duel::engine16
