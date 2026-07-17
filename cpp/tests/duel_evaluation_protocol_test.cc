#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "cpp/evaluation/protocol.h"

namespace {

void Check(bool condition) {
  if (!condition) {
    std::cerr << "check failed\n";
    std::exit(1);
  }
}

}

int main() {
  using duel::evaluation::ChanceWord;
  using duel::evaluation::PolicyWord;
  using duel::evaluation::SampleIndex;
  using duel::evaluation::SplitMix64;

  Check(SplitMix64(0) == 0xE220A8397B1DCDAFULL);
  Check(SplitMix64(1) == 0x910A2DEC89025CC1ULL);
  Check(SplitMix64(20260714) == 0xE0C12AB31AB25545ULL);
  Check(SplitMix64(UINT64_MAX) == 0xE4D971771B652C20ULL);

  Check(ChanceWord(30000, 0, 0, {1, 2, 3}) ==
        0x22358A048A7E578FULL);
  Check(PolicyWord(30000, 1, 0x123456789ABCDEF0ULL, 7) ==
        0x5A2497B844649689ULL);

  Check(SampleIndex({0.2, 0.3, 0.5}, 0.0) == 0);
  Check(SampleIndex({0.2, 0.3, 0.5}, 0.2) == 1);
  Check(SampleIndex({0.2, 0.3, 0.5}, 0.5) == 2);
  Check(SampleIndex({0.2, 0.3, 0.5}, 0.999999) == 2);

  const double chance = duel::evaluation::UnitInterval(
      ChanceWord(30000, 0, 0, {1, 2, 3}));
  Check(std::abs(chance - 0.1336294423185731) < 1e-16);
}
