#pragma once

#include "mlx/mlx.h"
#include <iostream>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace mx = mlx::core;
#define assumingUnreachable() __builtin_unreachable()

namespace mlx::core::nn {
class Module : public std::enable_shared_from_this<Module> {
public:
  std::string Name;
  std::unordered_map<std::string, mx::array> Parameters{};
  std::unordered_map<std::string, std::shared_ptr<Module>> Submodules{};

  virtual ~Module() = default;
  mx::array &registerParameter(const std::string &ParamName, mx::array &&W);
  std::unordered_map<std::string, mx::array>
  getWeigts(const std::string &Prefix = "model");
  virtual std::shared_ptr<nn::Module> toQuantized(
      int GroupSize = 64, int Bits = 4, const std::string &Prefix = "",
      const std::unordered_map<std::string, mx::array> &LoadedWeights = {});
  virtual bool hasQuantize() { return false; }
  void update(std::unordered_map<std::string, mx::array> NewParameters);
  void apply(std::string Key, const mx::array &Value);
  template <typename T>
  void registerModule(const std::string &ModuleName,
                      const std::shared_ptr<T> &M) {
    using DecayedT = std::decay_t<T>;
    if (!std::is_base_of<Module, DecayedT>::value) {
      spdlog::error("Invalid subModule.");
      assumingUnreachable();
    }

    if (Submodules.find(ModuleName) == Submodules.end()) {
      Submodules.insert({ModuleName, M});
      Submodules.at(ModuleName)->Name = ModuleName;
    } else {
      spdlog::error("Module already exists.");
      assumingUnreachable();
    }
  }
  template <typename T>
  void registerLayer(const std::string &ModuleName,
                     std::vector<std::shared_ptr<T>> &Layers) {
    if (!std::is_base_of<Module, T>::value) {
      spdlog::error("Invalid subModule.");
      assumingUnreachable();
    }
    for (size_t Idx = 0; Idx < Layers.size(); Idx++) {
      registerModule(ModuleName + "." + std::to_string(Idx), Layers[Idx]);
    }
  }
};
} // namespace mlx::core::nn

template <typename T> void printVec(std::vector<T> Ve) {
  for (auto I : Ve) {
    spdlog::debug("{} ", I);
  }
}

uint64_t fnv1aHash(const mx::array &X);

void debugArray(const mx::array &X, const std::string &Name);
