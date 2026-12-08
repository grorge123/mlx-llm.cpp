#include "gemma3.h"
#include "embedding.h"
#include "language.h"
#include "vision.h"
#include <filesystem>
#include <memory>
#include <mlx/array.h>
#include <mlx/ops.h>
#include <stdexcept>
#include <vector>
namespace gemma3 {

ModelConfig ModelConfig::fromDict(const simdjson::dom::object &Obj) {
  ModelConfig Config;
  auto ModelTypeResult = Obj["model_type"].get_string();
  if (!ModelTypeResult.error()) {
    Config.ModelType = std::string(ModelTypeResult.value());
  }
  auto VocabResult = Obj["vocab_size"].get_int64();
  if (!VocabResult.error()) {
    Config.VocabSize = static_cast<int>(VocabResult.value());
  }
  auto IgnoreResult = Obj["ignore_index"].get_int64();
  if (!IgnoreResult.error()) {
    Config.IgnoreIndex = static_cast<int>(IgnoreResult.value());
  }
  auto ImageTokenResult = Obj["image_token_index"].get_int64();
  if (!ImageTokenResult.error()) {
    Config.ImageTokenIndex = static_cast<int>(ImageTokenResult.value());
  }
  auto HiddenSizeResult = Obj["hidden_size"].get_int64();
  if (!HiddenSizeResult.error()) {
    Config.HiddenSize = static_cast<int>(HiddenSizeResult.value());
  }
  auto PadTokenResult = Obj["pad_token_id"].get_int64();
  if (!PadTokenResult.error()) {
    Config.PadTokenId = static_cast<int>(PadTokenResult.value());
  }
  return Config;
}

Gemma3MultiModalProjector::Gemma3MultiModalProjector(
    const ModelConfig &Config) {
  registerModule("mm_soft_emb_norm",
                 std::make_shared<RMSNorm>(Config.VisionConfig.HiddenSize,
                                           Config.VisionConfig.LayerNormEps));
  registerParameter(
      "mm_input_projection_weight",
      mx::ones({Config.VisionConfig.HiddenSize, Config.TextConfig.HiddenSize}));
  PatchesPerImage =
      Config.VisionConfig.ImageSize / Config.VisionConfig.PatchSize;
  TokensPerSide = static_cast<int>(
      std::sqrt(static_cast<float>(Config.TextConfig.MmTokensPerImage)));
  KernelSize = PatchesPerImage / TokensPerSide;
  AvgPool =
      nn::AvgPool2d(std::vector<int>{KernelSize}, std::vector<int>{KernelSize});
}

mx::array Gemma3MultiModalProjector::forward(const mx::array &X) {
  int B = X.shape()[0];
  int L = X.shape()[2];
  mx::array ReshapedVisionOutputs = transpose(X, {0, 2, 1});
  ReshapedVisionOutputs =
      reshape(ReshapedVisionOutputs, {B, L, PatchesPerImage, PatchesPerImage});
  ReshapedVisionOutputs = transpose(ReshapedVisionOutputs, {0, 2, 3, 1});
  mx::array PooledVisionOutputs = AvgPool.forward(ReshapedVisionOutputs);
  PooledVisionOutputs = transpose(PooledVisionOutputs, {0, 3, 1, 2});
  PooledVisionOutputs = flatten(PooledVisionOutputs, 2);
  PooledVisionOutputs = transpose(PooledVisionOutputs, {0, 2, 1});
  mx::array NormedVisionOutputs =
      std::dynamic_pointer_cast<RMSNorm>(Submodules["mm_soft_emb_norm"])
          ->forward(PooledVisionOutputs);
  mx::array ProjectedVisionOutputs = mx::einsum(
      "btm,md->btd",
      std::vector<mx::array>(
          {NormedVisionOutputs, Parameters.at("mm_input_projection_weight")}));
  return astype(ProjectedVisionOutputs, X.dtype());
}

Model::Model(const ModelConfig &Config) : Config(Config) {
  registerModule("vision_tower",
                 std::make_shared<VisionModel>(Config.VisionConfig));
  registerModule("language_model",
                 std::make_shared<LanguageModel>(Config.TextConfig));
  registerModule("multi_modal_projector",
                 std::make_shared<Gemma3MultiModalProjector>(Config));
  ModelType = Config.ModelType;
}

std::pair<mx::array, mx::array>
Model::getInputEmbeddings(const mx::array &InputIds,
                          const mx::array &PixelValues, const mx::array &Mask) {
  if (PixelValues.size() == 0) {
    mx::array Embeds = std::dynamic_pointer_cast<nn::Embedding>(
                           Submodules["language_model"]
                               ->Submodules["model"]
                               ->Submodules["embed_tokens"])
                           ->forward(InputIds);
    return {Embeds, mx::array({})};
  }
  mx::array InputsEmbeds =
      std::dynamic_pointer_cast<nn::Embedding>(Submodules["language_model"]
                                                   ->Submodules["model"]
                                                   ->Submodules["embed_tokens"])
          ->forward(InputIds);
  mx::array HiddenState = mx::array({}), Temp1 = mx::array({}),
            Temp2 = mx::array({});
  std::tie(HiddenState, Temp1, Temp2) =
      std::dynamic_pointer_cast<VisionModel>(Submodules["vision_tower"])
          ->forward(astype(transpose(PixelValues, {0, 2, 3, 1}),
                           InputsEmbeds.dtype()),
                    true);
  auto NewShape = HiddenState.shape();
  NewShape.insert(NewShape.begin(), 1);
  mx::array ImageFeatures =
      astype(reshape(HiddenState, NewShape), PixelValues.dtype());
  ImageFeatures = std::dynamic_pointer_cast<Gemma3MultiModalProjector>(
                      Submodules["multi_modal_projector"])
                      ->forward(ImageFeatures);
  return _prepareInputsForMultimodal(ImageFeatures, InputsEmbeds, InputIds,
                                     Mask);
}

std::pair<mx::array, mx::array> Model::_prepareInputsForMultimodal(
    const mx::array &ImageFeatures, const mx::array &InputsEmbeds,
    const mx::array &InputIds, const mx::array &AttentionMask) {
  int EmbedDim = ImageFeatures.shape().back();
  int BatchSize = InputIds.shape()[0];
  int SequenceLength = InputIds.shape()[1];
  mx::array ScaledImageFeatures =
      ImageFeatures / std::pow(Config.HiddenSize, 0.5);
  mx::array FinalEmbedding = mx::zeros({BatchSize, SequenceLength, EmbedDim});
  int PadTokenId = Config.PadTokenId;
  mx::array TextMask =
      (InputIds != Config.ImageTokenIndex) & (InputIds != PadTokenId);
  mx::array ImageMask = (InputIds == Config.ImageTokenIndex);
  mx::array PadMask = (InputIds == PadTokenId);
  mx::array TextMaskExpanded = expand_dims(TextMask, -1);
  TextMaskExpanded = repeat(TextMaskExpanded, EmbedDim, -1);
  mx::array PadMaskExpanded = expand_dims(PadMask, -1);
  PadMaskExpanded = repeat(PadMaskExpanded, EmbedDim, -1);
  FinalEmbedding = mx::where(TextMaskExpanded, InputsEmbeds, FinalEmbedding);
  FinalEmbedding = mx::where(PadMaskExpanded, mx::zeros_like(FinalEmbedding),
                             FinalEmbedding);
  int PadSize = FinalEmbedding.shape()[1] - ScaledImageFeatures.shape()[1];
  ScaledImageFeatures =
      mx::pad(ScaledImageFeatures, {{0, 0}, {0, PadSize}, {0, 0}});
  mx::array ImageMaskExpanded = expand_dims(ImageMask, -1);
  ImageMaskExpanded = repeat(ImageMaskExpanded, EmbedDim, -1);
  FinalEmbedding =
      mx::where(ImageMaskExpanded, ScaledImageFeatures, FinalEmbedding);
  FinalEmbedding = mx::where(PadMaskExpanded, mx::zeros_like(FinalEmbedding),
                             FinalEmbedding);
  mx::array AttentionMaskExpanded1 = expand_dims(AttentionMask, 1);
  mx::array AttentionMaskExpanded2 = expand_dims(AttentionMask, 2);
  mx::array FinalAttentionMask4d =
      AttentionMaskExpanded1 * AttentionMaskExpanded2;
  FinalAttentionMask4d = expand_dims(FinalAttentionMask4d, 1);
  return {mx::astype(FinalEmbedding, InputsEmbeds.dtype()),
          FinalAttentionMask4d};
}

namespace {
// For a single sequence, drop leading and trailing padding (mask 0) instead
// of masking it. Masking only covers prefill: the padded keys would stay in
// the KV cache and every later decode step would attend to them, and with
// trailing padding the next token would be sampled from a padded position.
// Dropped tokens never reach the cache. On an empty cache the result is
// identical, since RoPE only depends on relative positions. On a non-empty
// cache the new tokens follow the cached ones directly, as if the input had
// not been padded.
//
// Padding between real tokens is left in place and only masked during
// prefill: dropping it would change the distance between the tokens around
// it.
std::pair<mx::array, mx::array> dropEdgePadding(const mx::array &InputIds,
                                                const mx::array &Mask) {
  if (InputIds.ndim() != 2 || InputIds.shape(0) != 1 ||
      Mask.shape() != InputIds.shape()) {
    return {InputIds, Mask};
  }
  // Copy into row-contiguous storage: a broadcast mask can keep a single
  // element with stride 0, so its data can't be indexed directly.
  mx::array Keep =
      mx::contiguous(mx::flatten(mx::not_equal(Mask, mx::array(0))));
  mx::eval(Keep);
  const bool *KeepData = Keep.data<bool>();
  const int N = static_cast<int>(Keep.size());
  int First = 0;
  while (First < N && !KeepData[First]) {
    ++First;
  }
  if (First == N) {
    throw std::invalid_argument(
        "gemma3: the attention mask has no unmasked tokens");
  }
  int End = N;
  while (!KeepData[End - 1]) {
    --End;
  }
  if (First == 0 && End == N) {
    return {InputIds, Mask};
  }
  return {mx::slice(InputIds, {0, First}, {1, End}),
          mx::slice(Mask, {0, First}, {1, End})};
}
} // namespace

std::tuple<mx::array, std::optional<mx::array>> Model::forward(
    const mx::array &RawInputIds, const mx::array &PixelValues,
    const mx::array &RawMask,
    const std::optional<std::vector<std::shared_ptr<vlm::BaseCache>>> &Cache) {
  auto [InputIds, Mask] = dropEdgePadding(RawInputIds, RawMask);
  auto Pair = getInputEmbeddings(InputIds, PixelValues, Mask);
  mx::array InputEmbeds = Pair.first;

  // Don't pass Pair.second (the 4D mask from getInputEmbeddings) like
  // upstream mlx-vlm does: it is a non-causal 0/1 product of the attention
  // mask, and MLX SDPA treats a non-bool mask as additive, so prefill would
  // lose causal masking. Instead the language model builds causal masks per
  // layer and combines them with the 2D attention mask as key padding.
  return std::dynamic_pointer_cast<gemma3::LanguageModel>(
             Submodules["language_model"])
      ->forward(InputIds, InputEmbeds, std::nullopt, Cache, Mask);
}

std::shared_ptr<Model> Model::fromPretrained(const std::string &ModelPath) {
  std::filesystem::path Path(ModelPath);
  simdjson::dom::parser Parser;
  simdjson::dom::element Doc;
  auto Error = Parser.load((Path / "config.json").string()).get(Doc);
  if (Error) {
    spdlog::error("Could not open config.json");
    assumingUnreachable();
  }
  auto Obj = Doc.get_object();
  ModelConfig ModelConfigObj = ModelConfig::fromDict(Obj.value());
  ModelConfigObj.VisionConfig =
      VisionConfig::fromDict(Obj["vision_config"].get_object().value());
  ModelConfigObj.TextConfig =
      TextConfig::fromDict(Obj["text_config"].get_object().value());
  auto Model = std::make_shared<gemma3::Model>(gemma3::Model(ModelConfigObj));
  std::vector<std::filesystem::path> WeightFiles;
  for (auto &P : std::filesystem::directory_iterator(Path)) {
    if (P.path().extension() == ".safetensors")
      WeightFiles.push_back(P.path());
  }
  if (WeightFiles.empty()) {
    spdlog::error("No safetensors found in {}.", Path.string());
    assumingUnreachable();
  }
  std::unordered_map<std::string, mx::array> Weights;
  for (auto &Wf : WeightFiles) {
    auto W = mx::load_safetensors(Wf.string());
    Weights.insert(W.first.begin(), W.first.end());
  }
  Weights = Model->sanitize(Weights);
  Weights = gemma3::VisionModel(ModelConfigObj.VisionConfig).sanitize(Weights);
  auto QuantResult = Obj["quantization"].get_object();
  if (!QuantResult.error()) {
    auto GroupSize =
        static_cast<int>(QuantResult.value()["group_size"].get_int64());
    auto Bits = static_cast<int>(QuantResult.value()["bits"].get_int64());
    spdlog::info("Quantizing model to {} bits, {} group size.", Bits,
                 GroupSize);
    Model = std::dynamic_pointer_cast<gemma3::Model>(
        Model->toQuantized(GroupSize, Bits, "", Weights));
  }
  Model->update(Weights);
  return Model;
}

std::unordered_map<std::string, mx::array>
Model::sanitize(const std::unordered_map<std::string, mx::array> &Weights) {
  std::unordered_map<std::string, mx::array> Sanitized;
  for (auto &Pair : Weights) {
    std::string Key = Pair.first;
    if (Key.find("vision_tower") == std::string::npos) {
      size_t Pos = Key.find("vision_model");
      if (Pos != std::string::npos)
        Key.replace(Pos, std::string("vision_model").length(), "vision_tower");
    }
    if (Key.find("model") == 0) {
      Key.replace(0, std::string("model").length(), "");
    }
    Sanitized.insert({Key, Pair.second});
  }
  return Sanitized;
}
} // namespace gemma3