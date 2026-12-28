#pragma once

#include "config.h"
#include "speech_tokenizer.h"
#include "talker.h"
#include <memory>
#include <optional>
#include <string>
#include <tokenizers_cpp.h>
#include <unordered_map>
#include <vector>

namespace qwen3_tts {

struct SamplingOptions {
  // <= 0 selects greedy decoding.
  float Temperature = 0.9f;
  int TopK = 50;
  float TopP = 1.0f;
  // Applied to codebook 0 only, over the last 64 generated frames.
  float RepetitionPenalty = 1.05f;
  int MaxNewTokens = 8192;
};

// Qwen3-TTS 12Hz CustomVoice: a predefined speaker reads the text.
//
// The talker predicts codebook 0 of each 80 ms frame; the code predictor
// fills in codebooks 1..15; the speech tokenizer decoder turns the codes into
// 24 kHz audio.
class Qwen3TTS : public nn::Module {
public:
  using WeightMap = std::unordered_map<std::string, mx::array>;

  // Loads a checkpoint directory: config.json, generation_config.json,
  // model.safetensors, speech_tokenizer/{config.json,model.safetensors} and
  // the text tokenizer files. Returns nullptr, after logging the reason, if
  // anything is missing or invalid.
  static std::shared_ptr<Qwen3TTS> fromPretrained(const std::string &ModelPath);
  // Builds the model from parsed configs, the weights of both checkpoints
  // (model.safetensors with its "talker." keys and
  // speech_tokenizer/model.safetensors) and the text tokenizer. Returns
  // nullptr, after logging the reason, if anything is missing or invalid.
  static std::shared_ptr<Qwen3TTS>
  create(const ModelConfig &Config,
         const SpeechTokenizerConfig &TokenizerConfig,
         const GenerationConfig &Generation, WeightMap Weights,
         std::unique_ptr<tokenizers::Tokenizer> TextTokenizer) noexcept;

  // Returns the frames as an int32 array of shape (T, 16), or an empty
  // array if the request is invalid.
  mx::array generateCodes(const std::string &Text, const std::string &Speaker,
                          const std::string &Language = "auto",
                          const std::string &Instruct = "",
                          const std::optional<SamplingOptions> &Options = {});
  // Codes (T, 16) -> float32 waveform at sampleRate(). Returns an empty
  // array if the codes have the wrong shape or ids outside the codebook.
  mx::array decode(const mx::array &Codes);
  mx::array generate(const std::string &Text, const std::string &Speaker,
                     const std::string &Language = "auto",
                     const std::string &Instruct = "",
                     const std::optional<SamplingOptions> &Options = {});

  std::vector<std::string> speakers() const;
  std::vector<std::string> languages() const;
  int sampleRate() const { return Tokenizer->config().OutputSampleRate; }
  const ModelConfig &config() const { return Config; }
  const SamplingOptions &defaultSampling() const { return Defaults; }
  std::shared_ptr<Talker> talker() const { return TalkerModule; }
  std::vector<int> encodeText(const std::string &Text) const;
  // Builds the prefill embeddings (1, L, hidden), or nullopt on bad input.
  std::optional<mx::array> buildPrompt(const std::string &Text,
                                       const std::string &Speaker,
                                       const std::string &Language,
                                       const std::string &Instruct = "");

private:
  static std::shared_ptr<Qwen3TTS>
  build(const ModelConfig &Config, const SpeechTokenizerConfig &TokenizerConfig,
        const GenerationConfig &Generation, WeightMap Weights,
        std::unique_ptr<tokenizers::Tokenizer> TextTokenizer);

  ModelConfig Config;
  SamplingOptions Defaults;
  std::shared_ptr<Talker> TalkerModule;
  std::shared_ptr<SpeechTokenizer> Tokenizer;
  std::unique_ptr<tokenizers::Tokenizer> TextTokenizer;
};

} // namespace qwen3_tts
