#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <tokenizers_cpp.h>

namespace qwen3_tts {

// Loads tokenizer.json if present. Otherwise builds the equivalent
// Qwen2 tokenizer.json (as transformers' Qwen2Converter does) from
// vocab.json, merges.txt and the added tokens in tokenizer_config.json,
// since the Qwen3-TTS checkpoints ship only those files.
std::unique_ptr<tokenizers::Tokenizer>
loadQwen2Tokenizer(const std::filesystem::path &ModelDir);

// Exposed for testing.
std::string buildQwen2TokenizerJson(const std::filesystem::path &ModelDir);

} // namespace qwen3_tts
