#include "tokenizer.h"
#include "../utils.h"
#include "simdjson.h"
#include "spdlog/spdlog.h"
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace qwen3_tts {
namespace {

std::string jsonEscape(std::string_view S) {
  std::string Out;
  Out.reserve(S.size() + 2);
  Out.push_back('"');
  for (char Ch : S) {
    const auto U = static_cast<unsigned char>(Ch);
    if (Ch == '"' || Ch == '\\') {
      Out.push_back('\\');
      Out.push_back(Ch);
    } else if (U < 0x20) {
      char Buf[8];
      std::snprintf(Buf, sizeof(Buf), "\\u%04x", U);
      Out += Buf;
    } else {
      Out.push_back(Ch);
    }
  }
  Out.push_back('"');
  return Out;
}

const char *boolStr(bool B) { return B ? "true" : "false"; }

// Qwen2 pre-tokenizer split pattern, JSON-escaped.
constexpr const char *Qwen2Pattern =
    R"RE((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+)RE";

constexpr const char *ByteLevel =
    R"({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})";

} // namespace

std::string buildQwen2TokenizerJson(const std::string &Vocab,
                                    const std::string &Merges,
                                    const std::string &TokenizerConfig) {
  // Both files are required: an empty vocab is invalid JSON for the Rust
  // tokenizer (which aborts instead of reporting it), and without merges
  // BPE silently splits every word into bytes.
  if (Vocab.empty() || Merges.empty()) {
    throw std::runtime_error(
        "qwen3_tts: vocab.json and merges.txt are required when there is no "
        "tokenizer.json");
  }

  simdjson::dom::parser Parser;
  simdjson::dom::element Config;
  if (Parser.parse(TokenizerConfig).get(Config)) {
    throw std::runtime_error(
        "qwen3_tts: could not parse tokenizer_config.json");
  }

  std::ostringstream Out;
  Out << R"({"version":"1.0","truncation":null,"padding":null,"added_tokens":[)";
  auto Added = Config["added_tokens_decoder"].get_object();
  if (!Added.error()) {
    bool First = true;
    for (auto Field : Added.value()) {
      auto Tok = Field.value.get_object().value();
      auto Flag = [&](const char *Key) {
        auto R = Tok[Key].get_bool();
        return !R.error() && R.value();
      };
      Out << (First ? "" : ",") << R"({"id":)" << Field.key << R"(,"content":)"
          << jsonEscape(Tok["content"].get_string().value())
          << R"(,"single_word":)" << boolStr(Flag("single_word"))
          << R"(,"lstrip":)" << boolStr(Flag("lstrip")) << R"(,"rstrip":)"
          << boolStr(Flag("rstrip")) << R"(,"normalized":)"
          << boolStr(Flag("normalized")) << R"(,"special":)"
          << boolStr(Flag("special")) << "}";
      First = false;
    }
  }
  Out << R"(],"normalizer":{"type":"NFC"},)"
      << R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[)"
      << R"({"type":"Split","pattern":{"Regex":")" << Qwen2Pattern
      << R"("},"behavior":"Isolated","invert":false},)" << ByteLevel << "]},"
      << R"("post_processor":)" << ByteLevel << R"(,"decoder":)" << ByteLevel
      << R"(,"model":{"type":"BPE","dropout":null,"unk_token":null,)"
      << R"("continuing_subword_prefix":"","end_of_word_suffix":"",)"
      << R"("fuse_unk":false,"byte_fallback":false,"vocab":)" << Vocab
      << R"(,"merges":[)";
  std::istringstream Lines(Merges);
  std::string Line;
  bool First = true;
  while (std::getline(Lines, Line)) {
    if (!Line.empty() && Line.back() == '\r') {
      Line.pop_back();
    }
    if (Line.empty() || Line.rfind("#version", 0) == 0) {
      continue;
    }
    Out << (First ? "" : ",") << jsonEscape(Line);
    First = false;
  }
  Out << "]}}";
  return Out.str();
}

// tokenizers-cpp unwraps its JSON parse in Rust and aborts the process on
// failure, so obviously broken input (an empty or truncated file, a Git LFS
// pointer) is rejected here first. Field-level errors still reach Rust; that
// needs a fallible constructor in tokenizers-cpp.
std::unique_ptr<tokenizers::Tokenizer>
tokenizerFromJson(const std::string &TokenizerJson) {
  simdjson::dom::parser Parser;
  simdjson::dom::element Doc;
  if (TokenizerJson.empty() || Parser.parse(TokenizerJson).get(Doc) ||
      !Doc.is_object() || !Doc["model"].is_object()) {
    throw std::runtime_error(
        "qwen3_tts: the tokenizer is not a valid tokenizer definition");
  }
  return tokenizers::Tokenizer::FromBlobJSON(TokenizerJson);
}

std::unique_ptr<tokenizers::Tokenizer>
loadQwen2Tokenizer(const std::string &Path) {
  const std::filesystem::path Dir(Path);
  // Ask the filesystem: a directory may well be named "*.json".
  if (!std::filesystem::is_directory(Dir)) {
    return tokenizerFromJson(loadBytesFromFile(Path));
  }
  if (std::filesystem::exists(Dir / "tokenizer.json")) {
    return tokenizerFromJson(
        loadBytesFromFile((Dir / "tokenizer.json").string()));
  }
  return tokenizerFromJson(buildQwen2TokenizerJson(
      loadBytesFromFile((Dir / "vocab.json").string()),
      loadBytesFromFile((Dir / "merges.txt").string()),
      loadBytesFromFile((Dir / "tokenizer_config.json").string())));
}

} // namespace qwen3_tts
