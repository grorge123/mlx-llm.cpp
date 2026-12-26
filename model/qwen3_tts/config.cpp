#include "config.h"

namespace qwen3_tts {
namespace {

void readInt(const simdjson::dom::object &Obj, const char *Key, int &Out) {
  auto R = Obj[Key].get_int64();
  if (!R.error()) {
    Out = static_cast<int>(R.value());
  }
}

void readFloat(const simdjson::dom::object &Obj, const char *Key, float &Out) {
  // JSON numbers such as 1000000 parse as integers.
  auto R = Obj[Key].get_double();
  if (!R.error()) {
    Out = static_cast<float>(R.value());
    return;
  }
  auto I = Obj[Key].get_int64();
  if (!I.error()) {
    Out = static_cast<float>(I.value());
  }
}

void readBool(const simdjson::dom::object &Obj, const char *Key, bool &Out) {
  auto R = Obj[Key].get_bool();
  if (!R.error()) {
    Out = R.value();
  }
}

void readString(const simdjson::dom::object &Obj, const char *Key,
                std::string &Out) {
  auto R = Obj[Key].get_string();
  if (!R.error()) {
    Out = std::string(R.value());
  }
}

void readIntList(const simdjson::dom::object &Obj, const char *Key,
                 std::vector<int> &Out) {
  auto R = Obj[Key].get_array();
  if (R.error()) {
    return;
  }
  Out.clear();
  for (auto V : R.value()) {
    Out.push_back(static_cast<int>(V.get_int64().value()));
  }
}

void readIntMap(const simdjson::dom::object &Obj, const char *Key,
                std::map<std::string, int> &Out) {
  auto R = Obj[Key].get_object();
  if (R.error()) {
    return;
  }
  for (auto Field : R.value()) {
    Out[std::string(Field.key)] =
        static_cast<int>(Field.value.get_int64().value());
  }
}

} // namespace

CodePredictorConfig
CodePredictorConfig::fromDict(const simdjson::dom::object &Obj) {
  CodePredictorConfig C;
  readInt(Obj, "vocab_size", C.VocabSize);
  readInt(Obj, "hidden_size", C.HiddenSize);
  readInt(Obj, "intermediate_size", C.IntermediateSize);
  readInt(Obj, "num_hidden_layers", C.NumHiddenLayers);
  readInt(Obj, "num_attention_heads", C.NumAttentionHeads);
  readInt(Obj, "num_key_value_heads", C.NumKeyValueHeads);
  readInt(Obj, "head_dim", C.HeadDim);
  readFloat(Obj, "rms_norm_eps", C.RmsNormEps);
  readFloat(Obj, "rope_theta", C.RopeTheta);
  readBool(Obj, "attention_bias", C.AttentionBias);
  readInt(Obj, "num_code_groups", C.NumCodeGroups);
  return C;
}

TalkerConfig TalkerConfig::fromDict(const simdjson::dom::object &Obj) {
  TalkerConfig C;
  auto CP = Obj["code_predictor_config"].get_object();
  if (!CP.error()) {
    C.CodePredictor = CodePredictorConfig::fromDict(CP.value());
  }
  readInt(Obj, "vocab_size", C.VocabSize);
  readInt(Obj, "hidden_size", C.HiddenSize);
  readInt(Obj, "intermediate_size", C.IntermediateSize);
  readInt(Obj, "num_hidden_layers", C.NumHiddenLayers);
  readInt(Obj, "num_attention_heads", C.NumAttentionHeads);
  readInt(Obj, "num_key_value_heads", C.NumKeyValueHeads);
  readInt(Obj, "head_dim", C.HeadDim);
  readFloat(Obj, "rms_norm_eps", C.RmsNormEps);
  readFloat(Obj, "rope_theta", C.RopeTheta);
  auto Rope = Obj["rope_scaling"].get_object();
  if (!Rope.error()) {
    readIntList(Rope.value(), "mrope_section", C.MropeSection);
  }
  readBool(Obj, "attention_bias", C.AttentionBias);
  readInt(Obj, "num_code_groups", C.NumCodeGroups);
  readInt(Obj, "text_hidden_size", C.TextHiddenSize);
  readInt(Obj, "text_vocab_size", C.TextVocabSize);
  readInt(Obj, "codec_eos_token_id", C.CodecEosTokenId);
  readInt(Obj, "codec_think_id", C.CodecThinkId);
  readInt(Obj, "codec_nothink_id", C.CodecNothinkId);
  readInt(Obj, "codec_think_bos_id", C.CodecThinkBosId);
  readInt(Obj, "codec_think_eos_id", C.CodecThinkEosId);
  readInt(Obj, "codec_pad_id", C.CodecPadId);
  readInt(Obj, "codec_bos_id", C.CodecBosId);
  readIntMap(Obj, "codec_language_id", C.CodecLanguageId);
  readIntMap(Obj, "spk_id", C.SpkId);
  auto Dialect = Obj["spk_is_dialect"].get_object();
  if (!Dialect.error()) {
    for (auto Field : Dialect.value()) {
      auto S = Field.value.get_string();
      if (!S.error()) {
        C.SpkIsDialect[std::string(Field.key)] = std::string(S.value());
      }
    }
  }
  return C;
}

DecoderConfig DecoderConfig::fromDict(const simdjson::dom::object &Obj) {
  DecoderConfig C;
  readBool(Obj, "attention_bias", C.AttentionBias);
  readInt(Obj, "latent_dim", C.LatentDim);
  readInt(Obj, "codebook_dim", C.CodebookDim);
  readInt(Obj, "codebook_size", C.CodebookSize);
  readInt(Obj, "decoder_dim", C.DecoderDim);
  readInt(Obj, "hidden_size", C.HiddenSize);
  readInt(Obj, "intermediate_size", C.IntermediateSize);
  readFloat(Obj, "layer_scale_initial_scale", C.LayerScaleInitialScale);
  readInt(Obj, "head_dim", C.HeadDim);
  readInt(Obj, "num_attention_heads", C.NumAttentionHeads);
  readInt(Obj, "num_hidden_layers", C.NumHiddenLayers);
  readInt(Obj, "num_key_value_heads", C.NumKeyValueHeads);
  readInt(Obj, "num_quantizers", C.NumQuantizers);
  readInt(Obj, "num_semantic_quantizers", C.NumSemanticQuantizers);
  readFloat(Obj, "rms_norm_eps", C.RmsNormEps);
  readFloat(Obj, "rope_theta", C.RopeTheta);
  readInt(Obj, "sliding_window", C.SlidingWindow);
  readIntList(Obj, "upsample_rates", C.UpsampleRates);
  readIntList(Obj, "upsampling_ratios", C.UpsamplingRatios);
  return C;
}

SpeechTokenizerConfig
SpeechTokenizerConfig::fromDict(const simdjson::dom::object &Obj) {
  SpeechTokenizerConfig C;
  auto D = Obj["decoder_config"].get_object();
  if (!D.error()) {
    C.Decoder = DecoderConfig::fromDict(D.value());
  }
  readInt(Obj, "output_sample_rate", C.OutputSampleRate);
  readInt(Obj, "decode_upsample_rate", C.DecodeUpsampleRate);
  return C;
}

ModelConfig ModelConfig::fromDict(const simdjson::dom::object &Obj) {
  ModelConfig C;
  auto T = Obj["talker_config"].get_object();
  if (!T.error()) {
    C.Talker = TalkerConfig::fromDict(T.value());
  }
  readString(Obj, "tts_model_size", C.TtsModelSize);
  readString(Obj, "tts_model_type", C.TtsModelType);
  readInt(Obj, "im_start_token_id", C.ImStartTokenId);
  readInt(Obj, "im_end_token_id", C.ImEndTokenId);
  readInt(Obj, "tts_pad_token_id", C.TtsPadTokenId);
  readInt(Obj, "tts_bos_token_id", C.TtsBosTokenId);
  readInt(Obj, "tts_eos_token_id", C.TtsEosTokenId);
  return C;
}

GenerationConfig GenerationConfig::fromDict(const simdjson::dom::object &Obj) {
  GenerationConfig C;
  readFloat(Obj, "temperature", C.Temperature);
  readInt(Obj, "top_k", C.TopK);
  readFloat(Obj, "top_p", C.TopP);
  readFloat(Obj, "repetition_penalty", C.RepetitionPenalty);
  readInt(Obj, "max_new_tokens", C.MaxNewTokens);
  return C;
}

} // namespace qwen3_tts
