#include "model/qwen3_tts/qwen3_tts.h"
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mlx/io.h>
#include <mlx/random.h>
#include <string>
#include <vector>

namespace {

void writeLE(std::ofstream &F, uint32_t V, int Bytes) {
  for (int I = 0; I < Bytes; ++I) {
    F.put(static_cast<char>((V >> (8 * I)) & 0xff));
  }
}

bool writeWav(const std::string &Path, const mx::array &Audio, int SampleRate) {
  mx::array Pcm = mx::astype(
      mx::round(mx::clip(Audio, mx::array(-1.0f), mx::array(1.0f)) * 32767.0f),
      mx::int16);
  mx::eval(Pcm);
  const uint32_t DataBytes = static_cast<uint32_t>(Pcm.size() * 2);
  std::ofstream F(Path, std::ios::binary);
  if (!F) {
    return false;
  }
  F.write("RIFF", 4);
  writeLE(F, 36 + DataBytes, 4);
  F.write("WAVEfmt ", 8);
  writeLE(F, 16, 4);             // fmt chunk size
  writeLE(F, 1, 2);              // PCM
  writeLE(F, 1, 2);              // mono
  writeLE(F, SampleRate, 4);     // sample rate
  writeLE(F, SampleRate * 2, 4); // byte rate
  writeLE(F, 2, 2);              // block align
  writeLE(F, 16, 2);             // bits per sample
  F.write("data", 4);
  writeLE(F, DataBytes, 4);
  F.write(reinterpret_cast<const char *>(Pcm.data<int16_t>()), DataBytes);
  // close() flushes; a failure there (e.g. a full disk) must not be missed.
  F.close();
  return !F.fail();
}

// Parses all of S as an integer >= Min.
bool parseInt(const std::string &S, int Min, int &Value) {
  const char *End = S.data() + S.size();
  auto [Ptr, Ec] = std::from_chars(S.data(), End, Value);
  return Ec == std::errc() && Ptr == End && Value >= Min;
}

void usage(const char *Prog) {
  std::cerr
      << "usage: " << Prog
      << " <model_dir> <text> [--speaker NAME] [--language LANG]\n"
         "       [--instruct TEXT] [--out FILE.wav] [--seed N] [--greedy]\n"
         "       [--max-tokens N] [--codes-out FILE.npy]\n";
}

} // namespace

int main(int Argc, char **Argv) {
  if (Argc < 3) {
    usage(Argv[0]);
    return 1;
  }
  std::string ModelDir = Argv[1];
  std::string Text = Argv[2];
  std::string Speaker = "vivian";
  std::string Language = "auto";
  std::string Instruct;
  std::string Out = "output.wav";
  std::string CodesOut;
  int Seed = 0;
  bool Greedy = false;
  int MaxTokens = -1;
  for (int I = 3; I < Argc; ++I) {
    std::string Arg = Argv[I];
    auto Next = [&]() -> std::string {
      if (I + 1 >= Argc) {
        usage(Argv[0]);
        std::exit(1);
      }
      return Argv[++I];
    };
    if (Arg == "--speaker") {
      Speaker = Next();
    } else if (Arg == "--language") {
      Language = Next();
    } else if (Arg == "--instruct") {
      Instruct = Next();
    } else if (Arg == "--out") {
      Out = Next();
    } else if (Arg == "--codes-out") {
      CodesOut = Next();
    } else if (Arg == "--seed" || Arg == "--max-tokens") {
      const std::string Value = Next();
      const bool IsSeed = Arg == "--seed";
      if (!parseInt(Value, IsSeed ? 0 : 1, IsSeed ? Seed : MaxTokens)) {
        std::cerr << Arg << " expects "
                  << (IsSeed ? "an integer >= 0" : "an integer >= 1")
                  << ", got \"" << Value << "\"\n";
        return 1;
      }
    } else if (Arg == "--greedy") {
      Greedy = true;
    } else {
      usage(Argv[0]);
      return 1;
    }
  }

  auto Model = qwen3_tts::Qwen3TTS::fromPretrained(ModelDir);
  if (!Model) {
    return 1;
  }
  mx::random::seed(Seed);
  qwen3_tts::SamplingOptions Options = Model->defaultSampling();
  if (Greedy) {
    Options.Temperature = 0.0f;
  }
  if (MaxTokens > 0) {
    Options.MaxNewTokens = MaxTokens;
  }

  mx::array Codes =
      Model->generateCodes(Text, Speaker, Language, Instruct, Options);
  if (Codes.ndim() != 2) {
    return 1;
  }
  if (Codes.shape(0) == 0) {
    std::cerr << "the model ended the utterance before producing any audio\n";
    return 1;
  }
  if (!CodesOut.empty()) {
    mx::save(CodesOut, Codes);
  }
  mx::array Audio = Model->decode(Codes);
  mx::eval(Audio);
  if (Audio.size() == 0) {
    return 1;
  }
  if (!writeWav(Out, Audio, Model->sampleRate())) {
    std::cerr << "could not write " << Out << "\n";
    return 1;
  }
  std::cout << Codes.shape(0) << " frames, "
            << static_cast<double>(Audio.size()) / Model->sampleRate()
            << " s -> " << Out << "\n";
  return 0;
}
