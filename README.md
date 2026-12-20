**Ports to other hardware, including macOS, are available; see the [wiki](https://github.com/kazuho/citri-qwen4-rx7900xtx/wiki).**

# Citri

Citri was called Citron until December 2026, and this repository was its home; it is now the Qwen4/RX7900XTX engine, and the core moved to [citri](https://github.com/kazuho/citri).

Citri is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response). Other RDNA3 cards are supported, provided that they have enough memory.

At commit `595609a`, Citri achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.3 | 178.02 | 4,565.9 | 232.34 |
| Python | 4,571.2 | 170.48 | 4,567.3 | 304.16 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The core requires the Ruby `rack`, `rackup` and `webrick` gems. To run `rake test` with Minitest 6, first run `gem install minitest minitest-mock rack rackup webrick`. Minitest 5 includes `minitest/mock`.

This repository is the `Qwen4/RX7900XTX` engine. The `citri` command, its OpenAI-compatible server and the chat UI come from the [citri core repository](https://github.com/kazuho/citri). Clone it next to this checkout, so that the engine finds the core in `../citri` until the `citri` gem is installed.

To install the engine as a gem instead, run `rake gem` here and `gem install citri-qwen4-rx7900xtx-0.1.0.gem`, with the `citri` gem from the core repository installed. Installing fetches the llama.cpp and LangFix commits this release pins, with Git and Git LFS, and builds the engine with the tools above. `citri -e Qwen4/RX7900XTX` then needs no `-I`.

From this checkout, build the engine with the following commands. Run `rake chat_ui` in the core checkout to prepare the chat UI.

```sh
git submodule update --init
rake
```

The commands below run the launcher from the core checkout. `-I lib` adds this engine to its load path, and `-e Qwen4/RX7900XTX` selects it.

We recommend using the GSQ-RCO models from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Save them with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citri also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

## Using Citri

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`. Pass the first shard with `--model`; Citri finds the second shard in the same directory.

```sh
../citri/bin/citri -I lib -e Qwen4/RX7900XTX --listen --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `../citri/bin/citri -I lib -e Qwen4/RX7900XTX --help` for all options.

### DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to the `citri` command to enable DFlash2.

### Images

To accept images, download the [vision projector (903 MB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) and pass its path with `--mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf`. Chat messages can then include images as `image_url` parts with base64 data URLs. Citri encodes each image on the CPU with llama.cpp’s mtmd, which maps the projector (about 0.9 GB) from the file, so the system can reclaim its pages between images.

### Fixing Language Mixtures

Use `--enable-langfix` to reduce unintended language switching in the answer. Citri skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Three-pass Adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

### Command-line Mode

Without `--listen`, Citri reads a prompt from stdin, sends it as one user message, and writes the answer to stdout and any reasoning to stderr.

```sh
echo 'What is the purpose of HTTP caching?' | ../citri/bin/citri -I lib -e Qwen4/RX7900XTX --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

For benchmarks and profiling, `bin/citri-engine` runs one generation in this engine directly and reports its timings. It accepts the same model and sampling options, and `--raw-prompt` completes stdin verbatim.

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [wiki](https://github.com/kazuho/citri-qwen4-rx7900xtx/wiki).

Citri takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
