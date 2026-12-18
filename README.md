# Citron for MacBook Pro

This branch targets the MacBook Pro (M4 Pro, 24 GB) running Qwen4-35B-A3B-UD-IQ1_S with about 10 GiB of memory. With fixed hybrid settings and MTP, it decoded **106.66 tokens/s** on a 45-token prompt and **100.82 tokens/s** on a 65,024-token Python prompt.

The table shows tokens/s for 65,024-token prompts in a 65,536-token window. The fixed settings skip calibration. The default hybrid decoder starts at zero GPU experts and needs more than one 256-token response to finish tuning.

| Hybrid settings | English prefill | English decode | Python prefill | Python decode |
| --- | ---: | ---: | ---: | ---: |
| `--hybrid-experts 4 --hybrid-dense 3` | 610.10 | 79.01 | 610.46 | 81.35 |
| `--hybrid-experts 4 --hybrid-dense 2 --mtp` | 600.99 | 83.77 | 600.94 | 100.82 |

We measured Metal prefill in fresh CLI runs with the default hybrid decoder. Fixed-split decode rates pool three 256-token continuations per prompt from saved prefill checkpoints. See [the MacBook benchmarks](benchmark-macbook.md#65024-token-prompts) for the default settings, CPU and GPU results.

Features:

- Metal handles prefill. The CLI and server default to `--decode hybrid`, which runs attention on Metal. Use `--decode cpu` to run all decode operations on the CPU, including attention.
- Hybrid decode [tunes the GPU shares](benchmark-macbook.md#automatic-expert-split) for routed experts and dense projections independently. Both options default to `auto`. Set either option to fix just that share, or both to skip calibration. The server carries the search and its result across requests.
- `--hybrid-experts N` targets N/8 of routed expert work on Metal (0–8, fractional values allowed). Ordinary decode rounds to the nearest whole expert. With `--mtp`, the verifier chooses the closest mix of paired and single jobs in each layer.
- `--hybrid-dense N` assigns N/8 of the Q4_K recurrent QKV/gate and vocabulary projection rows to Metal (integer 0–8). For example, `--mtp --hybrid-experts 3.7 --hybrid-dense 2` targets 46.25% of expert work and 25% of dense rows. Setting both to zero keeps attention on Metal. Hybrid splits use the same Q8_K integer arithmetic. Switching between CPU and Metal attention can change token choices due to rounding.
- Use `--cpu-threads N` to set the worker count (1–64, default one per performance core). Auto falls back to CPU decode with one worker or if the startup check fails. A fixed positive split requires at least two CPU workers and a successful check. Citron resubmits work if Metal stops waiting for input and reports an error if the request cannot complete.
- Use `--decode gpu` for full Metal decode with FP32 attention queries. Omit `--cpu-threads` in this mode. It uses integer dot products for IQ1_S gate and up projections and floating-point activations for the remaining expert projections. This can change token choices.
- Peak footprint at 64K context was 9.57 GiB without MTP and 10.18 GiB with MTP. The n-gram table and token embeddings stay on the SSD.
- Contexts up to 256K, about 0.7 GiB more per 64K.
- CPU and hybrid decode use INT8 attention queries. The CPU uses FP32 below 64 visible positions.
- MTP with `--mtp`.
- The server caches up to four sessions by default (`--cache-sessions`) and runs one generation at a time. Both Metal and Vulkan use temporary files for prompt checkpoints and inactive sessions by default on macOS. Use `--cache-storage ram` to keep them in memory.

**Vision on macOS.** For the CPU image encoder, we recommend [ggml-org’s Q8_0 projector for Qwen4-35B-A3B (586 MiB)](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf). It is 275 MiB smaller than BF16 and encoded two test images about 12× faster on an M4 Pro. Citron memory-maps the weights so macOS can reclaim the pages between images. The Metal server does not yet accept `--mmproj`.

**Vulkan development on Apple silicon.** To exercise the Linux backend through MoltenVK, build and run with `CITRON_VULKAN=1`. The two builds coexist. Omit the variable to use Metal. Set `model` to the first GGUF shard before running the example.

```sh
brew install vulkan-headers vulkan-loader molten-vk shaderc spirv-tools
CITRON_VULKAN=1 rake compile
echo 'The capital of France is' | CITRON_VULKAN=1 bin/citron --model "$model" --raw-prompt --temperature 0 --max-output-tokens 8
CITRON_VULKAN=1 CITRON_VULKAN_MODEL="$model" ruby test/prompt_cache_test.rb --name /vulkan/
```

MoltenVK uses 16-token prefill batches because widths of 32 and above use RDNA3 cooperative matrices. On Linux, Vulkan defaults to RAM. Use `--cache-storage file` to enable the same file-backed cache as on macOS. Use an RDNA3 GPU to test wide prefill and measure Linux performance.

The rest of this README is unchanged from upstream.

---

**Ports to other hardware, including macOS, are available; see the [wiki](https://github.com/kazuho/citron/wiki).**

# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response). Other RDNA3 cards are supported, provided that they have enough memory.

At commit `595609a`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.3 | 178.02 | 4,565.9 | 232.34 |
| Python | 4,571.2 | 170.48 | 4,567.3 | 304.16 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

We recommend using the GSQ-RCO models from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Save them with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

## Using Citron

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`. Pass the first shard with `--model`; Citron finds the second shard in the same directory.

```sh
bin/citron --listen --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

### DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to the `bin/citron` command to enable DFlash2.

### Images

To accept images, download the [vision projector (903 MB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) and pass its path with `--mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf`. Chat messages can then include images as `image_url` parts with base64 data URLs. Citron encodes each image on the CPU with llama.cpp’s mtmd, which maps the projector (about 0.9 GB) from the file, so the system can reclaim its pages between images.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Three-pass Adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [wiki](https://github.com/kazuho/citron/wiki).

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
