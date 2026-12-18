# Citron on MacBook Pro

These measurements use a MacBook Pro with an M4 Pro (8 performance cores, 16-core GPU) and 24 GB of memory, running Qwen4-35B-A3B UD-IQ1_S with the default 64K-token context unless noted. Metal processes the prompt. The CPU and GPU share the packed weights during generation.

## CPU and Metal baselines

These measurements use `5b77f48`, the default 768-token prefill batch and greedy sampling. The fixed hybrid runs use `--hybrid-experts 4` with `--hybrid-dense 3` for ordinary decode and `--hybrid-dense 2` with `--mtp`. Those settings came from earlier sweeps on this Mac. They skip calibration.

### Short prompts

Each fresh CLI launch generated 128 tokens from the 45-token prime-number prompt. Rates exclude the first generated token. All eight runs produced identical text and each MTP run accepted 59 of 67 proposals.

| Decoder | Decode tok/s | With MTP tok/s |
| --- | ---: | ---: |
| Hybrid, fixed | 79.82 | 106.66 |
| Hybrid, default at startup | 71.23 | 65.27 |
| CPU | 71.03 | 90.36 |
| GPU | 65.59 | 62.77 |

The default hybrid decoder spent the whole response at zero GPU experts and zero dense rows on Metal. Metal still ran attention. The default runs included five Metal worker restarts without MTP and four with MTP.

```sh
echo 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  bin/citron --model "$model" --reasoning off --temperature 0 --presence-penalty 0 --seed 42 \
    --max-output-tokens 128 --hybrid-experts 4 --hybrid-dense 2 --mtp
```

### 65,024-token prompts

Each run used one of the [frozen prompts](benchmark.md#reproduce-the-iq3_xxs-results) in a 65,536-token window and generated 256 tokens. Rates are in tokens/s.

| Decoder | English | English with MTP | Python | Python with MTP |
| --- | ---: | ---: | ---: | ---: |
| Hybrid, fixed | 79.01 | 83.77 | 81.35 | 100.82 |
| Hybrid, after automatic tuning | 81.69 | 87.04 | 82.89 | 96.35 |
| Hybrid, default at startup | 66.46 | 72.13 | 67.66 | 72.65 |
| CPU | 69.90 | 70.18 | 69.43 | 75.06 |
| GPU | 59.50 | 54.16 | 59.48 | 57.51 |

Fresh CLI launches measured Metal prefill through the first generated token and the default decoder's first response. Each launch finished measuring the initial split and started testing one eighth on Metal. None completed calibration.

| Metal prefill | English tok/s | Python tok/s | Peak footprint across both runs |
| --- | ---: | ---: | ---: |
| Without MTP | 610.10 | 610.46 | 9.57 GiB |
| With MTP | 600.99 | 600.94 | 10.18 GiB |

For the fixed, post-calibration, CPU and GPU rows, we reused one saved prefill checkpoint per prompt. For each run we restored the state, processed the last prompt token and timed the 255 tokens after the first emission. Rates pool 765 timed tokens over three runs. We excluded one warmup continuation for fixed hybrid, CPU and GPU, and all calibration continuations for automatic tuning. Timed runs include Metal worker restarts. We ran one benchmark at a time and repeated one English MTP search after detecting competing CPU load.

Each decoder produced byte-identical text with and without MTP. The three decoders produced different continuations and had different MTP acceptance rates. All hybrid runs matched the fresh CLI output.

| Decoder | English accepted | Python accepted |
| --- | ---: | ---: |
| Hybrid | 108/146 | 117/138 |
| CPU | 105/150 | 118/137 |
| GPU | 107/148 | 116/139 |

To reproduce the fixed hybrid settings, prepare the files as described in [benchmark.md](benchmark.md#reproduce-the-iq3_xxs-results) and set `model` to the first UD-IQ1_S shard.

```sh
bin/citron --raw-prompt --model "$model" --context-size 65536 --max-output-tokens 256 --seed 42 \
    --temperature 0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repetition-penalty 1 \
    --hybrid-experts 4 --hybrid-dense 2 --mtp < build/verifier/strata-code.prompt
```

For ordinary decode, remove `--mtp` and set `--hybrid-dense 3`. Omit both hybrid options for the default search, or replace them with `--decode cpu` or `--decode gpu`. Use `strata-english.prompt` for English.

### Beyond 64K

`--context-size` accepts up to 262,144 tokens. Each additional 64K tokens of capacity costs about 0.75 GB for the KV cache and pooled indexer keys, allocated at startup. Joining the English and Python texts with a newline before applying the chat template produced 130,026 tokens. With `--context-size 262144 --decode cpu` and MTP off, a fresh CLI launch prefilled at 597.21 tokens/s and decoded 128 greedy tokens at 64.73 tokens/s. Peak memory footprint was 11.68 GiB.

## Build and use

Use a recent Ruby with development headers, Rake, CMake, Make and Xcode Command Line Tools. Metal compiles the shaders at runtime. Put both [Unsloth UD-IQ1_S shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) together on a local SSD.

```sh
git submodule update --init deps/llama.cpp
rake native
model=/path/to/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
echo 'Write a Ruby method that adds two numbers.' | bin/citron --model "$model" --reasoning off
ruby test/metal_test.rb "$model"
```

To run `rake test` with Minitest 6, first run `gem install minitest minitest-mock webrick`. Minitest 5 includes `minitest/mock`.

On macOS the CLI and server default to `--decode hybrid`. The CPU uses one worker per performance core. Use `--cpu-threads N` to change the worker count or `--decode gpu` for full Metal generation. CPU generation needs ARM dot product and BF16 support. Ordinary decoding skips the MTP weights and state. Add `--mtp` to try a single speculative token per step. This costs about 610 MiB extra at 65,536 tokens. For HTTP serving install the `webrick` gem, run `rake chat_ui` and start `bin/citron --model "$model" --listen`. The DFlash2, three-pass adapter and LangFix options in the [README](README.md) require Vulkan.

The server accepts concurrent clients and processes one generation at a time. Set `prompt_cache_key` or the `X-Conversation-ID` header to identify a conversation across requests. Without a key, Citron matches sessions by prompt prefix. `--cache-sessions` defaults to four, including the active session.

The active KV cache stays in shared memory. During prefill, Citron saves recurrent state (about 63 MiB) every 8,192 tokens and just before the final prompt token. It keeps fewer checkpoints farther from the tail. If a tail changes, Citron can rewind to the last matching checkpoint and replay from there. Only when switching sessions does it save the used KV rows and pooled keys to disk.

`--cache-size MIB` sets the budget for checkpoints and inactive sessions (1 GiB by default). `--cache-storage file` is the macOS default for Metal and Vulkan. Use `--cache-storage ram` to match the Linux default. Citron evicts the least recently used sessions first. It unlinks temporary files in `TMPDIR` as soon as it opens them, so the cache disappears on exit.

Metal uses one shared allocation for packed weights. The 32 MiB n-gram cache and 4 MiB token cache fetch packed rows from SSD. Prompt processing overlaps these reads with the preceding GPU batch. The default prefill batch is 768 tokens. Attention processes 128 queries at a time to limit scratch space. With a 64K context and MTP off, `--prefill-batch 128` saves about 74 MiB and `--prefill-batch 1024` uses about 29 MiB more than the default. Large batches multiply half-precision tiles with float accumulation, so changing batch width can change the continuation. See the [Metal prefill measurements](#apple-silicon-metal-backend).

All weights use the CPU decoder's layout, packed in memory at load without changing either file, and the Metal kernels read the same layout. The CPU kernels quantize activations, so greedy outputs can differ from `--decode gpu`. See the [CPU measurements](#cpu-generation-on-m4-pro) and the [MTP comparison](#cpu-mtp-on-m4-pro).

### Image input

Download [ggml-org’s Q8_0 projector](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) and start the server with it.

```sh
bin/citron --model "$model" --listen --mmproj /path/to/mmproj-Qwen4-35B-A3B-Q8_0.gguf
```

Send images as base64 data URLs in `image_url` parts of chat messages. The CPU encodes images with llama.cpp’s memory-mapped projector. Metal processes the resulting embeddings alongside text. All three decode modes support images with or without `--mtp`.

### Testing the Vulkan backend on macOS

Developers can use MoltenVK to test the Linux backend on Apple silicon, including session restore. Set `model` to the first GGUF shard.

```sh
brew install vulkan-headers vulkan-loader molten-vk shaderc spirv-tools
CITRON_VULKAN=1 rake compile
echo 'The capital of France is' | CITRON_VULKAN=1 bin/citron --model "$model" --raw-prompt --temperature 0 --max-output-tokens 8
CITRON_VULKAN=1 CITRON_VULKAN_MODEL="$model" ruby test/prompt_cache_test.rb --name /vulkan/
```

MoltenVK uses 16-token prefill batches. Wider batches require RDNA3 cooperative matrices. Omit `CITRON_VULKAN` to use the default Metal build.

### Automatic expert split

With `--decode hybrid`, Metal always runs attention. The CLI and server default to `--hybrid-experts auto --hybrid-dense auto`. Either option can be fixed independently.

On our M4 Pro, the best fixed settings were `--hybrid-experts 4 --hybrid-dense 3` without MTP and `--hybrid-experts 4 --hybrid-dense 2 --mtp` with MTP.

Each automatic share starts at zero and increases by one eighth at a time. Citron tries each setting for 128 target forwards, skipping the first 32 to let the processors adjust to the load. Over the remaining 96 forwards it times the expert phase and the Q4_K recurrent QKV/gate and vocabulary projections separately, including the wait for both processors. It scans two settings past each automatic share's best time or until it reaches eight. The server carries the search across requests and keeps the selections for the lifetime of the model.

With MTP, one verification counts as one forward. Dense time includes the draft vocabulary projection. For the expert target, Citron fits a quadratic to the fastest measured time and its two immediate neighbors when both exist. It keeps the fractional minimum. A manual `--hybrid-experts` setting also accepts fractions from 0 to 8. Single-row decode rounds to the nearest whole expert.

The verifier processes common routed experts together while preserving each row's summation order. To estimate the work, it counts one paired job as 1.5 single jobs, since the pair shares weights and performs two dot products. For each of the nine possible overlap counts it precomputes the combination of whole jobs nearest the target. At `--hybrid-experts 3.7`, Metal gets seven of sixteen singles if the rows have no experts in common, or four of eight pairs if they match completely.

Citron reports measurements and selections on stderr and stops timing after calibration. The shared expert, recurrent state update and recurrent output projection stay on the CPU. Use `--decode cpu` to move attention to the CPU as well.

For the post-calibration rates [above](#65024-token-prompts), each prompt and MTP setting started with a new search. We replayed the same 256-token continuation until the search settled, then timed the next three replays. Both GPU shares are in eighths. The table counts the replay in which tuning finished as part of calibration.

| Prompt | MTP | Expert target | Dense rows | Calibration replays |
| --- | --- | ---: | ---: | ---: |
| English | Off | 4.00 | 3 | 4 |
| English | On | 4.10 | 2 | 7 |
| Python | Off | 4.00 | 3 | 4 |
| Python | On | 3.64 | 2 | 7 |

Without MTP the searches picked the same settings as the fixed runs. The two sets of measurements differed by 2.68 tokens/s on English and 1.54 tokens/s on Python, illustrating the variation between runs.

CPU generation uses FP32 queries below 64 visible positions and quantizes queries to INT8 for ARM dot products at longer lengths. In hybrid mode, Metal computes attention for both KV heads and rounds queries to the same INT8 grid. Full Metal generation (`--decode gpu`) always uses float32 queries. See the [speed and prediction comparison](#q8-query-key-scores-on-cpu).

## Earlier measurements

The sections below record earlier revisions of this port. Several predate Metal prefill with CPU decoding: there the CPU also processed the prompt, one token at a time, and `--cpu` selected it.

### Earlier Python split search at 65,024 prompt tokens

These measurements used the earlier search that started at four GPU experts. Two sweeps in opposite orders measured all nine hybrid splits, including zero with Metal attention. Each sweep included an independent search. Fixed and post-search runs timed the same 128 greedy tokens after the anchor. Searches retained their state across replays of up to 128 forwards from the same prefill checkpoint. All outputs matched the reference. Throughput in tokens/s pools elapsed time and token counts across the two runs.

| CPU workers | MTP | Fastest fixed split | Fixed tok/s | Auto picks | During search | After search |
|---:|:---|---:|---:|:---|---:|---:|
| 2 | Off | 7 | 44.24 | 7, 7 | 42.82 | 44.26 |
| 2 | On | 7 | 43.39 | 7, 7 | 38.83 | 43.30 |
| 4 | Off | 5 | 66.12 | 6, 6 | 61.75 | 59.79 |
| 4 | On | 6 | 68.27 | 6, 6 | 65.70 | 68.71 |
| 6 | Off | 6 | 65.17 | 6, 4 | 63.47 | 60.71 |
| 6 | On | 4 | 81.22 | 5, 5 | 78.00 | 81.94 |
| 8 | Off | 3 | 81.47 | 4, 3 | 78.45 | 81.53 |
| 8 | On | 4 | 94.03 | 4, 4 | 87.21 | 92.89 |

The search took 288–352 tokens without MTP and 533–770 with MTP. Throughput varied even at a fixed split. With four workers and MTP off, both searches picked six because it ran faster than five during the search. Five won both fixed sweeps. The eight-worker session logged 33 Metal worker restarts.

### Apple silicon Metal backend

On a 24 GB M4 Pro with a 16-core GPU, the UD-IQ1_S target processed the 65,024-token Python prompt at **603.70 tokens/s**. Prompt time fell from 147.3 to 114.3 and then 107.7 seconds. All three runs returned the three codes in order and produced byte-identical output over 256 generated tokens. Each row is one fresh greedy CLI launch with a 65,536-token context and MTP disabled.

| Metal graph and shaders | Batch | Prefill tokens/s | Decode tokens/s | Arena MiB | Peak footprint GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| b5a2f48 | 256 | 441.57 | 48.32 | 896.4 | 9.539 |
| 78d5139, wider tiles and windowed scratch | 768 | 568.70 | 48.66 | 896.7 | 9.542 |
| Router reuse, grouped DeltaNet and 24-job expert tiles | 768 | 603.70 | 48.41 | 896.7 | 9.520 |

All runs used the same native extension with support for window offsets. The baseline loaded the previous graph and shaders. Going from batch 256 to 768 at `78d5139` increased the macOS peak memory footprint by 3.2 MiB. The separate maximum resident set size counter rose by 239 MiB. An earlier batch-256 launch measured 441.10 prefill and 47.44 decode tokens/s.

As in the Radeon prefill path, jobs are grouped by expert before the matrix multiplies. Metal assigns up to 32 jobs per segment and picks an 8-, 16-, 24- or 32-job kernel for each segment. Large dense projections use 64 output rows by 64 positions. The intermediates for pool selection, attention logits and value reduction cover at most 128 queries. The scheduler reuses scratch as soon as each producer's final consumer finishes. For a 1,024-token batch, this reduced the arena from 1,233.3 to 926.1 MiB.

An isolated mixer experiment used the first layer's 260 × 8,192 Q8_0 projection, 768 synthetic input rows and seven timed GPU samples per path. The production half-precision matrix path took 1.030 ms. Packing each 32-element activation block into signed bytes took 0.118 ms and expanding those bytes back to half in the matrix kernel took another 0.939 ms including multiplication. A separate integer implementation processed four output rows and four positions per SIMD group, with widened byte products and integer accumulation. It took 2.381 ms plus 0.124 ms for activation packing. Compared with the float vector kernel on the first 16 rows, relative L2 errors were 0.029%, 0.385% and 0.382% respectively. These measurements cover only this projection.

Use the same frozen Python fixture from [the reproduction instructions](benchmark.md#reproduce-the-iq3_xxs-results) and set `model` to the first UD-IQ1_S shard. Run each command separately.

```sh
/usr/bin/time -l bin/citron --raw-prompt --model "$model" --context-size 65536 \
    --max-output-tokens 256 --seed 42 --temperature 0 --top-p 0.95 --top-k 20 \
    --min-p 0 --presence-penalty 0 --repetition-penalty 1 < build/verifier/strata-code.prompt
ruby diagnostics/bench-metal "$model" 768 quick 64768
ruby diagnostics/bench-metal "$model" 256 decode 65024
```

The first command measures fresh prefill and generation. The diagnostic measures a warm graph with synthetic input, zero prior KV and real weights. It excludes tokenization, row fetches and sampling. The `decode` mode repeats selected kernels to estimate their cost. Cache effects and noise make those estimates non-additive.

For decode, count one read per active weight. This checkpoint uses 1.2834 GB of non-routed weights before the head, 0.2312 GB from eight experts per layer and a 0.2861 GB output matrix per token. Multiply the total by the emitted rate and divide by the measured 512 MiB sequential GPU read rate. This ratio measures useful weight throughput. It excludes KV, state and temporary traffic. Prefill reuses each weight across many positions, so that ratio does not measure prefill efficiency.

For the separate CPU experiment, run `rake metal_cpu` then `build/bench-metal-cpu "$model"`. This compares a read-only scan with dot products on the same allocation. It omits layer synchronization, activation preparation, attention, state updates and sampling.

#### Metal prefill by component

The graph performs 2,808,954,880 useful projection multiply-adds per input token, counting eight selected experts per layer. At two operations per multiply-add this is 5.618 GFLOP/token. Dividing this work by full prompt time includes the cost of attention, recurrence, the final vocabulary projection and host overhead in the time, while excluding them from the work count. Padding and dequantization also receive no extra credit.

| Python, 65,024 tokens | Tokens/s | Useful projection TFLOP/s | Reference TFLOP/s | Ratio |
| --- | ---: | ---: | ---: | ---: |
| M4 Pro, UD-IQ1_S, batch 768 | 603.70 | 3.39 | 6.311 measured | 53.7% |
| RX 7900 XTX, IQ3_XXS, batch 4,096, `8ecd8fb` | 4,528.3 | 25.44 | 123 catalog | 20.7% |

[AMD rates the RX 7900 XTX](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html) at 123 TFLOP/s for FP16 matrix operations and 960 GB/s. [Apple lists 273 GB/s](https://support.apple.com/en-us/121555) for this M4 Pro without a matrix throughput figure. The Metal control keeps 16 independent 8×8 products in registers per SIMD group with FP16 inputs and FP32 accumulators. It reports the median of seven GPU times after four warmups. The ratios have different denominators and cannot establish which device is better utilized. Dividing the two token rates by their respective rated bandwidths gives the Mac 46.9% of the Radeon rate per GB/s. Actual DRAM traffic was not measured.

```sh
ruby diagnostics/bench-metal-prefill "$model" build/verifier/strata-code.prompt 768 3072
ruby diagnostics/bench-metal-prefill "$model" build/verifier/strata-code.prompt 768 63744
```

Each command processes the prefix, then replays the next 768 real tokens from the same checkpoint. GPU times exclude embedding row fetches, CPU submission and sampling. The benchmark groups adjacent dispatches by kernel and projection shape, averages four replays and verifies recurrent state against an ordinary prefill after each replay. It also times the unsplit graph before and after the four passes.

At position 3,072, the unsplit graph fell from 1,300.87 to 1,222.52 ms. The sum of the individual times fell from 1,300.60 to 1,223.69 ms. The router reuses each group of four input tokens across two output rows. DeltaNet reuses each query and key across four adjacent value channels and fetches two positions together. Both preserve arithmetic order. Adding the 24-job tile reduced routed projection time from 365.75 to 360.64 ms. A separate Q8 mixer experiment cut that kernel to 73.51 ms but raised the unsplit time to 1,239.35 ms, so it was dropped.

At position 63,744 the two unsplit times were 1,284.44 and 1,311.58 ms. The split sum reached 1,414.47 ms, 9% above their mean. Treat the late column as approximate. Pool construction, scoring and selection together rose from 18.39 to 79.82 ms. QK, softmax and value accumulation rose from 98.71 to 117.82 ms.

<details>
<summary>All 44 Metal kernel and shape timings for the Python prompt</summary>

Before and after refer to position 3,072 at `78d5139` and with the new kernels. Late uses the new kernels. The router and recurrence previously used `mm_f32` and `delta_net`. The last two columns count useful projections at position 3,072 and use the same matrix control for all projection shapes, including the float vector kernels.

| Kernel and input × output width | Before ms | After ms | Late ms | After TFLOP/s | After / control |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tile_wide_q4_k 2048x12288` | 222.628 | 222.506 | 245.472 | 5.212 | 82.6% |
| `tile_group_iq1_s 2048x512` | 141.798 | 140.160 | 149.456 | 4.413 | 69.9% |
| `tile_group_iq2_xxs 512x2048` | 96.066 | 94.839 | 102.786 | 4.348 | 68.9% |
| `tile_wide_q8_0 8192x260` | 81.207 | 81.633 | 89.188 | 3.206 | 50.8% |
| `tile_wide_q4_k 4096x2048` | 76.374 | 76.362 | 84.086 | 5.062 | 80.2% |
| `tile_wide_q5_k 2048x8192` | 51.870 | 51.813 | 57.886 | 4.974 | 78.8% |
| `tile_wide_q4_k 256x8192` | 51.635 | 51.643 | 56.965 | 4.990 | 79.1% |
| `tile_group_iq1_m 2048x512` | 52.140 | 51.256 | 58.134 | 4.022 | 63.7% |
| `tile_group_iq2_xxs 2048x512` | 50.458 | 49.537 | 59.440 | 4.162 | 65.9% |
| `qk` | 45.466 | 45.521 | 52.348 | — | — |
| `delta_prompt` | 82.365 | 43.495 | 47.707 | — | — |
| `attend` | 42.183 | 42.195 | 54.604 | — | — |
| `tile_wide_q5_k 2048x512` | 36.722 | 36.703 | 40.667 | 4.388 | 69.5% |
| `mm_router 2048x256` | 66.644 | 32.266 | 34.877 | 0.998 | 15.8% |
| `tile_wide_q5_k 4096x2048` | 26.772 | 26.695 | 29.771 | 4.827 | 76.5% |
| `tile_group_iq2_xs 512x2048` | 25.288 | 24.844 | 29.986 | 4.149 | 65.7% |
| `rms` | 18.333 | 18.678 | 19.159 | — | — |
| `combine` | 17.332 | 17.530 | 18.289 | — | — |
| `mix_streams` | 17.344 | 17.481 | 18.416 | — | — |
| `tile_wide_q5_k 512x2048` | 13.700 | 13.712 | 15.098 | 4.698 | 74.4% |
| `softmax` | 10.924 | 10.991 | 10.872 | — | — |
| `conv` | 9.812 | 9.824 | 10.339 | — | — |
| `experts` | 9.560 | 9.666 | 10.286 | — | — |
| `pool_keys` | 8.394 | 8.394 | 9.052 | — | — |
| `select_pools` | 6.701 | 6.702 | 22.927 | — | — |
| `swiglu` | 5.583 | 5.620 | 5.997 | — | — |
| `tile_wide_bf16 2048x8192` | 4.792 | 4.783 | 5.363 | 5.388 | 85.4% |
| `norm` | 4.534 | 4.698 | 4.934 | — | — |
| `tile_wide_bf16 2048x512` | 3.402 | 3.403 | 3.808 | 4.733 | 75.0% |
| `pool_matrix` | 3.258 | 3.290 | 47.836 | — | — |
| `tile_q8_0 2048x64` | 3.240 | 3.264 | 3.559 | 1.850 | 29.3% |
| `attention_gate` | 2.729 | 2.831 | 3.015 | — | — |
| `plan_experts` | 2.719 | 2.717 | 2.909 | — | — |
| `delta_prepare` | 1.913 | 1.865 | 1.981 | — | — |
| `rope` | 1.266 | 1.296 | 1.368 | — | — |
| `tile_wide_bf16 2048x2048` | 1.238 | 1.232 | 1.334 | 5.230 | 82.9% |
| `tile_bf16 2048x128` | 1.196 | 1.211 | 1.340 | 3.324 | 52.7% |
| `mm_f32 2048x1` | 0.718 | 0.731 | 0.774 | 0.172 | 2.7% |
| `route` | 0.593 | 0.593 | 0.648 | — | — |
| `ple_conv` | 0.532 | 0.532 | 0.549 | — | — |
| `low_rank` | 0.422 | 0.434 | 0.456 | — | — |
| `ple_gate` | 0.337 | 0.343 | 0.347 | — | — |
| `embedding` | 0.239 | 0.233 | 0.249 | — | — |
| `cache_kv` | 0.168 | 0.170 | 0.186 | — | — |

</details>

### CPU generation on M4 Pro

On the 24 GB M4 Pro at `7659bd1`, the following command processed 45 prompt tokens and emitted 128 tokens with the UD-IQ1_S checkpoint. Omit `--cpu-threads 8` for the Metal comparison. Both runs used greedy decoding without MTP. The CLI counts the prompt through the first emitted token, then times the remaining 127 tokens.

```sh
echo 'Write a Python function that returns the first n primes. Explain why it works, then write three tests.' |
  /usr/bin/time -l bin/citron --model "$model" --cpu-threads 8 --reasoning off \
    --temperature 0 --presence-penalty 0 --max-output-tokens 128
```

| Backend | Startup | Prompt tokens/s | Decode tokens/s | Peak footprint |
| --- | ---: | ---: | ---: | ---: |
| CPU, 8 threads | 5.49 s | 66.49 | 64.85 | 8.52 GiB |
| Metal | 3.37 s | 35.07 | 52.50 | 9.47 GiB |

These are individual cold launches with 65,536 tokens of capacity. Short prompts include first-use overhead and touch only a small part of the cache. CPU runs with one and four threads decoded at 15.27 and 49.96 tokens/s. All three CPU thread counts produced identical text. Metal generated a different implementation. With a separate 2,967-token retrieval prompt, the eight-thread CPU path returned the requested code and measured 61.17 prompt and 50.94 decode tokens/s. Metal returned the same code at 396.71 prompt and 49.53 decode tokens/s. The explanations differed in formatting.

Run `diagnostics/active-weights "$model"` to break down active parameters and packed bytes per token by encoding. The non-routed portion includes the router, shared experts, norms, convolutions and vocabulary projection. It uses 2,316,792,960 weights (1,569,460,736 bytes). The eight selected experts per layer use 1,006,632,960 weights (231,211,008 bytes). These counts exclude MTP, embedding lookups, KV and recurrent state. That version partitioned dense output rows across workers and assigned one expert per worker at eight threads. Set `CITRON_CPU_PROFILE=1` to report per-operation time including synchronization and the portion worker zero spent waiting.

#### CPU MTP on M4 Pro

Use `--cpu --mtp` for the embedded single-token drafter. CPU prefill still uses batch one and populates the draft cache. During decode the CPU verifies the anchor and proposal together. Both use the same dense weight panels. The routed experts follow each token's selected IDs separately. An intermediate DeltaNet state preserves the anchor on rejection. The drafter shares the target's packed vocabulary projection. At 65,536 tokens, enabling MTP adds 0.454 GiB of packed weights and 136.9 MiB of arena capacity.

Each entry below is a fresh greedy CLI run on eight performance cores using the UD-IQ1_S model and default FP32 query-key scoring. Both modes produced byte-identical output for each prompt. Prefill includes the first emitted token. Decode times the next 127 tokens.

| Prompt | Mode | Prompt tokens/s | Decode tokens/s | Accepted drafts | Peak footprint GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Primes, 45 tokens | Ordinary | 81.08 | 71.11 | — | 8.512 |
| Primes, 45 tokens | MTP | 80.96 | 86.05 | 60/67 | 9.040 |
| Sampling code, 1,367 tokens | Ordinary | 78.41 | 69.57 | — | 8.539 |
| Sampling code, 1,367 tokens | MTP | 70.39 | 69.60 | 58/69 | 9.066 |

To reproduce the CLI runs, use the primes command above with and without `--mtp`. For the code prompt, replace the input with the file created below. The diagnostic loads one model with MTP enabled, saves the prefix, warms up each mode once, then alternates the decoders in two rounds of ordinary, MTP, MTP, ordinary. It compares token IDs after every pass and reports aggregate throughput across four timed passes per decoder. The ordinary passes skip the drafter while keeping its weights resident.

```sh
{ echo 'Explain this code. Give a detailed walkthrough of how the sampling logic works, including an example.'
  cat lib/citron/sampling.rb
} > build/cpu-sampling.prompt
diagnostics/bench-cpu-mtp "$model"
diagnostics/bench-cpu-mtp "$model" 128 build/cpu-sampling.prompt
```

| Warm decode | Ordinary tokens/s | MTP tokens/s | Change |
| --- | ---: | ---: | ---: |
| Primes | 74.01 | 78.84 | +6.5% |
| Sampling code | 68.05 | 71.29 | +4.8% |

The warm results isolate decode after model loading, prefill and row cache warmup. With only one draft per round, low acceptance can erase the gain. MTP remains opt-in.

#### Overlapping the shared and routed experts

Use `diagnostics/bench-cpu-ffn "$model" 192` after `rake native`. The diagnostic loads one model, saves the prompt state, generates a greedy reference and replays it with a warm row cache. Each schedule runs at each position twice, rotating between tokens in forward and reverse order. The test compares the top 20 token IDs and their float scores byte for byte after every step. The expert timer starts at top-eight selection and stops before the branch outputs are combined. Decode timing includes the rest of the graph, embedding fetches and candidate selection.

Set `CITRON_CPU_FFN` to select a schedule with `--cpu-threads 8`. The original `serial` schedule uses all eight workers for the routed branch, then all eight for the shared branch. The other schedules assign seven workers to routing and the routed gate and up projections. The eighth runs the shared expert concurrently. Each worker keeps the same rows through the gate, up and SwiGLU operations. The schedules differ in how they divide the routed down projections.

| Schedule | Down projection assignment |
| --- | --- |
| `static` | The seven routed workers split all output rows evenly. |
| `dynamic` | The shared worker joins the seven routed workers in claiming chunks of 512 output rows. |
| `rejoin` | Each of the eight workers takes one whole expert as soon as its preceding work and all routed inputs are ready. |

The three runs below used 168, 192 and 256 decode steps respectively. Each schedule processed 1,232 timed steps in total. All top-20 candidate rows matched exactly. The runs used the same model, prompt and eight workers. Times varied between runs, so small differences in throughput should be treated cautiously.

| Schedule | 168 tokens, tok/s | 192 tokens, tok/s | 256 tokens, tok/s | Mean expert ms/token across runs |
| --- | ---: | ---: | ---: | ---: |
| `serial` | 67.51 | 63.60 | 63.72 | 5.91 |
| `static` | 68.06 | 65.50 | 65.26 | 5.67 |
| `dynamic` | 70.30 | 64.83 | 66.07 | 5.46 |
| `rejoin` | 68.83 | 65.18 | 66.25 | 5.41 |

The eight-thread default is `rejoin`. It gave the lowest median expert time in each run and avoids a work queue. When the requested thread count exceeds the performance-core count, `helpers` assigns the additional workers to the shared expert and wakes them once per layer. Other counts use `serial` by default. Schedules apply to the validated UD-IQ1_S layer layout. macOS controls actual core placement.

With the original schedule, 12 workers decoded at 13.20 tokens/s versus 63.53 with eight on the short prompt. In separate profiled runs, worker zero spent 62.36 of 76.78 ms per token waiting at barriers with 12 workers, versus 2.79 of 14.84 ms with eight. This measures time at synchronization points, including scheduling delays. It does not isolate hardware barrier cost.

The 12-worker shared-expert experiments ranged from 34.91 to 53.44 tokens/s. Letting the additional workers claim small routed chunks gave 41.25 tokens/s. The final CLI check measured 34.91 tokens/s for `--cpu-threads 12` and 62.64 for `--cpu` (eight workers). Both emitted the same 128 tokens as the original CPU implementation.

#### CPU decode bandwidth and time outside projections

Run `diagnostics/bench-cpu-stages "$model" 128` on the first UD-IQ1_S shard. Optionally append a prompt file. The diagnostic uses one worker per reported performance core. It times greedy decode after saving the prompt state, then rewinds and repeats the same continuation with separate branches and with overlap. All three passes must return identical top-20 IDs and scores. The wall timer includes embedding fetches, the graph, candidate selection and sampling. It excludes prefill, the first sampled token, detokenization and terminal output.

The final warm pass on the M4 Pro measured 14.80 ms per token over 128 steps after a 45-token prompt. A contiguous 512 MiB scan of the same model allocation sustained a median 240.66 GB/s over 21 passes. Throughput counts packed projection bytes once per token, including scale metadata. It is a useful-work metric. Physical DRAM traffic also depends on caches, table lookups, state updates and other reads and writes.

| Stage | MB/token | ms/token | Effective GB/s | Same rows, read only GB/s |
| --- | ---: | ---: | ---: | ---: |
| Dense projections including router and head | 1,475.82 | 7.759 | 190.21 | 214.94 |
| Overlapping shared and routed branches including top-eight selection | 318.05 | 5.161 | 61.62 | 162.46 |
| Whole token including all other work | 1,793.87 | 14.799 | 121.22 | — |

The separate-branch replay isolates the selected IQ projections (231.21 MB at 51.80 GB/s) and shared projections including SwiGLU (86.84 MB at 126.53 GB/s). These separate times cannot be added to the overlapping branch time. Read-only replay uses the last step's selected expert IDs, retains matrix boundaries and synchronization, and skips the arithmetic. Each control uses the median batch by total duration among seven batches.

- The uninterrupted scan of all non-routed projection rows including shared weights reached 233.20 GB/s. Matrix boundaries, smaller transfers and synchronization reduced the dense scan rate. The empty dense schedule took 0.153 ms. Adding activation packing took that to 0.288 ms. These controls are separate experiments and distinguish sources of cost without assuming that compute and memory times add.
- Reading the routed rows reached 238.50 GB/s without matrix barriers and 206.80 GB/s with them. Their live dot products took 4.464 ms versus 1.118 ms for the synchronized scan. With eight workers, a further control splits each expert into eight tiles. Reading eight different tiles with the IQ kernels sustained 50.91 GB/s. Repeating the first tile eight times sustained 52.82 GB/s in equivalent weights processed. Cutting unique bytes by 8× had little effect. This points to work inside the IQ kernels, including dependent codebook loads, index and sign extraction, scales and dot products. The experiment does not separate individual instruction costs.
- Outside those two live stages, normalization and residual mixing took 0.663 ms, recurrent updates 0.475 ms, attention 0.296 ms, dispatch and completion 0.228 ms, candidate selection and sampling 0.123 ms, expert merge 0.057 ms, embedding fetch and PLE work 0.027 ms, and other host work 0.009 ms. The first pass spent 0.439 ms fetching rows versus 0.014 ms on replay. Worker-zero wait time is already included in the stage timers. It includes waiting for other workers to finish useful work.

After a 2,967-token retrieval prompt, a warm 32-step replay took 17.909 ms/token (55.84 tokens/s). Dense projections used 7.281 ms (202.70 GB/s), experts 5.282 ms (60.21 GB/s), attention 4.086 ms and everything else 1.260 ms. Scoring selected keys, softmax and value accumulation took 3.932 ms of the attention time. Pool scoring and selection took 0.080 ms, and KV updates, RoPE and gating took 0.075 ms.

#### Splitting routed experts between CPU and Metal

On the M4 Pro with UD-IQ1_S, eight CPU workers, INT8 attention and MTP off, four of the eight routed experts on Metal minimized median expert time in each quantization group. The shared expert stayed on the CPU. The GPU used Q8_K activations and integer dot products. The sweep covered zero through eight GPU experts on both prompts. The table shows the three closest splits in a separate 128-step comparison.

| Gate and up / down | Layers | 3 GPU | 4 GPU | 5 GPU |
|---|---|---:|---:|---:|
| IQ1_S / IQ2_XXS | 0–23 | 66.2 / 71.5 | 60.0 / 64.0 | 69.9 / 70.5 |
| IQ1_M / IQ2_XXS | 24–31 | 67.2 / 73.1 | 61.4 / 65.5 | 73.2 / 73.5 |
| IQ2_XXS / IQ2_XS | 32–39 | 81.5 / 88.7 | 69.6 / 73.7 | 81.4 / 81.5 |

Each pair is microseconds per layer for the 45-token and 4,096-token prompts. The diagnostic decodes full tokens with identical input IDs, averages the time from routing through both branches before the merge across each group, then takes the median over two passes in opposite order. Worker zero spent 0.6–0.8 µs per layer polling and copying the reply with three GPU experts, 3.4–9.6 µs with four and 28.3–33.9 µs with five. This interval overlaps work by other CPU threads and is already included in the table.

The diagnostic now defaults to a 4,096-token inventory coding prompt and 4,096 replay steps. It also reports free generation throughput separately. To sweep all splits, run `ruby diagnostics/bench-metal-experts "$model" 4096 - 4,1,6,3,0,7,2,5,8`.

#### Hybrid decode with MTP

With `--mtp`, the CPU drafts one proposal and the hybrid decoder verifies both rows. Sweeping zero through eight GPU experts over 64 generated tokens again gave the lowest median expert time at four GPU experts for all three groups. Across 40 layers, the expert work for a pair took 5.27 ms after 45 prompt tokens and 5.67 ms after 4,096. Run `ruby diagnostics/bench-metal-experts --mtp "$model" 256 build/verifier/strata-code.prompt 0,3,4,5` to compare the neighboring splits on the frozen Python prompt. The per-layer times in this mode are per verifier row. The separate replay is single-row decode.

The following rates are generated tokens per second with layer timing disabled. Each configuration ran four 192-token greedy continuations in rotated and reversed orders from the same prefilled checkpoint. Each timing includes the last prompt token through sampling the final output, excluding prefill and loading. The short prompt asks for a Python primes function. The long prompt uses the first 4,015 and last 81 tokens of the inventory coding prompt.

| Routed experts | MTP | 45 prompt tokens | 4,096 prompt tokens |
|---|---|---:|---:|
| 8 CPU | Off | 77.0 | 69.7 |
| 8 CPU | On | 83.1 | 74.3 |
| 4 CPU + 4 Metal | Off | 89.9 | 78.1 |
| 4 CPU + 4 Metal | On | 92.7 | 84.9 |
| 3 CPU + 5 Metal | On | 91.7 | 83.0 |

All configurations produced identical tokens. MTP accepted 86 of 104 proposals on the short prompt and 87 of 103 on the long prompt. The whole-token rates for four and five GPU experts overlapped across individual runs.

#### GPU-only integer experts and the frozen Python prompt

The table uses the README's 65,024-token `strata-code.prompt` in a 65,536-token window on the M4 Pro. Each run generated 256 greedy tokens. The rate is 510 tokens divided by the combined time after the first token in two passes in opposite orders. Each comparison shared one resident UD-IQ1_S model and prefilled checkpoint. The GPU rows were rerun after tuning their threadgroup sizes. The CPU and hybrid rows come from the earlier comparison on the same machine. Each pair of runs used the same target and draft weights with MTP enabled or disabled for generation.

| Decoder | Ordinary tokens/s | MTP tokens/s | Accepted proposals |
|---|---:|---:|---:|
| CPU, INT8 attention | 70.02 | 71.08 | 118/137 |
| CPU and Metal, four routed experts each | 76.74 | 84.76 | 118/137 |
| Metal, float activations | 58.29 | 56.87 | 115/139 |
| Metal, integer IQ1_S gate/up only | 59.84 | 57.97 | 116/139 |
| Metal, integer routed IQ projections | 57.50 | 56.57 | 118/136 |

In the [Python command above](#65024-token-prompts), use `--hybrid-experts 4 --hybrid-dense 4` for hybrid decode or replace both hybrid options with `--decode gpu` for Metal with integer IQ1_S gate/up. Omit `--mtp` for the first column of rates. The all-float and all-integer routed GPU variants were experimental controls. All configurations returned all three codes. The two CPU configurations generated identical tokens. Each GPU configuration matched its own MTP output. Changing GPU arithmetic changed the text.

The Metal-only path uses the hybrid decoder's Q8_K activation packing, integer products and ordered block accumulation. Metal handles routing, the shared expert and the merge. Prefill retains its existing kernels, including one- and two-token tails. On a replay of the same 32 input tokens from the float continuation, the GPU timestamp medians below include the concurrent shared branch. Each operation ran in its own encoder for this measurement. Free generation used the usual single encoder per graph.

| Fused projection | Layers | Float µs/layer | Integer µs/layer |
|---|---:|---:|---:|
| IQ1_S gate/up | 24 | 74.08 | 59.00 |
| IQ1_M gate/up | 8 | 53.58 | 62.67 |
| IQ2_XXS gate/up | 8 | 53.79 | 73.50 |
| IQ2_XXS down | 32 | 30.83 | 42.29 |
| IQ2_XS down | 8 | 29.92 | 40.54 |

The integer version handles 16 outputs per SIMD group, with two independent sets of eight for down. A sweep at 4,096 prompt tokens also tested 32 and 64 gate/up rows. IQ1_S rose from 59 to 71 and 123 µs per layer. The sampled top-20 IDs and scores were identical across integer dispatch sizes. Using integer math only on the first 24 layers' gate/up projections saves about 0.36 ms per token in this replay. Switching the 32 IQ2_XXS down projections to integer math costs about 0.37 ms alone.

A separate CPU/hybrid trace of the Python workload measured 11.80 ms per emitted token for hybrid MTP. Routed and shared experts took 2.94 ms versus 4.87 ms on CPU with MTP. They processed 342 MB of packed weights per emitted token, including repeated reads, for 116 versus 70 GB/s. The router and merge added 0.35 ms on the hybrid path. KV attention took 1.73 ms, including 0.37 ms for pool scores, 0.36 ms for selection, 0.34 ms for query–key scores, 0.14 ms for softmax and 0.49 ms for the value sum. The two vocabulary projections took 1.40 ms combined. The hybrid trace includes draft work and rejected proposals.

#### Time and headroom by decode stage on M4 Pro

These are milliseconds per **emitted** token for four CPU and four Metal routed experts with Q8_K activations. The shared expert runs on one CPU worker. Two timed 192-token continuations per configuration used the same checkpoints and prompts as above. The timers include worker synchronization. MTP includes rejected proposals and draft cache updates. All continuations matched the ordinary decoder's output for each prompt.

| Stage | 45 ordinary | 45 MTP | 4,096 ordinary | 4,096 MTP | MTP gap at 45 / 4,096 |
|---|---:|---:|---:|---:|---:|
| Routed and shared experts, including top-8 selection | 2.59 | 2.83 | 2.58 | 2.86 | 1.08 / 1.07 |
| Recurrent projections | 2.65 | 1.58 | 2.65 | 1.63 | 0.22 / 0.39 |
| Vocabulary projections, target and draft | 1.22 | 1.35 | 1.23 | 1.36 | 0.07 / 0.16 |
| Stream mixing projections | 1.38 | 0.89 | 1.39 | 0.88 | 0.11 / 0.22 |
| Attention and indexer projections | 1.06 | 0.64 | 1.05 | 0.67 | 0.15 / 0.20 |
| KV attention, including pool selection | 0.13 | 0.11 | 1.00 | 0.97 | 0.04 / 0.66 |
| Recurrent state and convolution | 0.43 | 0.51 | 0.44 | 0.55 | ≈0 / ≈0 |
| Router projection | 0.43 | 0.29 | 0.42 | 0.30 | 0.08 / 0.09 |
| Remaining draft work | — | 0.23 | — | 0.32 | 0.16 / 0.10 |
| PLE projections | 0.18 | 0.18 | 0.19 | 0.18 | 0.02 / 0.02 |
| Merge, normalization, other operations and host time | 0.75 | 0.75 | 0.76 | 0.93 | — |
| **Total** | **10.82** | **9.36** | **11.71** | **10.65** | |

The gap compares separate 96-token replays in a temporary diagnostic build. Controls read the same weights or selected KV entries, skip arithmetic and restore recorded outputs. The state control retains the state reads and writes. The expert control also checks every routed ID and retains the CPU–GPU exchanges. The gaps are differences between median stage times over two passes per variant for experts and six for the other stages. They indicate the scale of potential savings. A real kernel must still compute the result. Frequency changes, scheduling and memory contention affect several stages together, so adding the gaps would overstate the precision of a throughput prediction.

| Expert branches doing reads only | 45 MTP | 4,096 MTP |
|---|---:|---:|
| None | 2.92 | 3.01 |
| GPU | 2.84 | 3.06 |
| CPU routed and GPU | 2.91 | 2.99 |
| CPU shared and GPU | 2.53 | 2.78 |
| All three | 1.83 | 1.94 |

When both routed branches only read weights, the shared expert finishes last by an average of 1.54 / 1.66 ms per emitted token. In a separate trace with all arithmetic enabled, the receiving worker spent 0.64 / 0.43 ms polling and copying results. Only 0.35 / 0.20 ms elapsed after all CPU branches finished. That interval includes outstanding GPU computation. At 4,096 tokens, the KV attention gap breaks down into 0.09 ms for query–key scores, 0.15 ms for softmax and 0.41 ms for weighting and accumulating values.

The eight-worker read benchmark reached 232–235 GB/s. A mixed read of separate 512 MiB buffers at the expert CPU/GPU byte ratio reached 249–251 GB/s. With MTP, expert kernels processed 348 / 345 MB of packed weights per emitted token, or 123 / 121 GB/s. The corresponding vocabulary projections processed 232 / 227 GB/s. These rates count a paired panel once and repeated expert reads twice. Anchor and proposal shared 3.43 / 3.24 of eight routed IDs on average. Actual DRAM traffic depends on cache reuse. The memory controller histograms sampled about every 225 µs, too slowly to isolate a 60–75 µs expert layer. Across the full decode, the system-wide read plus write histogram averaged about 65% / 58% of the mixed streaming control with MTP and 76% / 71% without it.

#### How well the CPU experts scale

Set `CITRON_SCALE_THREADS=N` on `diagnostics/bench-cpu-stages "$model" 48` to run the branches in sequence twice without scan controls. The table shows the second 48-step pass at each worker count. The routed column includes the three IQ projections, and the shared column includes its Q5_K projections, coefficient and activation. The wait column measures the part of routed time that worker zero spent at the barriers.

| Workers | Routed ms | Routed GB/s | GB/s per worker | Worker zero wait ms | Shared GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 30.4143 | 7.60 | 7.60 | 0.0008 | 40.55 |
| 2 | 15.4251 | 14.99 | 7.49 | 0.1213 | 73.37 |
| 3 | 10.5499 | 21.92 | 7.31 | 0.2012 | 97.84 |
| 4 | 7.9309 | 29.15 | 7.29 | 0.1911 | 118.39 |
| 5 | 6.5169 | 35.48 | 7.10 | 0.2558 | 134.49 |
| 6 | 5.5025 | 42.02 | 7.00 | 0.2498 | 129.25 |
| 7 | 4.8448 | 47.72 | 6.82 | 0.2859 | 119.71 |
| 8 | 4.3828 | 52.75 | 6.59 | 0.3464 | 138.52 |

The isolated one-thread IQ kernels below need 28.947 ms to process 231.21 MB, or 7.99 GB/s. The same mix in the graph measured 7.60 GB/s. Eight workers achieved 6.94× the in-graph rate. Ideal linear scaling would take 3.802 ms versus the measured 4.383 ms. Worker zero spent 0.346 ms waiting. Some of that wait coincides with useful work on other workers. This measurement cannot isolate frequency changes or OS scheduling.

Including the shared branch gives an idealized eight-worker estimate of 318.05 MB divided by (30.414 + 2.142) / 8 ms, or 78.2 GB/s. The warm overlapping run achieved 79% of that estimate. The overlap includes top-eight selection and SwiGLU as well as the projections. It gives seven workers to routed gate/up and eight to routed down. The estimate assumes perfect load balance and excludes selection and routed SwiGLU.

#### Grouped CPU attention

The stage timings above used two adjacent query heads per worker. That expanded each Q8_0 key and value four times. At 64 or more visible positions the CPU now distributes the query-key dot products by four-position pool and KV head. The eight queries for one KV head reuse each expanded key. Workers normalize complete score rows, then split the values by 32-channel block. A tile of 64 positions occupies 8 KiB of worker stack. Each expanded value contributes to eight heads in the original position order. The KV cache format and arena size are unchanged.

In all ten attention layers of this checkpoint the Q, K and V projections use Q5_K weights, Q8_K activations and SDOT. The attention calculation itself uses float32 queries, expanded Q8_0 keys and values, and float32 FMA. The indexer's Q and K projections use BF16 with BFDOT. It caches one FP16 key per four tokens and scores that key against four FP32 queries. Scoring is skipped while every pool fits in the 512-pool selection.

This experiment compared the head-pair and grouped FP32 traversals. On the 2,967-token retrieval prompt, each mode replayed the same 32 steps six times in alternating order with a warm row cache. All top-20 IDs and scores matched byte for byte. Timings include candidate extraction and exclude prompt processing and output formatting.

| CPU attention traversal | QK + softmax + values, ms/token | Whole step, ms/token | Tokens/s |
| --- | ---: | ---: | ---: |
| Head pairs | 4.219 | 19.207 | 52.06 |
| Grouped | 1.414 | 16.965 | 58.94 |

Grouped QK took 0.803 ms, softmax 0.134 ms and value accumulation 0.477 ms. In a separate warm stage replay, all attention operations including RoPE, gating, KV updates, index scoring (0.052 ms) and pool selection (0.047 ms) took 1.558 ms/token.

#### Q8 query-key scores on CPU

These measurements compared SDOT with the former grouped FP32 implementation during CPU prefill and decode. Below 64 visible positions both settings use the head-pair traversal. Each worker quantizes its group's eight query heads in 32-element blocks, retaining float32 scales. Four SDOT lanes score four query heads against the same Q8_0 key. Four consecutive positions share the packed queries. The worker's 2,304-byte panel lives on its stack. KV storage, the indexer, softmax and value accumulation are unchanged.

The following runs used eight workers on the M4 Pro. The diagnostic saved a grouped FP32 prefix and replayed the same reference token IDs in both modes. Each mode runs six times with the order reversed on alternate pairs. The timing covers the decode step through candidate selection. Agreement counts each distinct position once. The top-20 column counts common candidate IDs regardless of rank.

| Prompt | QK ms, FP32 / SDOT | Attention ms, FP32 / SDOT | Tokens/s, FP32 / SDOT | Same top choice | Top-20 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short code, 501 tokens | 0.187 / 0.123 | 0.342 / 0.288 | 67.62 / 64.22 | 31/32 | 615/640 |
| Retrieval, 2,967 tokens | 0.803 / 0.353 | 1.393 / 0.983 | 60.68 / 62.16 | 32/32 | 596/640 |
| Code, 1,943 tokens | 0.754 / 0.341 | 1.379 / 0.941 | 58.82 / 60.53 | 123/128 | 2,451/2,560 |

Attention here covers QK, softmax and value accumulation. The 1,943-token code prompt was also processed from the beginning with SDOT. The first emitted token matched. On the following 128 reference inputs, 120 top choices matched. These comparisons measure prediction changes under forced inputs. A free-running continuation can diverge after the first change.

The current diagnostic compares SDOT against the head-pair FP32 reference. Run `diagnostics/bench-cpu-attention "$model" 32` for retrieval or `diagnostics/bench-cpu-attention "$model" 128 code` for code review. For the short case, pass a prompt file in place of `code` with 32 steps. The file contained “Explain how this code works in detail and write tests for its numerical accuracy.” on one line followed by the first 30 lines of `src/neon/decode.h`. Timing varied more than the savings in QK. The first step after the common prefix showed RMS differences of 0.01395 in the last layer’s ungated attention output and 0.08742 in the vocabulary logits. Both include changes propagated from earlier layers.

#### Parallel pool selection and value prefetch

With `--hybrid-experts 4 --hybrid-dense 4`, eight CPU workers and MTP off, the following comparison used the 65,024-token Python prompt and a shorter version containing its first 4,015 and last 81 tokens. Each pair started from the same prefill checkpoint. A diagnostic build alternated the kernels from `60e8d9c` and the updated kernels, reversing the order in successive pairs. All six pairs at each length produced identical 256-token continuations and bit-identical final vocabulary logits.

Each cell shows the old and new means in ms/token over the 255 steps after the first token. The rate uses total elapsed time with tracing enabled.

| Stage | 4,096 tokens | 65,024 tokens |
|---|---:|---:|
| Pool scores | 0.035 → 0.035 | 0.402 → 0.394 |
| Pool selection | 0.042 → 0.041 | 0.361 → 0.117 |
| Value accumulation | 0.504 → 0.452 | 0.505 → 0.473 |
| All three plus QK and softmax | 1.083 → 1.029 | 1.853 → 1.547 |
| Generation, tokens/s | 78.55 → 78.62 | 72.28 → 73.99 |

Selection runs in parallel from 4,096 complete pools (16,384 tokens) onward. Each worker refines the same cutoff and counts winners in preceding slices to preserve the original order, including ties. Value accumulation prefetches the next 64 positions while expanding the current tile. The five attention stages together took less time in every pair. Whole-token times varied enough to obscure the improvement at 4,096 tokens.

With MTP enabled, the same five stages took 1.051 → 1.020 ms per emitted token at 4,096 tokens and 1.944 → 1.623 ms at 65,024 tokens over six pairs. Pool selection accounted for 0.287 ms of the long-context improvement. Four separate pairs with tracing disabled measured 91.47 → 91.89 and 80.22 → 83.54 tokens/s respectively. Only the longer prompt improved in all four pairs. Both versions accepted 118 of 137 proposals on each prompt. A separate replay compared both rows of every verifier call and found bit-identical logits.

### Single-thread CPU kernels on M4 Pro

Run `rake cpu_bench` and then `build/bench-cpu "$model"` with the first Qwen4-35B-A3B-UD-IQ1_S shard. Both shards must be in the same directory. Append a format such as `iq1_s` to run just that format. The NEON kernels use ARM dot product and BF16 instructions. The test runs one high-priority thread and lets macOS choose the core.

The following table predates the [IQ kernel update](#iq-dot-products-on-m4-pro). Each value is the median of three runs, each with 11 timed passes after warmup. The projection tests use real weights, synthetic prepacked activations and eight experts per layer without MTP. For IQ projections the test cycles through disjoint expert sets to scan at least 128 MiB per pass and divides elapsed time by the number of sets. GB/s counts packed weight bytes only. The scan reads the same data without computing projections. F32 covers routing projections.

| Format | MB/token | Scan GB/s | ggml GB/s | NEON GB/s | Speedup | NEON ms/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 84.21 | 93.87 | 79.53 | 94.20 | 1.18× | 0.894 |
| BF16 | 68.16 | 97.37 | 4.22 | 65.66 | 15.56× | 1.038 |
| Q8_0 | 189.68 | 92.33 | 58.62 | 85.94 | 1.47× | 2.207 |
| Q5_K | 273.94 | 92.85 | 28.46 | 44.46 | 1.56× | 6.161 |
| Q4_K | 946.67 | 90.73 | 35.24 | 52.50 | 1.49× | 18.031 |
| IQ2_XS | 19.40 | 96.87 | 6.66 | 7.47 | 1.12× | 2.595 |
| IQ2_XXS | 103.81 | 93.44 | 5.85 | 7.88 | 1.35× | 13.182 |
| IQ1_M | 29.36 | 92.91 | 4.71 | 7.74 | 1.65× | 3.791 |
| IQ1_S | 78.64 | 93.20 | 5.06 | 8.39 | 1.66× | 9.379 |

The projection times sum to 57.28 ms for NEON and 99.38 ms for ggml's per-row `vec_dot`. These isolated timings exclude file I/O, setup, activation preparation, expert selection, attention, state updates and sampling. The benchmark processes one format at a time and repacks in place without expanding the weights. A separate run peaked at 937 MiB for the benchmark process.

The remaining tests use resident, consecutive embedding rows and four-tap filters. The ggml comparison uses `to_float` for embeddings and one four-element `vec_dot` call per channel for filters. The filter test excludes history updates.

| Operation | ggml µs/token | NEON µs/token | NEON GB/s |
| --- | ---: | ---: | ---: |
| F32 convolution, 30 layers | 443.260 | 66.995 | 58.69 |
| F16 convolution, 1 layer | 24.099 | 1.644 | 39.87 |
| IQ4_NL main embedding, 1 × 2048 | 0.516 | 0.128 | 9.03 |
| IQ4_NL n-grams, 16 × 128 | 0.506 | 0.129 | 8.96 |

Both paths check every sampled output against a scalar reference. Q4_K, Q5_K and all IQ formats matched exactly. The other formats allow for floating-point reduction order.

#### IQ dot products on M4 Pro

The following comparison reran the IQ benchmarks against `3079848` on the same machine with the same compiler flags. Run `rake cpu_bench` and then `build/bench-cpu "$model" iq2_xxs`, substituting the other format names as needed. Each result is the median of three launches, with 11 timed passes per launch and the same disjoint expert sets used above. All 3,145,728 output rows matched the scalar calculation on the original GGUF bytes exactly.

| Format | Before GB/s | After GB/s | Before ms/token | After ms/token |
| --- | ---: | ---: | ---: | ---: |
| IQ2_XXS | 7.81 | 8.37 | 13.299 | 12.410 |
| IQ1_S | 8.35 | 8.49 | 9.421 | 9.261 |
| IQ2_XS | 7.31 | 9.11 | 2.654 | 2.129 |
| IQ1_M | 7.55 | 9.36 | 3.890 | 3.136 |

Short diagnostic runs on IQ2_XXS measured 7.93 GB/s for the original kernel. Keeping the magnitude lookup and omitting signs gave 11.78 GB/s. Keeping only the sign lookup gave 11.85 GB/s. Keeping both lookups and replacing SDOT with a reinterpretation of the signed bytes gave 8.68 GB/s. These controls change the computation and instruction schedule. They indicate that retrieving and combining codebook entries is expensive, without assigning additive costs to individual instructions. A full 256 KiB signed table gave 5.95–6.36 GB/s.

The tuned kernels retain 16 SDOT instructions per 256 coefficients. In the optimized ARM64 assembly, IQ2_XS reads four packed indices per 64-bit load in place of individual halfword loads. IQ2_XXS reads the original GGUF groups directly, saving a startup repack. Four independent sums share a vector multiply-add for their scales. This reduces the scale multiply-add count per block from 16 to four on IQ1_M and from eight to two on IQ2_XXS. IQ1_S uses one half of the existing ternary table and corrects the sign of the offset with the activation sums. The packed block sizes and table allocations are unchanged.

Eight-worker replay used the same 45-token prime prompt and 128 greedy decode steps. Two launches per build ran in baseline, tuned, tuned, baseline order. Each launch warmed the row cache once, then ran three overlapping passes and two passes with the routed and shared branches in sequence. The hash of the top-20 IDs and scores matched across launches. The routed projections alone went from 4.671 to 3.957 ms/token (49.50 to 58.43 GB/s). The overlapping expert stage went from 5.180 to 4.578 ms/token (61.39 to 69.47 GB/s). Warm decode including candidate selection went from 69.58 to 71.46 tokens/s.

The warm comparison preceded a final change to startup. Eliminating the IQ2_XXS repack also eliminated a pass over 3.09 GiB of weights. On fresh CLI launches we compared the tuned kernels with and without a one-byte read per weight page after loading. The table reports two runs per build, using the same prompt and 128 generated tokens. Page reclaims are the change in `getrusage(RUSAGE_SELF).ru_minflt` during decode. Peak RSS is the process high-water mark at completion. All six outputs matched byte for byte.

| Build | Startup s | Decode tokens/s | Page reclaims during decode | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| 3079848 | 5.683 / 5.698 | 69.97 / 67.94 | 9,524 / 10,360 | 8,509 / 8,497 |
| Tuned, no page pass | 4.875 / 4.792 | 58.41 / 55.32 | 61,885 / 61,934 | 7,325 / 7,321 |
| Tuned, read each page | 5.242 / 5.265 | 71.53 / 68.52 | 1,305 / 1,221 | 8,660 / 8,660 |

The final implementation reads each page. This moves work to startup and increases residency without allocating another buffer or locking pages. Major page fault counts were unchanged across the decode interval in all six runs. The counters do not distinguish decompression from other causes of page reclaims. Variation across launches is larger than the small difference in mean CLI decode throughput between the original and final builds.

#### CPU selection and shared Q8 inputs on M4 Pro

The router keeps maxima for 16 groups of 16 scores. After each selection it updates only the winning group. The vocabulary scan skips groups of 32 finite scores when their maximum cannot enter the top k. Both scans still favor the earliest index on ties. In the first and last overlapping passes of `diagnostics/bench-cpu-stages "$model" 128`, candidate selection fell from 131 to 16 µs/token.

For the 8,192-column Q8 projections immediately after RMS normalization, the four stream owners now pack their own outputs once. All workers read those blocks after the existing barrier. This adds 8.5 KiB of reusable scratch per session and leaves the packed weights unchanged.

A temporary comparison build switched paths between tokens using the replay loop in `diagnostics/bench-cpu-ffn`. Each path ran twice at each of 256 positions with eight workers and the `rejoin` schedule. All top-20 IDs and scores matched the serial reference byte for byte.

| Path | Decode tokens/s | Median ms/token | Mean expert ms/token |
| --- | ---: | ---: | ---: |
| 08fdbfa | 70.55 | 13.378 | 5.018 |
| Faster router and vocabulary selection | 73.49 | 12.999 | 4.678 |
| Also share packed Q8 inputs | 74.54 | 12.877 | 4.640 |

Fresh CLI launches showed a smaller gain. With the same 45-token prompt, 128 generated tokens and greedy sampling, the baseline measured 74.10 and 74.66 tokens/s. The final build measured 76.05 and 74.73 tokens/s. The launch order was baseline, final, final, baseline. All four outputs matched byte for byte and peak RSS rounded to 8,659 MiB in each run.
