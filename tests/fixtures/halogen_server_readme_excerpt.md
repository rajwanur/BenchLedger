<p align="center">
  <img src="docs/halogen.jpg" alt="halogen — the peon's inference engine" width="760">
</p>

# halogen

> **Qwen3.8-27B has moved to [halogen 0.21.0](https://github.com/peonist-ai/halogen-flash-server)**
> (`ghcr.io/peonist-ai/halogen-flash-server:0.21.0`), the same image that serves Qwen3.8-Flash-Next. It uses a new
> 4-bit checkpoint, `qwen38-27b-ht4.hgn` from
> [peonist-ai/halogen-qwen3.8-27b-ht4](https://huggingface.co/peonist-ai/halogen-qwen3.8-27b-ht4), adds image input and
> LoRA adapters, and decodes about 40% faster than 0.1.4 on the same machines and prefills long prompts a few percent faster. The model id stays
> `halogen-qwen3.8-27b`. This image, 0.1.4, stays published and keeps serving its own checkpoint, unchanged; new work
> happens in halogen-flash-server.

**halogen™ is the fastest way to run Qwen3.8-27B on AMD Strix Halo, at higher
precision than anything that comes close.**

Every kernel is written for this one GPU and this one model family. No
general-purpose runtime, no portability layer, no fallback path — which is why
it can do things a general engine cannot, and why it runs on exactly one piece
of silicon.

On a 32K prompt with a 256-token answer, against the fastest numbers anyone
else has published for this model on this hardware:

| | prefill | decode | **total** |
|---|---|---|---|
| **halogen** (6.32 bpw) | **57.9 s** | 8.1 s | **66.0 s** |
| [KyaniteLabs](https://github.com/KyaniteLabs/qwen38-27b-strix-halo) (Q4_K_XL) | 84.0 s | 8.5 s | 92.5 s |
| [q38rocm](https://github.com/julianmb/q38rocm) (4.26 bpw) | 133.7 s | 7.8 s | 141.5 s |

**2.1× faster than q38rocm and 1.4× faster than KyaniteLabs end-to-end, while
carrying ~1.5× their weight precision.** Prefill is where that is won, and on
any prompt with real context prefill is most of the wall clock.

## Performance

Measured on a Ryzen AI Max+ 395 (Radeon 8060S, 128 GB LPDDR5X), ROCm 7.14.0,
checkpoint `p1w4d-d2` (~6.3 bits/weight effective at decode), 262,144 context.

### Prefill

All three measured over the HTTP endpoint with the bundled `sweep`, so they
are one instrument rather than a mix.

| test | t/s |
|---|---|
| pp512 | 620 |
| pp2048 | 710 |
| pp32768 | **566** |

### Decode

Over the HTTP endpoint, ten prompt shapes, greedy, DFlash2 drafter:

| | mean t/s | range |
|---|---|---|
| **DFlash2** (default) | **31.71** | 20.8 – 44.2 |
| MTP | 26.88 | 19.8 – 34.2 |
| serial (no speculation) | 10.58 | — |

Aggregate throughput at 8 concurrent requests: **48.6 t/s** (4.87×).

## How it compares

Published numbers from other projects running **the same model on the same
silicon**. These are *their* figures on *their* configurations, not a
head-to-head we ran — quantization, KV-cache settings and context differ, so
read this as orientation, not as a controlled benchmark.

| | halogen | [q38rocm](https://github.com/julianmb/q38rocm) | [KyaniteLabs](https://github.com/KyaniteLabs/qwen38-27b-strix-halo) |
|---|---|---|---|
| backend | custom HIP | ROCm/RADV | llama.cpp |
| weights | ~6.3 bpw | 4.26 bpw | UD-Q4_K_XL |
| **prefill @32K** | **566 t/s** | 245 t/s | ~390 t/s |
| decode, speculated | 30.98 mean (20.8–44.2) | 30.56 – 36.04 | prose 11–24, code 29–40 |
| decode, unassisted *(diagnostic)* | 10.58 t/s | **14.02 t/s** | — |

**Where we win:** prefill, by 1.4–2.3×, and end-to-end on any prompt with real
context. That is what the engine was built for.

**Where we lose:** unassisted decode — and that row is a diagnostic, not a
product configuration. Nobody ships serial decode; every project in this table
runs speculation by default. The gap is also not kernel quality: decode is
bandwidth-bound, q38rocm streams ~17 GB/token against our 23.5, and fewer bits
is simply faster. We spend those bits deliberately (see `QUANT.md`) — the only
4-bit tensors in our trunk are ones somebody else calibrated, and the
aggressive technique is fenced to prefill where it never touches token
generation.

**Our batch-1 decode is at the hardware wall.** 10.58 t/s × 23.51 GB/token =
249 GB/s against a measured ceiling of 240 GB/s. There is no kernel win left
