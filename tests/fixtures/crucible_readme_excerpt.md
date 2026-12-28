# Crucible

Crucible is a native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`).

| Model | Pack (bold = measured) | 16K prefill<br>(tok/s) | 1 stream<br>T=0 / sampled (tok/s) | Copy (T=0)<br>(tok/s) | Multi-stream<br>T=0 / sampled (tok/s) |
|---|---|---:|---:|---:|---:|
| **[NemoChonk Nano (Mistral 5 Nano)](docs/models/nemochonk.md)**<br>MTP-5/3 | **`full-k54`** + 4-to-6-bit GDP native prefill (vision)<br>96 to 128 GB · 1M ctx | **3,472** | **91.6 / 84.9** | **135.8** | **205.9 / 191.1**<br>8 streams |
| **[Qwen 4 35B](docs/models/qwen4.md)**<br>MTP-7 | EXL3 **`4.08 HQ`**, `4.5`, `5.05 bpw` (vision)<br>64 to 128 GB · 1M ctx | **4,673** | **126.2 / 117.9** | **365.4** | **513.4 / 467.7**<br>16 streams |
| **[Qwen 3.8 Flash Next](docs/models/flash-next.md)**<br>MTP-7 | EXL3 `3.05`, **`4.05`**, `4.18 bpw` (vision)<br>96 to 128 GB · 262K native (`524K` YaRN, no `--state-dir`) | **2,367** | **81.2 / 77.7** | **196.6** | **177.3 / 170.7**<br>8 streams |
| **[GLM 5.3 Flash](docs/models/glm5.md)**<br>MTP-3 | EXL3 `2.60` (default `glm5`), **`91 GB`** (`2.32 bpw`, `glm5-91g`, vision)<br>128 GB · 1M ctx | **762** | **30.7 / 29.9** | **63.6** | **48.7 / 47.4**<br>4 streams |
| **[DeepSeek V4.1 Flash](docs/models/deepseek.md)**<br>DSpark 5 | EXL3 `1.68`, **`1.60`**, `1.55 bpw` (vision)<br>128 GB + 189 GiB NVMe · 1M ctx | **1,136** | **36.3 / 27.7** | **59.3** | **84.0 / 72.7**<br>8 streams |
| **[Inkling-2-Mini](docs/models/inkling2.md)**<br>DFlash2 · `v0.44.28` | EXL3 **`4.09 SAGE`**, `5.10 bpw`<br>64 to 128 GB · 1M ctx | **1,025** | **92.1 / 87.6** | **122.6**<br>`--dflash`, `v0.46.7` | **190.7 / 156.4**<br>8 streams |
| **[Muse-Glimmer-1.5-30B](docs/models/muse-glimmer.md)**<br>DFlash2 · `v0.56.0` | EXL3 **`4.0 SC`** (`--vision`)<br>64 to 128 GB · 1M ctx | **586** | **41.8** (`T=0`)<br>linear (`45.4` tree, `T=1`) | - | **93.9** (`T=0`)<br>4 streams |
| **[Hy4.1-flash](docs/models/hy4flash.md)**<br>DFly2-LC · `v0.62.0` | EXL3 **`4.10`**, `4.07 bpw` (vision)<br>128 GB + 31 GiB NVMe · 1M ctx | **741**<br>`v0.60.0` | **47.6** (`T=0`)<br>`55.1` BF16 draft | - | **67.2** (`T=0`)<br>4 streams |

<sub>Radeon 8060S, ROCm 10.2, performance profile. Top five rows: v0.58.2 sweep (Dec 25, 2026); Copy uses `--lookup 7`.</sub>

## Install and serve

Install the prebuilt release into `~/crucible` (SHA-256 checked, binaries only):

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

List fitting models, serve one, or update in `~/crucible` (setup adds NemoChonk `full-k54`):

```sh
./crucible models
./crucible serve nemochonk   # stock trunk; setup adds full-k54 (64 GB: qwen4)
./crucible update
```

Build from source on system ROCm 10.2:

