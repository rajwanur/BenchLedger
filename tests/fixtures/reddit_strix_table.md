# My Strix Halo models, settings & speeds (1TB Samsung 9100 Pro NVMe)

Tested on AMD Ryzen AI Max+ 395 Strix Halo 128GB.

| Model | Engine | OS / Backend | Quant | PP | TG | Memory Mode | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Muse-Glimmer-30B | Gufo | Linux ROCm | Q4_K_M | 1250 | 70 | full unified ram | DFlash 2 enabled |
| Muse-Glimmer-30B | llama.cpp | Windows Vulkan | Q4_K_M | 840 | 17 | full unified ram | vanilla baseline |
| Muse-Glimmer-30B | Crucible | Linux ROCm | IQ4_XS | 1100 | 19 | full unified ram | no spec decoding |
| Giant-250B | Strata | Linux ROCm | Q4_K_M | 180 | 8.5 | SSD streaming | Samsung 9100 Pro 1TB NVMe |
