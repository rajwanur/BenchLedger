<p align="center">
  <img src="docs/halogen.jpg" alt="halogen-flash" width="760">
</p>

# halogen-flash-server

**halogen™ is the fastest way to run Qwen3.8-Flash-Next on AMD Strix Halo,
and it is built for agents: deep into a long session, each turn starts
answering in about 1.2 seconds.**

Every kernel is written for this one GPU and this one model family. No
general-purpose runtime, no portability layer, no fallback path. That is why it
can do things a general engine cannot, and why it runs on exactly one piece of
silicon.

| 0.20.7, the default configuration | halogen-flash |
|---|---|
| decode | **100 tok/s** writing code · **70** prose |
| prefill: 8,192 / 32,768 / 131,072-token prompt | **1,983 / 1,876 / 1,796 tok/s** |
| an agent turn, 30,000 to 96,000 tokens of context | **2.1 s** (first token in **1.2 s**) |
| the first turn of a 34,000-token agent prompt, cold | **19 s** |
| decode: editing code / an agent's tool call / six other languages | **121 / 88 / 67 tok/s** |

**What each row is.** The agent turns are three sessions of a coding agent
fixing a bug in a Python repository: each turn sends the whole conversation
back with the model's last tool call and a tool result of 800 to 3,000
tokens appended, and the time runs from the request to the last byte of the
answer, on the client's clock (the median over the three sessions, about 85
tokens of answer each). Decode is measured on the kind of text each row names.
Prefill is the image's own `sweep`, on a
