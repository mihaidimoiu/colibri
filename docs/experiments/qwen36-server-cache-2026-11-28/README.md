# A larger expert cache in a server that stays up: 31% faster (qwen36, Metal, M1 Max)

The two records before this one measured one process a run:
[a larger cache was slower](../qwen36-graph-cache-32g-2026-11-28/README.md), then, with
[the slots cut from heaps](../qwen36-slot-heap-2026-11-28/README.md), faster over a
long answer. Both left the case a cache is for: a server that answers one request
after another. This record measures it, and looks again at what the second record
called the first-use cost.

## The server

One `coli serve --auto-tier` a run on the Metal graph, as `coli setup` starts it, and
36 different chat requests through `POST /v1/chat/completions` one after another
([client.py](client.py)): 12 topics in each of 3 forms, a 23-token prompt, 128 tokens
an answer, temperature 0, no prompt sent twice. One variable,
`QWEN_EXPERT_CACHE_BYTES` (unset, 2 GiB on this machine, against 8 GiB). A MacBook Pro
M1 Max with 32 GB, Qwen3.6-35B-A3B as `coli setup` leaves it, commit e92cc623. One
warm-up server, then baseline trial trial baseline baseline trial, the shards read
and 45 s of rest before each ([driver.sh](driver.sh)). The number is the answers'
tokens over the requests' wall time at the client, prompt and HTTP included.

| | default (2 GiB, 1,213 slots) | 8 GiB (4,854 slots) | change |
|---|---|---|---|
| all 36 requests, median of 3 servers | 21.32 tok/s (20.96–21.84) | 27.88 tok/s (27.60–28.32) | +30.7% |
| the first request | 6.51–6.61 s | 5.86–6.34 s | |
| requests 2 to 12, median | 5.76–5.96 s | 4.45–4.53 s | |
| requests 13 to 36, median | 5.87–6.16 s | 4.42–4.62 s | |
| the engine's resident memory at the end | 3.7–5.4 GB | 8.8–10.0 GB | |

The ranges do not overlap, the 36 answers are the same in all seven servers, and no
server added swap. Outcome: improvement ([manifest.json](manifest.json); every
request in [requests.json](requests.json), raw logs in `baseline.txt` and
`trial.txt`). The larger cache is ahead from the first request and by the second it
is where it stays: there is no stretch at the start where it loses.

## The first-use cost, looked at again

The record before this one said that memory the GPU reads for the first time costs
once, and that a short answer on a large cache that is not full yet is slower. The
first half was wrong, and the second is true only of the machine's state in those
runs.

A program that makes heaps as the engine does and reads each slot through a batch of
its own gives 0.046 ms of kernel time for a slot's first read against 0.019 for its
second: 0.13 s over the 4,854 slots of an 8 GiB cache, not the seconds seen in the
engine. Writing every page of the cache at the start, before the first batch, was
then tried in the engine (0.7 s for 8 GiB) and dropped: with the machine in the same
state it was no faster.

| 8 GiB, 256 tokens, single runs | pages written at the start | left to first use |
|---|---|---|
| shards read before the run, twice | 16.75, 17.33 tok/s | 18.48, 17.99 tok/s |
| one run after another, memory free | 18.66 tok/s | 18.66, 18.61 tok/s |

What decides it is the memory the system has free when the run starts (pages left to
first use, 256 tokens, one run after another):

| run | free before it | decode |
|---|---|---|
| default cache | 11.8 GB | 18.78 tok/s |
| 8 GiB, after a default run | 6.0 GB | 17.68 tok/s |
| 8 GiB, after an 8 GiB run | 12.2 GB | 18.78 tok/s |
| default cache | 12.1 GB | 18.73 tok/s |
| 8 GiB, after a default run | 6.0 GB | 16.68 tok/s |

With less free memory than the cache takes, the system finds the rest while the
cache fills and the run is 6 to 11% slower; with the memory free, 8 GiB decodes
these 256 tokens as fast as the default from the start. These are single runs, with
no manifest. A sixth run of that series is left out: the machine went to sleep
during it. The runs of the two records before this one read the 22 GB of shards
before every run, which leaves almost no memory free, so they measured that state:
the 15.1 tok/s of the second record's single short run is one of them.

So after the heaps there is no cost of the engine's own left in a cache that fills,
that these runs can find. The time to the first token of a long prompt is still
longer with the larger cache (3.4 to 4.4 s against 1.9 to 2.4 s for the 476-token
prompt of those records): the prompt keeps more experts. With the 23-token prompts
of a chat, above, it is not.

## What it means

On this machine a server gains 31% from `QWEN_EXPERT_CACHE_BYTES=8589934592`, a long
answer in a process of its own 19%, and a short one loses nothing when the memory is
free. The cost is memory: 9 to 10 GB resident against 4 to 5, and 18 GiB pushed this
machine into swap. The default was a sixteenth of the RAM on every machine when
these runs were made, which is what an 8 GB Mac needs. After this record the
default became a quarter of the RAM on a Mac with 32 GB or more, 8 GiB on this one,
the trial arm above; between 8 and 32 GB nothing is measured and the sixteenth
stays. `QWEN_EXPERT_CACHE_BYTES=2147483648` gives the baseline arm again.

Not measured: several conversations at once (the Metal graph runs one), a cold file
cache, another machine or model, mains power (the machine was on battery, kept
awake).
