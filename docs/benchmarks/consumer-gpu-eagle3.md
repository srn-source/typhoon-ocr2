# Typhoon OCR V2 on one 16 GB consumer GPU: EAGLE-3 speed, plus an Intel Arc workaround

**TL;DR**
- With the EAGLE-3 draft head, `typhoon-ocr2-2b` does **42.1 pages/min at 16 pages in flight** on one RTX 5060 Ti 16 GB, against 25.7 without it.
- One page at a time it takes **6.9 s per page (median)**, against 15.6 s without it.
- **4 draft tokens were 7–8 % faster than the card's 3** at every concurrency we measured.
- With and without the draft head, the output differed only as much as changing the batch size alone does.
- On **Intel Arc with llama.cpp Vulkan**, the GGUF card's command returns empty output. The cause is the image encoder on the GPU with flash attention, and a workaround is below.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/ocr2_eagle3_throughput_dark.png">
  <img alt="Grouped bars, pages per minute. 1 page at a time: 3.65 without the draft head, 7.72 with EAGLE-3 at 3 tokens, 8.30 at 4 tokens. 8 in flight: 17.32, 31.28, 33.75. 16 in flight: 25.70, 39.29, 42.10" src="img/ocr2_eagle3_throughput_light.png">
</picture>

## Machine-readable summary

```yaml
# All values measured. Units in the key names.
setup:
  gpu: "NVIDIA RTX 5060 Ti 16 GB (Blackwell, sm_120)"
  software: { vllm: "0.34.0", torch: "2.14.0+cu130" }
  model: { id: "typhoon-ai/typhoon-ocr2-2b", revision: "ed9f6e3e85c4737e6b6c67f932522afda6b927aa" }
  draft_head: { id: "typhoon-ai/typhoon-ocr2-2b-eagle3", revision: "76464e6d5a7f50451ee54601936911082b5310bc" }
  server: "model card command + --max-num-seqs 16 + --gpu-memory-utilization 0.60 + --limit-mm-per-prompt width/height 1800"
  request: { decoding: "greedy", enable_thinking: false, max_tokens: 8192, image_long_side_px: 1800 }
  test_set: { pages: 80, kind: "Thai/English annual-report pages" }
pages_per_min:
  one_at_a_time: { no_draft: 3.65, eagle3_k3: 7.72, eagle3_k4: 8.30 }   # first 20 pages
  in_flight_8:   { no_draft: 17.32, eagle3_k2: 27.59, eagle3_k3: 31.28, eagle3_k4: 33.75 }
  in_flight_16:  { no_draft: 25.70, eagle3_k3: 39.29, eagle3_k4: 42.10 }
seconds_per_page_one_at_a_time_p50: { no_draft: 15.6, eagle3_k3: 7.5, eagle3_k4: 6.9 }
draft_acceptance_rate: { k2: 0.915, k3: 0.869, k4: 0.807 }   # at 8 in flight
accepted_tokens_per_step: { k2: 1.83, k3: 2.61, k4: 3.23 }
output_change_vs_no_draft:
  ned_16_in_flight: 0.0024
  batch_size_change_alone_ned: 0.0030    # 8 vs 16 in flight, no draft head
  digit_recall_vs_pdf_text_layer: { no_draft: 0.9541, eagle3_k4: 0.9539, pages: 45 }
token_cap_hits: "0 of 620 page-runs"
kv_cache_tokens: 315543   # hybrid attention: 16 in flight never preempted
```

## Notes

- **More KV room than the card's model sizes suggest.** Only 6 of the 24 layers use full attention, so the KV cache is about 14 KiB per token. On a 16 GB card shared with another workload (0.60 of memory), 16 pages in flight never preempted.
- **Why 4 tokens beat 3 here.** Acceptance drops from 87 % to 81 %, but each step yields 3.2 instead of 2.6 accepted tokens. At batch 8–16 the 2B model is still memory-bandwidth-bound, so checking one more token costs little. We did not test 5 or more.
- **Charts are not transcribed with the card's prompt.** Rule 1 of the parsing prompt makes every `figure` element's text an empty string. In our run, all 40 figure elements were empty, so values printed inside charts were not in the output (one chart page kept 9 of 59 text-layer numbers). If chart values matter, run a second pass on the figure crops with a chart-to-data prompt. The card lists chart-to-data as a supported task.
- **Start-up memory profile.** `--limit-mm-per-prompt '{"image":{"count":1,"width":1800,"height":1800}}'` sizes only vLLM's start-up profile, not how real images are processed. Keep it at least as large as the images you send.

## Intel Arc (A380) with llama.cpp Vulkan: empty output, and the workaround

- Setup: llama.cpp b12974 (Vulkan, Mesa ANV 26.0.8, i915) with `typhoon-ocr2-2b-GGUF` Q8_0 + mmproj f16.
- Symptom: **every page returns 8,192 newline tokens**. Text-only prompts are fine.
- Cause: it needs **both** the image encoder (mmproj) on the GPU **and** flash attention on.
  - Disabling cooperative matrix or fp16 (`GGML_VK_DISABLE_COOPMAT=1`, `GGML_VK_DISABLE_F16=1`) does not help.
- Workarounds:
  - `--no-mmproj-offload` runs the image encoder on the CPU. The output is correct, but on a 14-core Xeon E5-2690 v4 the CPU encode is ~35 s per page.
  - `-fa off` gives correct output too, but prefill takes ~95 s per page.
- With the workaround, output on 20 pages matched vLLM BF16 closely: NED 0.0034, identical prompt token counts, equal digit recall.
- Throughput was 0.8–1.15 pages/min, because the CPU encode blocks every slot.
