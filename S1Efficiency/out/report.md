# System 1 efficiency on LVBench question 1233 (53-min video, 1 × RTX A5000)

| metric | UHS-256 (VideoJev-4B, 256→128→64) | LoopSeek (OneJev-4B + 3 LoRA roles) |
|---|---|---|
| frames decoded + encoded by the ViT | 448 | 323 |
| ViT patches per frame | 780 | 256 |
| visual tokens produced | 87,360 | 20,672 |
| LM forward calls | 3 | 52 |
| LM tokens processed (sum over calls) | 92,002 | 71,696 |
| longest LM call (tokens) | 52,676 | 7,753 |
| search steps | 3 zoom levels (1 LM forward each) | 19 decisions (7 verifier, 6 controller, 4 localize, 2 frame) |
| TFLOPs: ViT | 270.5 | 53.4 |
| TFLOPs: LM | 894.7 | 575.0 |
| TFLOPs: other (heads, LoRA folding) | 0.0 | 2.1 |
|   of which LM linear layers | 643.7 | 511.8 |
|   of which LM full attention (8 layers) | 238.2 | 53.3 |
|   of which LM Gated DeltaNet cores (24 layers, est.) | 12.7 | 9.9 |
| **TFLOPs: System 1 total** | **1,165** | **630** |
| TFLOPs per explored frame | 2.60 | 1.95 |
| GPU s: ViT encode | 6.0 | 2.1 |
| GPU s: LM (UHS: forwards; LoopSeek: all policy decisions) | 14.1 | 13.8 |
| **System 1 compute s (ViT + LM)** | **20.1** | **15.9** |
| CPU s: frame decoding (+ LoopSeek env bookkeeping) | 38.0 | 3.0 |
| peak GPU memory, System 1 GPU (GB) | 15.8 | 18.3 |
| frames handed to System 2 | 32 | 32 |

## UHS levels

| level | span (s) | frames | one frame every | visual tokens | ViT s | LM s | final region |
|---|---|---|---|---|---|---|---|
| 0 | 0–3167 | 256 | 12.4 s | 49,920 | 3.46 | 8.77 | 192–1206 |
| 1 | 192–1206 | 128 | 7.9 s | 24,960 | 1.72 | 3.66 | 743–774 |
| 2 | 743–774 | 64 | 0.5 s | 12,480 | 0.86 | 1.64 | 748–752 |

## LoopSeek search

windows: 0–792 → 594–792 → 742–792 → 742–755
evidence frames: 748–752 s (8 frames)
actions: OVERVIEW_CHECK · REFINE_LOCAL · WHERE_CHECK · REFINE_LOCAL · WHERE_CHECK · REFINE_LOCAL · WHERE_CHECK · REFINE_LOCAL · WHERE_CHECK · INSPECT_FRAMES · TENTATIVE_CHECK · WHERE_CHECK · INSPECT_FRAMES · TENTATIVE_CHECK · WHERE_CHECK
