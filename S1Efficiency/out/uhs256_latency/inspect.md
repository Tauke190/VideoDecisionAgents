# UHS: 2 questions

Each level: probability sparkline over its cells (▁ low … █ high), `^` = the next region (smallest stretch holding the --mass share of the probability). Regions are VideoJev predictions, not ground truth.


---

## 1. `lvbench/130`: `q01CUy_gwdU.mp4` (54:56)

**Q:** What does the woman do after she sees a rolling stone on the ground  
**GT:** C She throws her shoe away  
**Prediction:** None  
**Clue:** [[1416.0, 1449.0]]  
**Qwen window:** 4:47–6:05 (0 frames)

| level | span | frames | cell | region | confidence | peak p |
|---|---|---|---|---|---|---|
| 0 | 0:00–54:56 | 256 | 25.8 s | 2:02–36:22 | 0.80 | 0.37 |
| 1 | 2:02–36:22 | 128 | 32.2 s | 2:59–23:54 | 0.80 | 0.25 |
| 2 | 2:59–23:54 | 64 | 39.2 s | 4:47–6:05 | 0.86 | 0.56 |

```
L0 ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▃▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
L1 ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▂▃▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
L2 ▁▁▁▅▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
      ^^
```

---

## 2. `lvbench/1233`: `aJI8XTa_DII.mp4` (52:47)

**Q:** What did the man use to cover the sculpture's face?  
**GT:** B Flag of the United States of America  
**Prediction:** None  
**Clue:** [[747.0, 753.0]]  
**Qwen window:** 12:15–12:45 (0 frames)

| level | span | frames | cell | region | confidence | peak p |
|---|---|---|---|---|---|---|
| 0 | 0:00–52:47 | 256 | 24.7 s | 3:12–20:06 | 0.81 | 0.18 |
| 1 | 3:12–20:06 | 128 | 15.9 s | 12:23–12:54 | 0.99 | 0.97 |
| 2 | 12:23–12:54 | 64 | 1.0 s | 12:28–12:32 | 0.85 | 0.98 |

```
L0 ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
L1 ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▅█▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
                                      ^^
L2 ▁▁▁▁▁▅███▇▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁
         ^^^^
```
