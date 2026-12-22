# The model, training and scoring: a guide to the code

This guide explains every file in `src/models/` and `src/train/`. It covers what each file receives, what it
returns, how it works, and why it was built that way. Read it next to the code. The numbers in it ("about 9,900 hosts")
are averages over the 888 hourly window files (`reports/prep/windows_index_summary.csv`).

## 1. The idea in five sentences

1. Every hour of the network becomes a graph: computers are nodes, and "A logged into B" is a directed edge A→B.
2. For each computer, four encoders summarise one hour of its activity (logins, programs, network traffic, DNS lookups)
   into four vectors of 128 numbers. A fusion layer merges them into one vector per computer per hour.
3. A GRU reads the last 24 hours of these vectors in order, giving each computer a "memory" vector of its recent behaviour.
4. An edge scorer takes the memory vectors of A and B and predicts how likely the connection A→B is in the next hour.
5. The model is trained only to predict **normal** connections. A real connection it did not expect gets a high
   anomaly score (`-logit`), and those are the candidates for lateral movement.

```
 for each of the 24 context hours t-24 ... t-1:
   auth graph  ─► AuthGNN ───────────┐
   proc seqs   ─► ProcessTransformer ┤
   flow bins   ─► FlowCNN ───────────┼─► MultiSourceFusion ─► one vector per host and hour
   dns seqs    ─► DNSGRU ────────────┘
                                                  │ (aligned to one list of hosts: comp_union)
                                                  ▼
                                   TemporalGRU over the 24 hours ─► one memory vector per host
                                                  ▼
                          EdgeScorer(memory[A], memory[B]) ─► logit "A→B exists at hour t"
                                                  ▼
                                     anomaly score = -logit
```

Size: 942,851 trainable parameters. Process encoder 403k, DNS 164k, temporal GRU 99k, auth 94k, fusion 83k,
flows 51k, edge scorer 49k.

## 2. What the model receives: one sample

`TemporalEdgeDataset[i]` (in `src/data/dataset.py`) builds one sample for **target hour t**:

| key | content |
|---|---|
| `context` | list of 24 `HourData`, hours t-24 … t-1 (all four sources, normalised features) |
| `context_union_idx` | for each context hour: where each of its hosts sits in `comp_union` |
| `comp_union` | sorted global ids of every computer in the context hours or in the target edges |
| `target.src_union`, `target.dst_union` | candidate edges of hour t, as positions in `comp_union` |
| `target.label` | train mode only: 1 = real edge at hour t, 0 = sampled non-edge (**not** red-team labels) |

What the model never sees: any feature of hour t. Only hour t's edge list is read, to know which pairs to score.
That's the causality rule.

**Why `comp_union`?** Each hour has its own list of hosts (about 9,900, never the same set twice). To follow a
computer over 24 hours, every hour's host vectors have to be put at the same positions. `comp_union` is that common
list, and `host_alignment.py` moves each hour's vectors into it.

One `HourData` contains, per hour on average:

| field | shape (average hour) | meaning |
|---|---|---|
| `node_x` | [9,900, 26] | per-host auth features (self-loop logins, counts) |
| `edge_index`, `edge_attr` | [2, 44,600], [44,600, 28] | auth edges and their 28 features |
| `proc_tokens` (+ `start_end`, `user_cat`, `pad_mask`) | [5,700, 129] | one program sequence per host, CLS + up to 128 events |
| `proc_scalars` | [5,700, 5] | counts per host (events, unique programs, unknown, users, truncated) |
| `dns_tokens`, `dns_pad_mask` | [2,900, 33] | one DNS-lookup sequence per host, CLS + up to 32 lookups |
| `flow_x` | [2,300, 60, 27] | per host: 60 one-minute bins × 27 traffic features |
| `host_masks` | [9,900, 4] | does the host have auth / proc / flows / dns this hour? |

`proc_host_idx`, `dns_host_idx` and `flow_host_idx` say which host each sequence or record belongs to.

## 3. The encoders (`src/models/`)

All four encoders end the same way. They output **one 128-vector per host of the hour** (zeros for hosts without
that source), plus a `present` mask. This common shape is what lets the fusion layer combine them.

### 3.1 `auth_gnn.py`: `AuthGNN` (graph neural network on logins)

- **In:** `node_x [n, 26]`, `edge_index [2, E]`, `edge_attr [E, 28]`. **Out:** `[n, 128]`.
- **How:**
  1. `node_encoder` (Linear → ReLU → Linear) lifts the 26 node features to 128 numbers.
  2. Two `GINEConv` layers. Each node i receives, from each edge j→i, the message `ReLU(h_j + W·e_ji)`. That is the
     neighbour's vector plus a projection of the edge features, so *how* the login happened (Kerberos/NTLM, failures,
     number of users) shapes the message. The sum of messages plus `(1+ε)·h_i` goes through an MLP. ε is learned.
  3. After each layer: residual connection `h + dropout(ReLU(messages))`, then `LayerNorm`. The residual keeps the
     node's own information, and LayerNorm keeps the scale stable.
- **Why GINE:** GIN is as expressive as a message-passing GNN can be (it can tell apart neighbourhoods that simpler
  mean-based GNNs confuse), and the "E" version uses edge features. Our edges carry most of the auth information.
- **Two layers** = each host sees computers up to 2 hops away, for example A→B→C.
- **Know this:** messages follow the edge direction (source → destination). A host's embedding therefore summarises
  who logged **into** it; the hosts it logged into only reach it if they also log back. See improvements.

### 3.2 `process_transformer.py`: `ProcessTransformer` (program sequences)

- **In:** per sequence: `proc_tokens`, `proc_start_end`, `proc_user_cat` `[n_p, 129]`, `proc_pad_mask` (True = padding),
  `proc_scalars [n_p, 5]`, `proc_host_idx`. **Out:** `[n_hosts, 128]` + `present`.
- **How:**
  1. Each position's input = token embedding (which program, 805-word vocabulary) + start/end embedding + user-category
     embedding + position embedding. Adding embeddings is the standard Transformer way to combine several inputs.
  2. 2 Transformer encoder layers (4 attention heads, feed-forward 256, GELU). Self-attention lets every event look at
     every other event of the hour, so order and combinations of programs matter, not just counts. Padding positions
     are ignored through `src_key_padding_mask`.
  3. The output at position 0 (the **CLS** token, the same trick as BERT) summarises the whole sequence. The projected
     scalars are added and LayerNorm applied.
  4. Sequences are averaged per host with `index_add` (sum) ÷ `counts`. Today there is exactly one sequence per host,
     so this is a copy, but it stays correct if that changes.
- **Memory tricks:** sequences go through in chunks of 128 (`chunk_size`). During training, **gradient checkpointing**
  (`src/models/checkpointing.py`) throws away the attention activations and recomputes them in the backward pass. That
  trades some extra compute for much less memory: 5,700 sequences × 129 positions × 24 hours would not fit otherwise.
  `MultiSourceModel` does the same for each whole context hour. The helper also replays the dropout masks on Apple GPUs,
  which PyTorch's own function does not do (the gradients would be silently wrong).
- **Speed trick:** sequences are grouped by length and each chunk drops its trailing padding (real sequences average about
  29 of 129 positions). The result is the same; on an Apple M5 Pro this encoder trains about 5 times faster.

### 3.3 `flow_cnn.py`: `FlowCNN` (network traffic per minute)

- **In:** `flow_x [n_f, 60, 27]` (float16 to save memory, converted to float32 inside), `flow_scalars [n_f, 3]`,
  `flow_host_idx`. **Out:** `[n_hosts, 128]` + `present`.
- **How:** transpose to `[n_f, 27 channels, 60 minutes]`, then Conv1d (kernel 5: patterns over 5 minutes) → GELU →
  dropout → Conv1d (kernel 3) → GELU → average over the 60 minutes. The projected scalars are added, LayerNorm is
  applied, then everything is averaged per host.
- **Why a 1-D CNN:** traffic is a time series with local shapes (a burst, a scan over a few minutes). Convolutions find
  such shapes wherever they occur in the hour, with few parameters (51k).
- The architecture sketch said "1D-CNN/GRU", but the code is a pure CNN.

### 3.4 `dns_gru.py`: `DNSGRU` (DNS lookup sequences)

- **In:** `dns_tokens [n_d, 33]`, `dns_pad_mask`, `dns_scalars [n_d, 3]`, `dns_host_idx`. **Out:** `[n_hosts, 128]` + `present`.
- **How:** token embedding (561-word vocabulary of looked-up computers) → **bidirectional** GRU with 64 units per
  direction (64 + 64 = 128). `pack_padded_sequence` makes the GRU skip padding exactly. Then a mean over the real
  positions, plus the projected scalars, LayerNorm, and a mean per host.
- **Why a GRU and not a Transformer:** DNS sequences are short (≤ 32) and there are fewer of them. A GRU is cheaper
  and enough here.

### 3.5 `host_alignment.py`: `align_host_embeddings`

Builds a zero matrix `[len(comp_union), 128]` and copies each host's vector to its union position (`index_copy`). It
also returns `present`, True where the host exists in that hour. It checks for out-of-range or duplicate indices,
because a silent misalignment would mix up computers.

### 3.6 `fusion.py`: `MultiSourceFusion`

- **In:** `[n, 4, 128]` (auth, proc, flows, dns) + mask `[n, 4]`. **Out:** `[n, 128]`.
- **How:** zero out missing sources, flatten to 512 numbers, append the 4 mask bits (so the model knows *zero because
  missing* from *real zero*), then MLP 516 → 128 → 128. A host with no source at all stays zero.
- **Why masks matter:** flows disappear after day 29 and have gaps. Without the mask bits, "no flow data" would look
  like "silent host".

### 3.7 `temporal_gru.py`: `TemporalGRU`

- **In:** `x [24, n_union, 128]` (one fused vector per host per hour), `present [24, n_union]`. **Out:** `[n_union, 128]`
  memory + `ever_present`.
- **How:** a `GRUCell` steps through the 24 hours. At each hour, hosts that are present update their state, and absent
  hosts **keep** their previous state (`torch.where(active, candidate, state)`). Without that, an absent host would be
  updated with a zero input as if it were silent. A host never seen keeps the zero initial state.
- **Why a GRU:** it learns what to remember (gates). Here that means a host's normal daily rhythm over the last day.

### 3.8 `edge_scorer.py`: `EdgeScorer`

- **In:** `src [m, 128]`, `dst [m, 128]` (memory vectors of the two endpoints). **Out:** `[m]` logits.
- **How:** MLP on `[src, dst, src ⊙ dst]` (384 numbers) → 128 → 1. The element-wise product `src ⊙ dst` is a cheap
  similarity signal. Because `src` and `dst` sit in different slots, A→B and B→A get different scores, as they should.
- **Pair history (off by default):** `--set model.edge_scorer.pair_dim=3` adds three numbers about the pair: never seen, how
  often, how long ago. `PairHistory` in `src/data/dataset.py` counts only hours before the target hour.

### 3.9 `multi_source_model.py`: `MultiSourceModel` (everything wired)

- `encode_hour(hour)`: steps 1–5 for one context hour, in that hour's own host order. It runs the four encoders, checks
  that each encoder's `present` mask equals the dataset's `host_masks` (a mismatch means data and model disagree, and
  it stops with an error rather than learning garbage), then fuses.
- `forward(sample, hour_cache=None)`: for each context hour, `encode_hour`, then align to `comp_union`. Stack the 24
  hours, run the temporal GRU, look up the memory vectors of each candidate edge's endpoints, and score.
- **`hour_cache` (inference only):** target hours t and t+1 share 23 of their 24 context hours. When scoring hours in
  order, each hour is encoded once and reused, which is about 24× less encoder work. It is refused while gradients are
  on, because cached tensors would keep the whole computation graph alive and leak memory. It's safe because fusion
  works host by host, so "fuse then align" equals "align then fuse". `tests/test_multi_source_model.py` checks that the
  scores are identical with and without the cache.

## 4. Training (`src/train/train.py`)

**Task (self-supervised link prediction).** For target hour t: positives = the real edges of hour t (up to 4,096 sampled,
`max_target_positives`), negatives = 10 per positive. Of those, 5 are *uniform* (same source, random destination) and
5 are *historical* (edges that existed in an earlier hour but not at t). Loss = binary cross-entropy on the logits.

- **Why historical negatives:** with only random negatives the model learns the shortcut "known edge = real, unknown =
  fake". Historical negatives force it to also predict *when* a known edge is active.
- **Why no red-team labels:** they are rare (200 positives in 5.4M edges on T1), and the project rule is that they are
  only for evaluation. The model learns normal behaviour, and an attack shows up as "unexpected".

**Loop (one step = one target hour):** move the sample to the GPU → forward → loss → `zero_grad` → `backward` →
clip the gradient norm to 1.0 (GRUs and attention can produce rare huge gradients) → `AdamW` step (lr 1e-3, weight
decay 1e-4). Training hours are 24–191: hours 0–23 are only context, because the history counters start empty on day 0.
Each epoch draws new negatives (`set_epoch`), deterministic from `(seed, epoch, hour)`.

**Validation (after each epoch):** the same task on hours 192–239 with **fixed** negatives (epoch 0), so epochs are
comparable. It reports loss, average precision and ROC-AUC (`src/train/link_metrics.py`, checked against scikit-learn
in the tests). `best.pt` is the epoch with the best validation AP. Training stops after 3 epochs without improvement.

**Files written** (`checkpoints/multi_source/`): `best.pt`, `last.pt` (weights, optimizer, epoch, history, both
configs, **split hash**), `history.json`, `train.log`. `--resume` continues from `last.pt`.

**Settings:** `configs/train.yaml` (each line commented). Sizes: `configs/model.yaml`. `tests/test_train.py` fails if a
size there stops matching the data (features.yaml minus the dropped constant features).

## 5. Scoring (`src/train/score.py`)

Loads `best.pt` (refused if trained under another `splits.yaml`). Then, for every hour of validation, test and quiet
(192–887) in order, it builds the sample in score mode (every edge of the hour, in the window file's order), computes
the logits with the hour cache, and saves `-logit` as float32 to `data/scores/multi_source/hour_HHHH.npy`. It checks
there is exactly one score per edge, and writes `meta.json` last, which marks the method as complete for `evaluate.py`.

**Why `-logit`:** the logit is "how normal is this edge". Evaluation wants "higher = more suspicious", so the sign is
flipped. Any decreasing function would give the same ranking, and PR-AUC only depends on the ranking.

`python src/eval/evaluate.py --methods ... multi_source` then compares the model with the five baselines on T1/T2. The
target to beat is PR-AUC 0.0018 (causal_rarity, T1, edge-hour).

## 6. Safety nets you can point to

| risk | protection |
|---|---|
| using the attack labels in training | `tests/test_no_label_leakage.py` scans `src/train` and `src/models` (it even rejects the text "import src.eval") |
| looking at the future | the dataset only reads hour t's edge list; context hours are < t (asserted) |
| train/test statistics mixing | split hash stored in every artifact **and** checkpoint; mismatch → `LeakageError` |
| model and data sizes drifting apart | `test_model_config_matches_the_data_contract` |
| encoders and masks disagreeing | `RuntimeError("Source presence mismatch")` in `encode_hour` |
| scores misaligned with edges | count check in `score.py`; same order as the baselines |
| cache changing results | `test_hour_cache_gives_identical_scores` |

## 7. Questions you may be asked

- **Why not train on the attack labels?** There are only 749 red-team events (50 in the training week, the rest in
  validation and test); a supervised model would overfit and could not be evaluated honestly. Self-supervision uses the millions of normal
  edges instead.
- **Why one hour per step (batch size 1)?** Each hour is already a large batch: about 45k target pairs and 24 hours of
  context. Different hours also have different host sets, so they can't be stacked.
- **Why 24 hours of context?** One full daily cycle; the audit shows a strong hour-of-day pattern.
- **What happens to a computer seen for the first time?** It has no history: zero memory vector. All such edges get
  similar scores, which is a known limitation.
- **Why AP and not accuracy for validation?** About 9% of the validation pairs are positive (1 real edge per 10
  negatives). Accuracy would reward always answering "no"; AP measures the ranking.
- **How is this different from causal_rarity?** The rarity baseline only counts how often A→B happened before. The
  model also uses what A and B did (programs, traffic, DNS, who else they talked to) and when.

## 8. Known limitations and next steps

Model:
1. **One-directional GNN.** A host only hears from computers that logged *into* it. For lateral movement the
   *source* (the attacker's machine) matters most. Fix: also pass messages along reversed edges with a direction flag
   in the edge features, or run a second `GINEConv` on the reversed graph and add the two.
2. **Time of day is unused.** `HourData.time_idx` (hour of day, day of week, low-volume day) is loaded but not given to
   the model. An embedding of the target hour fed to the edge scorer would tell it "3 a.m. is quiet".
3. **Cold-start hosts.** Computers absent from all 24 context hours get the same zero vector, so all their edges score
   alike. Option: a learned "unknown host" vector, or give the edge scorer the edge's historical count as an extra input.
4. **No edge-level history in the default scorer.** causal_rarity is a strong signal; the model has to rediscover it. The
   `pair_history` run (`edge_scorer.pair_dim: 3`) adds it and scores higher on T1 and T2, see `docs/report.md`, section 7.

Training:
5. **Speed.** Each step re-encodes 24 context hours with gradients. Options: fewer context hours with gradients (for
   example encode the oldest 18 hours without gradients), mixed precision (`torch.autocast`) on the GPU, or a shorter window.
6. **Hyperparameters are untested guesses** (lr 1e-3, 128 dims, 10 negatives). Tune on validation AP, never on red-team results.
7. **Class weighting:** 1 positive per 10 negatives. Plain BCE is fine for ranking, but `pos_weight` could be tried.

Evaluation:
8. Report T2 (degraded flows) next to T1, and per-source ablations (model without flows, without DNS, ...) to show
   what each encoder contributes.
