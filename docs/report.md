# Multi-Source Anomaly Detection on the LANL Dataset

CS495 Deep Learning, Fall 2026. Mohamed Aziz Touhami, Ilyes Fatnassi, Tarak Ben Sedrine, Farah Marnissi.

## Summary

We trained a deep model that combines login, process, network-flow and DNS logs to find attackers moving through an enterprise
network, and compared it with simple rules under a protocol fixed in advance.

- **The full model does not beat the best rule.** Its PR-AUC on the main test period T1 is 0.0004, against 0.0018 for a rule
  that counts how often two computers connected before. It is about ten times better than random.
- **Login data carries most of the signal.** A version that reads only logins reaches 0.0016 on T1, and on the second test period T2
  it exceeds the best rule (0.00056 against 0.00039). Removing any one of the other three sources improved detection.
- **The way sources are combined matters.** Averaging them or using attention detected attacks better than our concatenation, but
  neither beat the best rule on T1, and these gains disappear without the main attacking computer.
- **Giving the model the history of each pair closes the gap.** Told how often and how recently two computers connected before, it
  matches the rule on T1 (0.0019) and is about twice as good on T2 (0.00074 against 0.00039). We had this idea after seeing
  the test results, so it needs confirmation on new data.
- **Being better at the training task did not mean detecting attacks better.** The model learns which connections are unlikely,
  and many harmless connections are unlikely too.

## 1. Problem

An attacker who has stolen valid credentials moves through a network with logins that look normal one by one. We look
for this *lateral movement* in the LANL *Comprehensive, Multi-Source Cyber-Security Events* dataset (Kent, 2015): 58 days
of authentication, process, network-flow and DNS logs from one enterprise network, with 749 recorded red-team events.

The question is whether a model that learns normal behaviour from all four sources ranks red-team connections higher than
simple rules that only count how often two computers have connected before.

The task is hard for two reasons. Attacks are extremely rare: in the main test period, 200 of 5,391,034 hourly connections
are known red-team activity (0.004%). And almost all of them come from a single computer, C17693 (701 of the 749 events).

## 2. Data preparation

The logs are cut into one-hour windows. In each window, computers are nodes and a directed edge A→B means that A
authenticated to B at least once during that hour. Logins from a computer to itself become features of the computer.

| source | representation per computer and hour |
|---|---|
| authentication | 26 computer features, plus 28 features on each edge |
| processes | sequence of up to 128 process events (805-word vocabulary) |
| network flows | 60 one-minute bins with 27 traffic features |
| DNS | sequence of up to 32 lookups (561-word vocabulary) |

Vocabularies and normalisation statistics are fitted on the training period only. Four presence flags record which sources
exist for each computer and hour, so the model can tell "no data" from "no activity". This matters because flows are
reduced from day 15 and missing on many days after day 23.

The split is chronological:

| part | days | use | red-team events |
|---|---|---|---:|
| train | 0–7 | fitting; day 0 only as context | 50 |
| validation | 8–9 | model selection on the self-supervised task; alert thresholds, without labels | 288 |
| T1 | 10–14 | main test: all four sources at full volume | 325 |
| T2 | 15–29 | robustness test: flows reduced or missing | 86 |
| quiet | 30–36 | alert volume only | 0 |

The 50 red-team events in the training period were not removed, because that would have required using the labels.

## 3. Model architecture

### 3.1 The idea

The model answers one question: **given what every computer did in the last 24 hours, how likely is a login from computer A to
computer B in the next hour?** A login that happens although the model found it unlikely gets a high anomaly score.

It works in five steps:

1. **Encode.** Four encoders, one per log source, each turn one hour of a computer's activity into 128 numbers.
2. **Fuse.** The four vectors are merged into one vector per computer and hour.
3. **Align.** The vectors of the same computer are lined up across the 24 hours.
4. **Remember.** A recurrent network reads the 24 hours in order and keeps one memory vector per computer.
5. **Score.** A small network compares the memories of A and B and outputs one number, the logit of "A logs into B".

![Overview of the architecture: four encoders, fusion, alignment, temporal GRU and edge scorer](../reports/figures/model/architecture.png)

Each source gets a different kind of network because the sources have different shapes:

| source | shape of the data | network | why it fits |
|---|---|---|---|
| logins | graph of computers | graph neural network | the neighbours of a computer matter |
| processes | ordered list of events | Transformer | any event can relate to any other |
| network flows | regular series of 60 minutes | 1-D convolutional network | bursts are local patterns in time |
| DNS | short ordered list | bidirectional GRU | light, and enough for at most 32 lookups |

These are design arguments. We did not train alternative encoders to confirm them.

### 3.2 Inputs

For each of the 24 context hours the model receives the following. In the sizes, n is the number of computers active in that hour and
E the number of distinct logins between two computers.

| input | size | content |
|---|---|---|
| computer features | n × 26 | 18 counts of logins to itself by type, 7 counts of incoming and outgoing activity, number of earlier hours active |
| login features | E × 28 | 5 counts, 6 authentication types, 7 logon types, 3 event types, 4 user types, first and last time in the hour, number of earlier hours this pair connected |
| processes | 129 positions per computer | a CLS token, then up to 128 events: program, start or end, type of user; plus 5 counts |
| network flows | 60 × 27 per computer | per minute: 10 volumes, 4 protocols, 13 port groups; plus 3 counts |
| DNS | 33 positions per computer | a CLS token, then up to 32 looked-up computers; plus 3 counts |
| presence bits | n × 4 | which of the four sources exist for this computer in this hour |

Longer sequences are thinned out evenly in time, always keeping the first and last event. For hour t itself, the model receives
only the pairs (A, B) to score, never their features.

### 3.3 The four encoders

All four encoders return the same thing: **128 numbers for each computer of the hour**, or zeros when the source is missing. This
shared output is what makes them easy to combine or remove.

![The layers of the four encoders](../reports/figures/model/encoders.png)

**AuthGNN, for logins (93,954 parameters).** Each computer starts from its own 26 features, projected to 128 numbers. Two GINE layers
(Hu et al., 2020) then pass information along the logins. In each layer, computer i receives one message from every computer j that
logged into it:

    message from j to i :  ReLU( h_j + W · e_ji )            e_ji: 28 login features
    update of i         :  m_i = MLP( (1 + ε) · h_i + Σ_j message )    ε is learned
    output of the layer :  h_i = LayerNorm( h_i + Dropout( ReLU(m_i) ) )

- The login features enter the message, so *how* A logged in matters, not only *that* it did.
- The sum, unlike an average, keeps the number of logins visible.
- Two layers mean that information travels at most two steps: if A logged into B and B into C, then C can learn about A.
- Messages follow the login direction, from source to destination.

**ProcessTransformer, for programs (403,456 parameters).** Each event is the sum of four learned embeddings: which program (a
vocabulary of 805), start or end, type of user, and position. Two standard Transformer layers (Vaswani et al., 2017) follow, with
4 attention heads of 32 dimensions, a feed-forward size of 256, GELU and dropout 0.1:

    Attention(Q, K, V) = softmax( Q · Kᵀ / √32 ) · V        padding is masked

The output at the CLS position summarises the whole sequence. The 5 counts pass through a small MLP and are added, followed by a
LayerNorm.

**FlowCNN, for network traffic (50,688 parameters).** The 27 features are treated as channels over 60 minutes. The first convolution
sees 5 minutes at a time, and after the second each output covers 7 minutes. Averaging over the hour makes the result depend on
whether a pattern occurred, not on when. The 3 counts are added as above.

**DNSGRU, for lookups (163,584 parameters).** Each looked-up computer is embedded (a vocabulary of 561). A bidirectional GRU reads the
list forwards and backwards with 64 units each, giving 128 numbers per position. These are averaged over the real positions, and the
3 counts are added.

### 3.4 Fusion

For each computer, the four vectors are placed side by side and the four presence bits are appended:

    input  = [ auth | proc | flows | dns | 4 presence bits ]     4 × 128 + 4 = 516
    output = Linear(128 → 128)( Dropout( ReLU( Linear(516 → 128)(input) ) ) )

The presence bits let the model tell "no data" from "nothing happened", which matters when flows go missing in T2. This is *late
fusion*: each source is first understood on its own, then combined. We also implemented two alternatives: averaging the available
sources, and attention, which learns a weight for each source and computer. Section 7 compares the three.

### 3.5 Alignment and temporal memory

Each hour has its own list of active computers. We take the union of all computers seen in the 24 hours or in the pairs to
score, and give each one a fixed row. The result is a block of 24 hours × computers × 128.

A GRU cell (Cho et al., 2014) then updates the memory h of each computer hour by hour, starting from zero:

    reset gate   r = σ( W_r · x + U_r · h )
    update gate  z = σ( W_z · x + U_z · h )
    candidate    c = tanh( W_c · x + r ⊙ (U_c · h) )
    new memory   h = (1 − z) ⊙ c + z ⊙ h         if the computer is active in this hour
                 h = h                           if it is absent

The last line is our adaptation: **an absent computer keeps its memory** instead of being updated with zeros, as if it had been silent.
The same weights are used for every computer and every hour (99,072 parameters).

### 3.6 Edge scorer

For a login from A to B, the scorer reads both memories and their element-wise product:

    input = [ h_A | h_B | h_A ⊙ h_B ]                 3 × 128 = 384
    logit = Linear(128 → 1)( Dropout( ReLU( Linear(384 → 128)(input) ) ) )
    anomaly score = − logit

The product highlights what the two computers have in common. A and B occupy different places in the input, so A→B and B→A can get
different scores. Both directions matter, because an attack has a direction.

**Extension: pair history.** One experiment in section 7 adds three numbers about the pair itself: whether A never connected to B
before, in how many earlier hours it did, and how long ago the last one was. Only hours before the target hour are counted. The input grows
from 384 to 387 numbers and the model by 384 parameters, to 943,235. The main model does not have this input.

### 3.7 One real example

These are the actual sizes for target hour 100 of the training period, recorded while running the trained model. The encoder rows show
the last context hour, hour 99.

| step | input | output |
|---|---|---|
| AuthGNN | 9,234 computers × 26; 32,468 logins × 28 | 9,234 × 128 |
| ProcessTransformer | 4,831 sequences × 129 positions | 9,234 × 128 (zeros if missing) |
| FlowCNN | 5,414 series × 60 × 27 | 9,234 × 128 (zeros if missing) |
| DNSGRU | 434 sequences × 33 positions | 9,234 × 128 (zeros if missing) |
| Fusion | 9,234 × 4 × 128, and 9,234 × 4 bits | 9,234 × 128 |
| Alignment, 24 hours | 24 blocks of different heights | 24 × 12,422 × 128 |
| TemporalGRU | 24 × 12,422 × 128 | 12,422 × 128 |
| EdgeScorer | 45,056 pairs × 384 | 45,056 logits |

The 45,056 pairs are 4,096 real logins and 40,960 sampled pairs that did not occur (section 4).

### 3.8 Where the parameters are

| part | layers | parameters | share |
|---|---|---:|---:|
| AuthGNN | input MLP 19,968; two GINE layers 73,474; LayerNorms 512 | 93,954 | 10% |
| ProcessTransformer | embeddings 120,960; two layers 264,960; counts MLP 17,280; LayerNorm 256 | 403,456 | 43% |
| FlowCNN | two convolutions 33,408; counts MLP 17,024; LayerNorm 256 | 50,688 | 5% |
| DNSGRU | embedding 71,808; GRU 74,496; counts MLP 17,024; LayerNorm 256 | 163,584 | 17% |
| Fusion | two linear layers | 82,688 | 9% |
| TemporalGRU | one GRU cell | 99,072 | 11% |
| EdgeScorer | two linear layers | 49,409 | 5% |
| **Total** | | **942,851** | **100%** |

### 3.9 Main design choices

| choice | reason | what it costs |
|---|---|---|
| 128 numbers everywhere | encoders can be swapped or removed without other changes | the size was not tuned |
| same encoder weights for all 24 hours | fewer parameters; an event means the same at any hour | no sense of the time of day |
| encode each hour, then the sequence | an encoded hour can be reused when scoring the next target hour | connections across hours only meet in the GRU |
| memory per computer, not per pair | it handles pairs never seen before | the history of the pair itself is not given to the scorer (tested in section 7) |
| residuals, LayerNorm, dropout 0.1 | stable training and some regularisation | more memory |

## 4. Training

Training is self-supervised and never reads the red-team labels. For each training hour, up to 4,096 real connections are
positives. Each gets ten negatives: five with a random destination, and five pairs that connected in an earlier hour but not
in this one. The second kind stops the model from learning only "known pair = normal". With y = 1 for a real connection and
0 for a negative, the loss is binary cross-entropy, averaged over all pairs of the hour:

    loss = − mean[ y · log σ(logit) + (1 − y) · log(1 − σ(logit)) ]

One step uses one target hour, so one epoch has 168 steps. The loss is optimised with AdamW (Loshchilov and Hutter, 2019; learning rate 0.001, weight decay 0.0001, gradient norm clipped at 1).

After each epoch the same task is measured on the validation hours with fixed negatives. The epoch with the best average
precision is kept, and training stops after three epochs without improvement, or after ten in total.

The 24-hour context did not fit in memory at first, so activations are recomputed in the backward pass. PyTorch's own function
for this does not repeat the same dropout on Apple GPUs, which gives wrong gradients. We replaced it with a version that
does, and a test compares its gradients with those of ordinary training.

## 5. Evaluation protocol and baselines

The protocol was fixed before any model was trained. The unit is one connection in one hour, and the main metric is PR-AUC.
ROC-AUC is also reported, but it looks high for every method because negatives are so numerous. Alert thresholds are set on
validation scores to allow a fixed number of alerts per day, then applied unchanged. A connection without a label is
*unknown*, not proven harmless, so precision is a lower bound.

| baseline | T1 PR-AUC | T1 ROC-AUC | T2 PR-AUC | T1 PR-AUC without C17693 |
|---|---:|---:|---:|---:|
| causal_rarity: how rarely the pair connected before | 0.0018 | 0.987 | 0.00039 | 0.000013 |
| novelty: the pair never connected before | 0.0016 | 0.979 | 0.000065 | 0.0000091 |
| src_fanout: how many new destinations the source contacted that hour | 0.0013 | 0.977 | 0.000039 | 0.0000063 |
| train_rarity: rarity counted on training days only | 0.0008 | 0.973 | 0.000048 | 0.0000091 |
| random | 0.00004 | 0.519 | 0.0000033 | 0.00000077 |

Two facts shape how the model's results should be read:

- **The baseline result depends on one computer.** Without C17693, the best T1 PR-AUC falls from 0.0018 to 0.000013. Only
  5 red-team connections remain in T1, so that figure is itself very uncertain.
- **Rarity only catches new pairs.** At the 200-alert validation threshold, causal_rarity catches all 82 T1 red-team connections
  between computers that had never connected, and none of the 118 between computers that had. It also raises about 6,058
  alerts per day on T1, far above the budget of 200, because new pairs are more common there.

## 6. Results

The model trained for all ten epochs. Validation average precision on the self-supervised task rose every epoch, from 0.389
to 0.555 (a random ranking gives about 0.09), and was still rising slowly at the end.

![Training and validation loss, and validation average precision, over ten epochs](../reports/figures/results/report_training.png)

**The trained model does not beat the best baseline.**

![PR-AUC of our model and the five baselines on T1 and T2](../reports/figures/results/report_main_results.png)

| method | T1 PR-AUC | T1 ROC-AUC | T2 PR-AUC | T2 ROC-AUC | T1 PR-AUC without C17693 | T2 PR-AUC without C17693 |
|---|---:|---:|---:|---:|---:|---:|
| causal_rarity | 0.0018 | 0.987 | 0.00039 | 0.992 | 0.000013 | 0.00011 |
| **multi_source (ours)** | **0.0004** | **0.909** | **0.00017** | **0.978** | **0.0000084** | **0.0000098** |
| random | 0.00004 | 0.519 | 0.0000033 | 0.451 | 0.00000077 | 0.0000007 |

The model ranks red-team connections about ten times better than chance on T1, but reaches only 22% of the PR-AUC of
causal_rarity. On T1 it is also below the other three rule-based baselines. On T2 it is second, behind causal_rarity. At
the 200-alert validation threshold it catches none of the 200 red-team connections in T1 and 1 of the 60 in T2;
causal_rarity catches 82 and 30, with many more alerts (about 6,058 per day on T1, against 291 for the model).

We checked that this is not a scoring error. For seven hours across validation, T1, T2 and the quiet period, we
recomputed the scores with the edges in shuffled order and without the cache, then matched them by computer pair. The
largest difference was 0.000002.

## 7. Experiments and failure cases

### Why the model misses the attacks

These observations were made on the test results, after training.

- **Doing better at the training task did not give a good attack detector.** The model learns which connections are likely,
  and many harmless connections are unlikely too.
- **Attacks on new pairs do not stand out among other new pairs.** The model gives never-seen pairs higher scores (median 3.9)
  than pairs seen in more than 50 earlier hours (0.7). But the 82 red-team connections on never-seen pairs have a median
  of 3.7, slightly *less* suspicious than ordinary new pairs.
- **It dilutes the strongest signal.** causal_rarity puts every new pair at the top. The edge scorer does not
  receive how often the pair it scores connected before. That count only exists as a feature of past logins, where the graph layers
  blend it into the destination's vector.
- **One computer dominates its alerts.** A single source, which is not C17693, produces 47% of the T1 alerts.

### Sources and fusion strategies

Every run below has the same budget of three epochs, so the reference is a full model trained for three epochs. Each run
changes one thing. The pair-history extension has its own section below.

| run | validation AP (training task) | T1 PR-AUC | T2 PR-AUC |
|---|---:|---:|---:|
| **all four sources, concatenation (reference)** | 0.490 | 0.00052 | 0.00015 |
| authentication only | 0.456 | 0.0016 | 0.00056 |
| processes only | 0.330 | 0.00014 | 0.0000057 |
| network flows only | 0.273 | 0.00028 | 0.0000082 |
| DNS only | 0.097 | 0.000076 | 0.000021 |
| without authentication | 0.342 | 0.00043 | 0.000024 |
| without processes | **0.500** | 0.00073 | 0.00036 |
| without network flows | 0.473 | 0.00058 | 0.00026 |
| without DNS | 0.492 | 0.00084 | 0.00034 |
| fusion by averaging | 0.465 | **0.0016** | 0.00030 |
| fusion by attention | 0.479 | 0.00091 | **0.00075** |
| *best baseline (causal_rarity)* | | *0.0018* | *0.00039* |

![Validation AP, T1 PR-AUC and T2 PR-AUC of each run; the dashed line is the best baseline](../reports/figures/results/report_experiments.png)

- **None of these runs beats the best baseline on T1.** Two are above it on T2: authentication only and attention fusion.
- **Authentication carries most of the signal.** Alone, it reaches about three times the T1 PR-AUC of the reference. Removing it
  causes the largest drop in validation AP (0.490 to 0.342) and cuts T2 PR-AUC to about a sixth.
- **Each of the other sources lowers detection.** Removing processes, flows or DNS raises PR-AUC on both test periods. For the
  training task, only flows clearly help: without them validation AP falls to 0.473, while without processes or DNS it does not fall.
- **Concatenation is the best fusion for the training task and the worst for detection.** Averaging gives about three times its T1
  PR-AUC, and attention about five times its T2 PR-AUC. Neither is best on both periods.
- **Validation would not have picked the best detectors.** Our rule selects on validation AP, which ranks authentication only and both
  alternative fusions below the reference. It slightly prefers the model without processes (0.500), which is still below the
  baseline on both periods. Training the full model for ten epochs instead of three shows the same mismatch: validation AP
  rises to 0.555 while T1 PR-AUC falls to 0.0004.

**How far to trust these differences.** Each run used one random seed, so small gaps may be chance. The gains also depend on C17693:
without it, authentication only, averaging and attention are all below the reference on both T1 and T2, and none of these runs beats
causal_rarity. We therefore report them as experiments and keep the planned model as our main result.

### Giving the scorer the history of the pair

The failure analysis suggested that the scorer lacks what causal_rarity uses: whether, how often and how recently the two
computers connected before. We added these three numbers to its input (section 3.6) and trained for three epochs.

| model | validation AP | T1 PR-AUC | T2 PR-AUC |
|---|---:|---:|---:|
| all four sources (reference) | 0.490 | 0.00052 | 0.00015 |
| **all four sources + pair history** | **0.765** | **0.0019** | **0.00074** |
| *causal_rarity* | | *0.0018* | *0.00039* |

To see whether the gaps to causal_rarity could come from the choice of test hours, we resampled whole hours 1,000 times. We also
counted the red-team connections each method catches when both raise the same number of alerts per day.

| | T1 (200 attacks) | T2 (60 attacks) |
|---|---:|---:|
| PR-AUC divided by that of causal_rarity, 95% interval | 0.77 to 1.63 | 1.34 to 2.72 |
| caught at 1,000 alerts per day: with pair history / causal_rarity | 8 / 0 | 17 / 1 |
| caught at 6,000 alerts per day: with pair history / causal_rarity | 78 / 82 | 46 / 40 |

- **On T1 the two are equivalent.** The small lead is well within what chance can produce.
- **On T2 the model is better.** The whole interval is above 1, and at 1,000 alerts per day it catches 17 of the 60 attacks where the rule
  catches 1.
- **It is still not usable in practice.** At 200 alerts per day it catches 2 of the 200 attacks on T1 and none of the 60 on T2.
- **It depends on C17693.** Without that computer it is below causal_rarity on T2 (0.000033 against 0.00011), with only 8 attacks
  left. On T1 it is slightly above (0.000015 against 0.000013), with only 5.

**This result is exploratory.** We had the idea after studying the test results, so T1 and T2 are no longer independent
evidence for it. Validation AP, which uses no attack labels, does prefer this model clearly. The model was trained once, and the
interval does not cover the randomness of training. The planned model therefore remains our main result.

## 8. Limitations and future work

- The planned model does not improve on a simple rarity rule. The pair-history extension does on T2, but it was chosen after seeing the
  test results. It should be confirmed with several random seeds and on attacks we have not looked at.
- Only one full-length run with one random seed was made, and validation was still improving when it ended. The alternative
  fusions and the pair-history extension were trained for three epochs only.
- Nearly all red-team events share one source computer, so the results say little about other attackers.
- Graph messages only flow from the source of a login to its destination. A computer's outgoing logins reach its own vector only as
  counts, without the identity or state of the computers it contacted. This matters because the attacker is a source.
- The hour of the day is available in the data but not used by the model.
- A computer absent from all 24 context hours has an empty history, so the model cannot tell such computers apart.

## 9. Conclusion

On this dataset, combining four log sources in one deep model did not detect lateral movement better than a one-line rarity rule.
The experiments point to two causes. The training task rewards predicting ordinary traffic, which is not the same as recognising
attacks, and the process, flow and DNS inputs dilute the login signal, especially when the sources are concatenated.

Giving the scorer the history of each pair brings the model level with the rule on T1 and above it on T2. This suggests that the deep model
adds value once it also has the simple signal the rule relies on. The evidence is limited: one run, an idea that came from
the test results, and attacks that mostly start from a single computer.

## Reproducing the results

    python src/train/train.py && python src/train/score.py      # the full model
    EPOCHS=3 bash scripts/run_experiments.sh single ref loo fusion pair
    python src/eval/failure_analysis.py --methods causal_rarity multi_source pair_history
    python src/eval/bootstrap.py                                # confidence intervals
    python src/eval/report_figures.py                           # figures of this report
    streamlit run app/streamlit_app.py                          # interactive results

## References

- A. D. Kent, *Comprehensive, Multi-Source Cyber-Security Events*, Los Alamos National Laboratory, 2015. DOI 10.17021/1179829.
- K. Cho et al., *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*, EMNLP 2014 (GRU).
- W. Hu et al., *Strategies for Pre-training Graph Neural Networks*, ICLR 2020 (GINE).
- I. Loshchilov and F. Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019 (AdamW).
- A. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 (Transformer).
