# Step 3 — Data audit findings (auto-generated)
_Generated 2026-11-17 18:22 by `src/data/audit/run_audit.py` from the json/csv files in `reports/audit/`. Do not edit by hand. Re-run the audit to refresh._

Script run time (s): coverage 1.9, entities 131.9, categorical 86.5, window_stats 92.7, redteam 17.6, split_candidates 0.1 — total 331 s.

## 1. Temporal coverage
- Days with data (of 58): auth 58, proc 58, flows 29, dns 56, redteam 18.
- flows has **no data** on days 24-25, 30-35, 37-57.
- dns has **no data** on days 24-25.
- Days with all four event sources: **29** (0-23, 26-29, 36).
- Zero-event hours inside days a source covers: auth 0, proc 0, flows 66, dns 29.
- **Volume regime shifts** (day volume <25% or >4x the source's median over days 0-13):
  - auth: baseline 17,852,067/day; low days: none; high days: none.
  - proc: baseline 6,788,474/day; low days: none; high days: none.
  - flows: baseline 7,791,147/day; low days: 15-23, 26-29, 36; high days: none.
  - dns: baseline 62,411/day; low days: 23; high days: 26-57.
- Weekly cycle: auth volume is lowest on days with `day % 7` in [4, 3] (14,643,391 and 14,797,639 vs max 20,778,122 events/day), consistent with weekends.
- Red-team events lie in hours 41-710 (days 1-29, 18 distinct days, 84 distinct hours).

## 2. Entities and cross-source overlap
- Unique computers: auth 17,666, proc 11,960, flows 12,027, dns 15,296, redteam 305, overall 17,684.
- Unique user@domain: overall 100,162; user names without domain: 26,321; domains: 13,468.
- Distinct process names: 62,974; distinct auth (src,dst) edges: 419,744.
- auth.src_user event share by account category: machine_account($) 60.2%, U<number> 32.5%, NETWORK SERVICE 3.8%, ANONYMOUS LOGON 3.2%, LOCAL SERVICE 0.3%, SYSTEM 0.0%.
- proc.user event share: machine_account($) 83.0%, U<number> 11.7%, LOCAL SERVICE 5.2%, NETWORK SERVICE 0.2%, SYSTEM 0.0%.
- user@domain values whose domain is a literal `?` (not converted to null): auth.src_user 7,787,721 events / 13,154 values.
- Computers present in all 4 event sources: 9,482 (all days), 9,312 (days 0-36).
- Event-weighted (days 0-36): share of auth events whose src / dst / both computers appear in X:
  - proc: src 88.6%, dst 92.7%, both 85.2%, either 96.0%
  - flows: src 81.0%, dst 83.3%, both 75.5%, either 88.9%
  - dns: src 92.1%, dst 87.9%, both 85.0%, either 95.0%
  - proc&flows&dns: src 74.6%, dst 80.7%, both 70.5%, either 84.7%
- Heavy tails: top 1% of computers carry 65.2% of auth computer-events (max 121,379,308, median 23,965); process names: median 2 events, top 1% carry 99.3%.

## 3. Field values and missing data
- auth_type null = 55.5% of auth; of these: LogOff 74.8%, TGS 17.0%, TGT 6.6%, AuthMap 1.6%, ScreenLock 0.0%, ScreenUnlock 0.0%, LogOn 0.0%. Missing auth_type is structural (LogOff / Kerberos ticket events), not random.
- logon_type null by auth_orient: TGS 67.2%, TGT 26.1%, AuthMap 6.5%, ScreenLock 0.1%, ScreenUnlock 0.1%, LogOn 0.1%.
- auth_type has 29 distinct values incl. 17 **truncated variants** of `MICROSOFT_AUTHENTICATION_PACKAGE_V1_0` (111,655 events) -> normalise in cleaning.
- Distinct values: auth_type 29, logon_type 10, auth_orient 7, outcome 2.
- Failure rate: overall 1.22%, per day 0.42%-3.47% (max on day 46).
- Self-loops (src_comp == dst_comp): 56.6% of auth events.
- proc: 62,974 process names (25,101 seen once); top-k coverage k=100 92.05%, k=500 99.06%, k=1000 99.61%, k=5000 99.94%; k needed for 90%: 81, 95%: 149, 99%: 476, 99.9%: 3123.
- proc start/end: Start 78.8%, End 21.2%.
- flows protocol: 6 89.67%, 17 7.77%, 1 2.56%, 41 0.00%.
- flows ports: dst_port numeric share 35.7% (325 numeric values, 74,822 anonymised N-ports); src_port numeric share 28.9%. Top dst ports: 445 (19.9%), 80 (3.7%), 389 (3.0%), 137 (2.0%), 139 (1.6%), 88 (1.6%), 135 (0.8%), 443 (0.7%).
- flows.duration: min 0, q50 0, q95 60, q99 66, q99.9 72, max 76, zeros 64.8%, negatives 0.
- flows.packets: min 1, q50 4, q95 67, q99 1,602, q99.9 48,220, max 2,471,188, zeros 0.0%, negatives 0.
- flows.bytes: min 46, q50 376, q95 28,923, q99 527,400, q99.9 60,192,712, max 2,681,847,376, zeros 0.0%, negatives 0.
- dns: 13,776 resolved computers; top-k coverage k=100 95.28%, k=1000 98.78%, k=5000 99.56%.

## 4. Window sizes (hour = time // 3600)
| per host-hour | period | q50 | q90 | q95 | q99 | q99.9 | max | >64 | >128 | >256 | >512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| proc | all_days | 24 | 72 | 116 | 647 | 2,240 | 31,027 | 12.0% | 4.5% | 2.3% | 1.3% |
| proc | days_0_36 | 24 | 72 | 114 | 635 | 2,074 | 27,979 | 11.8% | 4.4% | 2.2% | 1.3% |
| dns | all_days | 4 | 8 | 10 | 26 | 236 | 12,004 | 0.4% | 0.2% | 0.1% | 0.0% |
| dns | days_0_36 | 4 | 8 | 11 | 29 | 213 | 12,004 | 0.5% | 0.2% | 0.1% | 0.0% |
| flows | days_0_36 | 29 | 76 | 108 | 451 | 8,895 | 137,619 | 13.3% | 3.7% | 1.6% | 0.9% |
| flows_any_role | days_0_36 | 31 | 140 | 203 | 728 | 16,668 | 249,727 | 29.1% | 11.4% | 3.3% | 1.4% |

- flows active minutes per src host-hour: q50 10, q90 45, q99 60 (of 60).
- auth hourly graph (median hour): 696,207 events -> 47,515 unique edges over 9,138 nodes (max 11,455); aggregation compresses 14.2x. Self-loop events 56.6%.
- out-degree per node-hour: q50 5, q99 15, max 4,675; in-degree: q50 1, q99 7, q99.9 2,971, max 6,446 (hub servers).
- Auth host-hours (days 0-36, 8,098,311) with proc 62.2%, flows 20.3%, dns 28.7%. Combinations (P/F/D):
  - P+ F- D-: 32.2%
  - P- F- D-: 21.2%
  - P+ F- D+: 16.2%
  - P+ F+ D-: 12.6%
  - P- F- D+: 10.2%
  - P- F+ D-: 5.4%
  - P+ F+ D+: 1.3%
  - P- F+ D+: 1.1%

## 5. Red-team ground truth (evaluation only)
- 749 events, 104 users, 4 source computers, 301 destination computers, 308 unique (src,dst) pairs, 0 self-loops.
- Source computer C17693 accounts for 701 of 749 events (93.6%).

Matching to auth (same src_comp and dst_comp; share of red-team rows with >=1 match):

| tolerance_s | src_user | dst_user | either_user | any_user(pair only) |
|---|---|---|---|---|
| 0 | 0.981 | 0.981 | 0.981 | 0.981 |
| 1 | 0.981 | 0.981 | 0.981 | 0.981 |
| 60 | 0.981 | 0.981 | 0.981 | 0.981 |
| 3,600 | 0.981 | 0.981 | 0.981 | 0.981 |

- 14 red-team rows match no auth event at any tolerance. They fall on 6 (src,dst) pairs, of which 6 **never occur in auth at all** (6 of 308 red-team pairs are absent from auth). These labels cannot be mapped onto auth edges.
- Exact matches (tol 0, user == src_user) attributes: auth_type: NTLM 100.0% (overall 4.7%); logon_type: Network 100.0% (overall 80.4%); auth_orient: LogOn 100.0% (overall 44.5%); outcome: Success 99.5% (overall 98.8%), Fail 0.5% (overall 1.2%).
- Novelty: 84.4% of the 308 red-team (src,dst) pairs had **never** appeared in auth before their first red-team event (85.4% not in the previous 7 days, 89.0% not in the previous 24 h). Per red-team row: 37.2% never seen before.
- Same-hour activity of red-team computers: src has proc 4.9%, flows 80.5%, dns 4.3%; dst has proc 84.9%, flows 42.5%, dns 28.0%.
- Activity percentile (auth events): src computers median p30 (range p12-p65); dst computers median p78, 36.5% above p90.

## 6. Split candidates (decision: TO BE DECIDED)
| candidate | part | start_day | end_day | hours | auth_events | flows_events | dns_events | days_with_all4_sources | redteam_events | redteam_hours | redteam_pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | train | 0 | 1.71 | 41 | 28,961,832 | 16,334,235 | 97,880 | 2 | 0 | 0 | 0 |
| A | val | 1.71 | 2.71 | 24 | 15,975,638 | 8,730,428 | 64,663 | 2 | 24 | 6 | 14 |
| A | test | 2.71 | 30 | 655 | 463,916,630 | 104,912,747 | 5,841,709 | 26 | 725 | 78 | 298 |
| B | train | 0 | 8 | 192 | 133,093,586 | 70,662,085 | 475,817 | 8 | 50 | 17 | 24 |
| B | val | 8 | 10 | 48 | 37,516,411 | 15,582,295 | 137,883 | 2 | 288 | 16 | 174 |
| B | test | 10 | 30 | 480 | 338,244,103 | 43,733,030 | 5,390,552 | 18 | 411 | 51 | 163 |
| C | train | 0 | 10 | 240 | 170,609,997 | 86,244,380 | 613,700 | 10 | 338 | 33 | 195 |
| C | val | 10 | 12 | 48 | 28,183,237 | 11,346,240 | 118,897 | 2 | 0 | 0 | 0 |
| C | test | 12 | 30 | 432 | 310,060,866 | 32,386,790 | 5,271,655 | 16 | 411 | 51 | 163 |
| D | train | 0 | 14 | 336 | 239,471,459 | 114,560,908 | 887,976 | 14 | 628 | 53 | 290 |
| D | val | 14 | 16 | 48 | 38,527,617 | 6,723,768 | 167,926 | 2 | 61 | 12 | 31 |
| D | test | 16 | 30 | 336 | 230,855,024 | 8,692,734 | 4,948,350 | 12 | 60 | 19 | 40 |
| E | train | 0 | 18 | 432 | 307,308,400 | 123,491,859 | 1,184,503 | 18 | 689 | 65 | 305 |
| E | val | 18 | 20 | 48 | 26,347,618 | 2,129,762 | 135,679 | 2 | 0 | 0 | 0 |
| E | test | 20 | 30 | 240 | 175,198,082 | 4,355,789 | 4,684,070 | 8 | 60 | 19 | 40 |
| quiet | days_30_36 | 30 | 37 | 168 | 122,215,109 | 2 | 8,525,707 | 1 | 0 | 0 | 0 |

- Train windows containing red-team events: ['B', 'C', 'D', 'E']. Validation windows with **no** red-team events: ['C', 'E'].

## 7. Implications for preprocessing (computed facts -> design choices to discuss)
- proc vocabulary: k=476 covers 99% of events and k=3123 covers 99.9%; map the rest to <UNK>.
- dns vocabulary: k=1287 covers 99% of lookups.
- Sequence length per host-hour: proc q99 = 647 (2.3% of host-hours exceed 256); dns q99 = 26; flows q99 = 451.
- flows ports: only 325 numeric dst ports exist; anonymised N-ports (64.3% of dst_port values) can share one bucket.
- Flows and DNS change volume regime over time (section 1); per-source availability masks and per-period normalisation are needed; flows are usable only on days 0-14.
- Red-team edges are almost all exact NTLM/Network/LogOn auth events and mostly never-seen-before pairs, so a rarity/novelty baseline is a strong reference to beat.
