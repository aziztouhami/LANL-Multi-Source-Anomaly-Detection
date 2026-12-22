# Failure analysis

Alert threshold: 200 alerts per day on the validation hours. "Alerts/day to reach half" is the daily alert volume at which half of the group's red-team edges would be caught: lower is better. Written by `src/eval/failure_analysis.py`.


## causal_rarity, T1

| question | group | edges | red-team edges | caught | alerts/day | alerts/day to reach half |
|---|---|---:|---:|---:|---:|---:|
| all | all edges | 5,391,034 | 200 | 82.0 | 6,058.2 | 12,469 |
| source | C17693 | 353 | 195 | 82.0 | 34.6 | 12,333 |
| source | other computers | 5,390,681 | 5 | 0.0 | 6,023.6 | 61,184 |
| pair history | never seen before | 30,291 | 82 | 82.0 | 6,058.2 | 3,859 |
| pair history | seen in 1-5 earlier hours | 116,963 | 99 | 0.0 | 0.0 | 16,643 |
| pair history | seen in more than 5 | 5,243,780 | 19 | 0.0 | 0.0 | 33,240 |
| 24 h context | both computers active | 5,353,323 | 189 | 76.0 | 4,827.8 | 12,469 |
| 24 h context | one or both absent | 37,711 | 11 | 6.0 | 1,230.4 | 5,294 |

## multi_source, T1

| question | group | edges | red-team edges | caught | alerts/day | alerts/day to reach half |
|---|---|---:|---:|---:|---:|---:|
| all | all edges | 5,391,034 | 200 | 0.0 | 291.4 | 41,226 |
| source | C17693 | 353 | 195 | 0.0 | 0.0 | 40,682 |
| source | other computers | 5,390,681 | 5 | 0.0 | 291.4 | 121,252 |
| pair history | never seen before | 30,291 | 82 | 0.0 | 126.2 | 31,117 |
| pair history | seen in 1-5 earlier hours | 116,963 | 99 | 0.0 | 88.0 | 47,897 |
| pair history | seen in more than 5 | 5,243,780 | 19 | 0.0 | 77.2 | 88,459 |
| 24 h context | both computers active | 5,353,323 | 189 | 0.0 | 291.4 | 43,134 |
| 24 h context | one or both absent | 37,711 | 11 | 0.0 | 0.0 | 3,907 |

## pair_history, T1

| question | group | edges | red-team edges | caught | alerts/day | alerts/day to reach half |
|---|---|---:|---:|---:|---:|---:|
| all | all edges | 5,391,034 | 200 | 3.0 | 522.4 | 9,303 |
| source | C17693 | 353 | 195 | 3.0 | 3.6 | 8,469 |
| source | other computers | 5,390,681 | 5 | 0.0 | 518.8 | 31,137 |
| pair history | never seen before | 30,291 | 82 | 3.0 | 458.0 | 2,460 |
| pair history | seen in 1-5 earlier hours | 116,963 | 99 | 0.0 | 45.8 | 24,124 |
| pair history | seen in more than 5 | 5,243,780 | 19 | 0.0 | 18.6 | 59,412 |
| 24 h context | both computers active | 5,353,323 | 189 | 1.0 | 510.2 | 12,280 |
| 24 h context | one or both absent | 37,711 | 11 | 2.0 | 12.2 | 1,830 |

## causal_rarity, T2

| question | group | edges | red-team edges | caught | alerts/day | alerts/day to reach half |
|---|---|---:|---:|---:|---:|---:|
| all | all edges | 15,989,193 | 60 | 30.0 | 3,946.2 | 3,886 |
| source | C17693 | 86 | 52 | 28.0 | 2.9 | 2,869 |
| source | other computers | 15,989,107 | 8 | 2.0 | 3,943.3 | 37,687 |
| pair history | never seen before | 35,104 | 7 | 7.0 | 2,340.3 | 2,070 |
| pair history | seen in 1-5 earlier hours | 149,960 | 42 | 23.0 | 1,605.9 | 2,869 |
| pair history | seen in more than 5 | 15,804,129 | 11 | 0.0 | 0.0 | 29,026 |
| 24 h context | both computers active | 15,895,434 | 57 | 29.0 | 3,216.4 | 3,574 |
| 24 h context | one or both absent | 93,759 | 3 | 1.0 | 729.7 | 27,601 |

## multi_source, T2

| question | group | edges | red-team edges | caught | alerts/day | alerts/day to reach half |
|---|---|---:|---:|---:|---:|---:|
| all | all edges | 15,989,193 | 60 | 1.0 | 121.5 | 15,882 |
| source | C17693 | 86 | 52 | 1.0 | 0.1 | 14,089 |
| source | other computers | 15,989,107 | 8 | 0.0 | 121.5 | 45,594 |
| pair history | never seen before | 35,104 | 7 | 0.0 | 30.3 | 6,185 |
| pair history | seen in 1-5 earlier hours | 149,960 | 42 | 1.0 | 28.2 | 15,279 |
| pair history | seen in more than 5 | 15,804,129 | 11 | 0.0 | 63.0 | 40,683 |
| 24 h context | both computers active | 15,895,434 | 57 | 1.0 | 121.5 | 15,862 |
| 24 h context | one or both absent | 93,759 | 3 | 0.0 | 0.0 | 50,810 |

## pair_history, T2

| question | group | edges | red-team edges | caught | alerts/day | alerts/day to reach half |
|---|---|---:|---:|---:|---:|---:|
| all | all edges | 15,989,193 | 60 | 0.0 | 194.2 | 2,077 |
| source | C17693 | 86 | 52 | 0.0 | 0.1 | 1,845 |
| source | other computers | 15,989,107 | 8 | 0.0 | 194.1 | 9,792 |
| pair history | never seen before | 35,104 | 7 | 0.0 | 140.9 | 742 |
| pair history | seen in 1-5 earlier hours | 149,960 | 42 | 0.0 | 35.5 | 1,898 |
| pair history | seen in more than 5 | 15,804,129 | 11 | 0.0 | 17.8 | 12,137 |
| 24 h context | both computers active | 15,895,434 | 57 | 0.0 | 183.0 | 2,034 |
| 24 h context | one or both absent | 93,759 | 3 | 0.0 | 11.2 | 7,446 |
