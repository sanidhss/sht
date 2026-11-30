# try26 unblinded ceiling vs blinded (pool_v1, seed-ensembled)

```
                                             eval_node        drug  n_models unblinded_rank_pool  best_model_rank  worst_model_rank  blinded_rank_pool pool_gain  blinded_reliable
                                           tyrosinemia  nitisinone         8                   1              1.0               6.0              566.0     565.0              True
                                       Gaucher disease  eliglustat         9                   4              3.0               5.0              204.0     200.0              True
                                 ATTRV122I amyloidosis   tafamidis         9                   5              2.0               9.0              155.0     150.0             False
                                       Gaucher disease   miglustat         9                  15             12.0              25.0               10.0      -5.0              True
                                         Fabry disease  migalastat         9                  18              6.0              21.0              118.0     100.0              True
                                       cystic fibrosis elexacaftor         9                  59             38.0              64.0              264.0     205.0             False
                                       cystic fibrosis  lumacaftor         9                  63             40.0              73.0              289.0     226.0             False
                                       cystic fibrosis  tezacaftor         9                  66             42.0              74.0              302.0     236.0             False
                                       cystic fibrosis   ivacaftor         9                  67             43.0              80.0              324.0     257.0             False
                  malignant hyperthermia of anesthesia  dantrolene         9                  68             53.0              85.0               29.0     -39.0             False
               exercise-induced malignant hyperthermia  dantrolene         9                 208            106.0             325.0               11.0    -197.0              True
                                 systemic mastocytosis midostaurin         6                 410            331.0             504.0              976.0     566.0             False
chronic eosinophilic leukemia, not otherwise specified    imatinib         7                 467            418.0             504.0              804.0     337.0             False
                         chronic eosinophilic leukemia    imatinib         9                 487            424.0             544.0              839.0     352.0             False
                                       phenylketonuria sapropterin         8                 754            729.0             806.0              211.0    -543.0             False
    nephrogenic syndrome of inappropriate antidiuresis   tolvaptan         9                <NA>              NaN               NaN                NaN      <NA>             False
```

## Per-model unblinded ranks (pool_v1)

```
model                                                                 cel     cf  fabry  gaucher     mh   nsiad    pku     sm    ttr   tyr1
eval_node                                              drug                                                                                
ATTRV122I amyloidosis                                  tafamidis      5.0    2.0    2.0      4.0    9.0     5.0    7.0    6.0  155.0    7.0
Fabry disease                                          migalastat     8.0    6.0  118.0     15.0    7.0    18.0   18.0   21.0   18.0   20.0
Gaucher disease                                        eliglustat     5.0    3.0    3.0    204.0    5.0     5.0    3.0    4.0    5.0    3.0
                                                       miglustat     16.0   13.0   22.0     10.0   15.0    19.0   13.0   25.0   12.0   13.0
chronic eosinophilic leukemia                          imatinib     839.0  516.0  463.0    544.0  487.0   463.0  488.0  424.0  507.0  470.0
chronic eosinophilic leukemia, not otherwise specified imatinib     804.0  504.0  460.0    633.0  485.0   461.0  486.0  418.0  573.0  467.0
cystic fibrosis                                        elexacaftor   62.0  264.0   63.0     59.0   64.0    49.0   42.0   53.0   38.0   60.0
                                                       ivacaftor     71.0  324.0   80.0     75.0   73.0    55.0   47.0   59.0   43.0   67.0
                                                       lumacaftor    68.0  289.0   73.0     68.0   68.0    52.0   46.0   56.0   40.0   63.0
                                                       tezacaftor    70.0  302.0   74.0     67.0   70.0    51.0   48.0   58.0   42.0   66.0
exercise-induced malignant hyperthermia                dantrolene   325.0  208.0  163.0    301.0   11.0   106.0  273.0  157.0  232.0  179.0
malignant hyperthermia of anesthesia                   dantrolene    70.0   67.0   64.0     72.0   29.0    53.0   85.0   70.0   68.0   61.0
phenylketonuria                                        sapropterin  781.0  750.0  806.0    784.0  742.0  1091.0  211.0  759.0  735.0  729.0
systemic mastocytosis                                  midostaurin  411.0  668.0  331.0    361.0  506.0   504.0  460.0  976.0  540.0  410.0
tyrosinemia                                            nitisinone     1.0    1.0  198.0      6.0    2.0     1.0    2.0    1.0    1.0  566.0
```
