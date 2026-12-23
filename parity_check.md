# PREFILL PARITY: 
- Criteria: Top20 must be at least 18/20 and KL < 0.060. Example verdict below:

=== golden comparison (aligned by ID, all 20 entries) ===
id=  1596  gold=-0.131304  ours=-0.068475  delta=+0.06283  rank=  0      'We'
id=  1421  gold=-2.236172  ours=-3.268840  delta=-1.03267  rank=  1      'User'
id= 77264  gold=-5.046459  ours=-5.402185  delta=-0.35573  rank=  3      'Hmm'
id=   760  gold=-5.249029  ours=-3.969634  delta=+1.27939  rank=  2      'The'
id= 90700  gold=-5.996677  ours=-6.191630  delta=-0.19495  rank=  4      'Thinking'
id= 31248  gold=-7.599081  ours=-6.940843  delta=+0.65824  rank=  5      'Okay'
id= 15893  gold=-8.192230  ours=-8.843364  delta=-0.65113  rank=  8      'Simple'
id= 22916  gold=-8.586409  ours=-9.314087  delta=-0.72768  rank= 11      'Need'
id=  7730  gold=-9.386726  ours=-8.926326  delta=+0.46040  rank=  9      'Our'
id=  9658  gold=-9.533579  ours=-8.692795  delta=+0.84078  rank=  7      'Just'
id=  8160  gold=-9.685052  ours=-8.681092  delta=+1.00396  rank=  6      'Here'
id=  3793  gold=-9.744208  ours=-10.515416  delta=-0.77121  rank= 17      'OK'
id=    40  gold=-10.077901  ours=-9.954740  delta=+0.12316  rank= 13      'I'
id= 11245  gold=-10.078453  ours=-10.101873  delta=-0.02342  rank= 14      'Ok'
id= 12675  gold=-10.265961  ours=-11.892810  delta=-1.62685  rank= 34 OUT  'Hi'
id=  2244  gold=-10.797649  ours=-11.824178  delta=-1.02653  rank= 31 OUT  'System'
id= 14773  gold=-10.897702  ours=-10.683654  delta=+0.21405  rank= 19      'Good'
id= 31391  gold=-10.914739  ours=-10.264936  delta=+0.64980  rank= 16      'Got'
id= 97237  gold=-10.972690  ours=-9.298648  delta=+1.67404  rank= 10      'çĶ¨æĪ·'
id= 63611  gold=-11.034626  ours=-9.727802  delta=+1.30682  rank= 12      'Nous'
=== verdict ===
top1            = id 1596 'We'  -> MATCH
top1 margin     = 3.200365  (gold 2.104868)
top20 overlap   = 18/20
logprob RMS(20) = 0.879616
linear fit      : ours = 0.9483*gold -0.3374   R2=0.9164  resid RMS=0.860738
KL(gold||ours)  = 0.051190 nats   over 99.9440% of gold mass
band            : Strata-vs-llama.cpp 0.022 | llama.cpp CPU-vs-GPU 0.058
PARITY: PASS  (gate: top1 match, mass > 99%, KL < 0.060)


# DECODE PARITY:
- Criteria: All ids must match.

32 greedy ids: 
1596 1144 4087 1156 579 3296 25 328 623 799 11316 11 1204 1599 5879 10322 1503 279 17593 2426 7285 2302 11173 1788 13901 220 18 15 2942 13 14235 4087