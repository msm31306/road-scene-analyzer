# E10 metrics

hardware: macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps

## Setup

Synthetic: 28 real TuSimple frames (frame 1 of every 100th clip of the sorted test split) x motions forward, fast_forward, yaw, shake, combined = 140 sequences of 20 frames with known homographies (exact GT). Real: 10 clips (every 278th test clip, max 10), all 20 frames. Evaluated frame gaps from frame 1: 4, 9, 14, 19 (frames 5, 10, 15, 20). fail = lost or > 10 px off. LK window 21, 3 pyramid levels, FB threshold 1.0 px, ego model homography RANSAC 3.0 px; standard values, not tuned on these data. Arms: lk_fb = LK + forward-backward check; lk_nofb = LK, no forward-backward check; lk_ego_init = LK + FB, initial guess from ego homography; ego_h = ego-motion homography only; const = constant position.

## Synthetic: point-level results per arm (pooled over sequences)

| motion | arm | gap | n | lost | drifted | fail | epe_mean | epe_median |
|---|---|---|---|---|---|---|---|---|
| forward | lk_fb | 4 | 12563 | 0.026 | 0.000 | 0.026 | 0.125 | 0.095 |
| forward | lk_fb | 9 | 10909 | 0.024 | 0.000 | 0.024 | 0.281 | 0.211 |
| forward | lk_fb | 14 | 9592 | 0.022 | 0.000 | 0.022 | 0.449 | 0.335 |
| forward | lk_fb | 19 | 8569 | 0.021 | 0.000 | 0.021 | 0.620 | 0.462 |
| forward | lk_nofb | 4 | 12563 | 0.024 | 0.001 | 0.025 | 0.148 | 0.095 |
| forward | lk_nofb | 9 | 10909 | 0.021 | 0.002 | 0.023 | 0.340 | 0.212 |
| forward | lk_nofb | 14 | 9592 | 0.020 | 0.001 | 0.021 | 0.471 | 0.336 |
| forward | lk_nofb | 19 | 8569 | 0.019 | 0.001 | 0.020 | 0.644 | 0.464 |
| forward | lk_ego_init | 4 | 12563 | 0.025 | 0.000 | 0.026 | 0.125 | 0.095 |
| forward | lk_ego_init | 9 | 10909 | 0.024 | 0.000 | 0.024 | 0.281 | 0.212 |
| forward | lk_ego_init | 14 | 9592 | 0.022 | 0.000 | 0.022 | 0.449 | 0.335 |
| forward | lk_ego_init | 19 | 8569 | 0.021 | 0.000 | 0.021 | 0.620 | 0.463 |
| forward | ego_h | 4 | 12563 | 0.001 | 0.000 | 0.001 | 0.049 | 0.028 |
| forward | ego_h | 9 | 10909 | 0.000 | 0.000 | 0.000 | 0.101 | 0.064 |
| forward | ego_h | 14 | 9592 | 0.000 | 0.000 | 0.000 | 0.147 | 0.098 |
| forward | ego_h | 19 | 8569 | 0.000 | 0.000 | 0.000 | 0.179 | 0.131 |
| forward | const | 4 | 12563 | 0.000 | 0.768 | 0.768 | 18.744 | 17.055 |
| forward | const | 9 | 10909 | 0.000 | 0.914 | 0.914 | 39.458 | 35.938 |
| forward | const | 14 | 9592 | 0.000 | 0.955 | 0.955 | 57.513 | 52.293 |
| forward | const | 19 | 8569 | 0.000 | 0.971 | 0.971 | 73.725 | 67.337 |
| fast_forward | lk_fb | 4 | 9631 | 0.048 | 0.001 | 0.049 | 0.491 | 0.356 |
| fast_forward | lk_fb | 9 | 6598 | 0.043 | 0.001 | 0.044 | 1.077 | 0.888 |
| fast_forward | lk_fb | 14 | 4899 | 0.042 | 0.000 | 0.042 | 1.771 | 1.487 |
| fast_forward | lk_fb | 19 | 3596 | 0.051 | 0.004 | 0.054 | 2.556 | 2.141 |
| fast_forward | lk_nofb | 4 | 9631 | 0.028 | 0.015 | 0.043 | 1.109 | 0.361 |
| fast_forward | lk_nofb | 9 | 6598 | 0.028 | 0.012 | 0.040 | 1.589 | 0.899 |
| fast_forward | lk_nofb | 14 | 4899 | 0.028 | 0.009 | 0.037 | 2.229 | 1.499 |
| fast_forward | lk_nofb | 19 | 3596 | 0.039 | 0.010 | 0.049 | 3.064 | 2.152 |
| fast_forward | lk_ego_init | 4 | 9631 | 0.048 | 0.001 | 0.049 | 0.474 | 0.356 |
| fast_forward | lk_ego_init | 9 | 6598 | 0.043 | 0.001 | 0.044 | 1.077 | 0.888 |
| fast_forward | lk_ego_init | 14 | 4899 | 0.042 | 0.001 | 0.043 | 1.777 | 1.488 |
| fast_forward | lk_ego_init | 19 | 3596 | 0.051 | 0.004 | 0.054 | 2.556 | 2.141 |
| fast_forward | ego_h | 4 | 9631 | 0.000 | 0.000 | 0.000 | 0.146 | 0.097 |
| fast_forward | ego_h | 9 | 6598 | 0.000 | 0.000 | 0.000 | 0.321 | 0.254 |
| fast_forward | ego_h | 14 | 4899 | 0.001 | 0.000 | 0.001 | 0.498 | 0.402 |
| fast_forward | ego_h | 19 | 3596 | 0.001 | 0.000 | 0.001 | 0.674 | 0.520 |
| fast_forward | const | 4 | 9631 | 0.000 | 0.955 | 0.955 | 57.761 | 58.610 |
| fast_forward | const | 9 | 6598 | 0.000 | 0.988 | 0.988 | 110.041 | 113.201 |
| fast_forward | const | 14 | 4899 | 0.000 | 0.995 | 0.995 | 153.742 | 154.972 |
| fast_forward | const | 19 | 3596 | 0.000 | 0.996 | 0.996 | 184.336 | 179.399 |
| yaw | lk_fb | 4 | 13573 | 0.016 | 0.000 | 0.016 | 0.032 | 0.026 |
| yaw | lk_fb | 9 | 13054 | 0.017 | 0.000 | 0.017 | 0.043 | 0.033 |
| yaw | lk_fb | 14 | 12495 | 0.021 | 0.000 | 0.021 | 0.052 | 0.041 |
| yaw | lk_fb | 19 | 11952 | 0.021 | 0.000 | 0.021 | 0.062 | 0.047 |
| yaw | lk_nofb | 4 | 13573 | 0.015 | 0.000 | 0.015 | 0.038 | 0.026 |
| yaw | lk_nofb | 9 | 13054 | 0.016 | 0.001 | 0.017 | 0.054 | 0.033 |
| yaw | lk_nofb | 14 | 12495 | 0.018 | 0.002 | 0.020 | 0.131 | 0.041 |
| yaw | lk_nofb | 19 | 11952 | 0.019 | 0.001 | 0.020 | 0.099 | 0.048 |
| yaw | lk_ego_init | 4 | 13573 | 0.016 | 0.000 | 0.016 | 0.032 | 0.026 |
| yaw | lk_ego_init | 9 | 13054 | 0.017 | 0.000 | 0.017 | 0.043 | 0.033 |
| yaw | lk_ego_init | 14 | 12495 | 0.021 | 0.000 | 0.021 | 0.052 | 0.041 |
| yaw | lk_ego_init | 19 | 11952 | 0.021 | 0.000 | 0.021 | 0.062 | 0.047 |
| yaw | ego_h | 4 | 13573 | 0.000 | 0.000 | 0.000 | 0.014 | 0.008 |
| yaw | ego_h | 9 | 13054 | 0.000 | 0.000 | 0.000 | 0.020 | 0.012 |
| yaw | ego_h | 14 | 12495 | 0.000 | 0.000 | 0.000 | 0.029 | 0.018 |
| yaw | ego_h | 19 | 11952 | 0.000 | 0.000 | 0.000 | 0.035 | 0.024 |
| yaw | const | 4 | 13573 | 0.000 | 1.000 | 1.000 | 36.462 | 38.113 |
| yaw | const | 9 | 13054 | 0.000 | 1.000 | 1.000 | 81.328 | 84.892 |
| yaw | const | 14 | 12495 | 0.000 | 1.000 | 1.000 | 125.420 | 131.184 |
| yaw | const | 19 | 11952 | 0.000 | 1.000 | 1.000 | 168.727 | 177.068 |
| shake | lk_fb | 4 | 13968 | 0.027 | 0.000 | 0.027 | 0.033 | 0.026 |
| shake | lk_fb | 9 | 13966 | 0.037 | 0.000 | 0.037 | 0.036 | 0.027 |
| shake | lk_fb | 14 | 13982 | 0.041 | 0.000 | 0.041 | 0.039 | 0.029 |
| shake | lk_fb | 19 | 13966 | 0.043 | 0.000 | 0.043 | 0.042 | 0.030 |
| shake | lk_nofb | 4 | 13968 | 0.027 | 0.000 | 0.027 | 0.039 | 0.026 |
| shake | lk_nofb | 9 | 13966 | 0.036 | 0.000 | 0.036 | 0.040 | 0.027 |
| shake | lk_nofb | 14 | 13982 | 0.040 | 0.000 | 0.040 | 0.050 | 0.029 |
| shake | lk_nofb | 19 | 13966 | 0.042 | 0.000 | 0.042 | 0.048 | 0.030 |
| shake | lk_ego_init | 4 | 13968 | 0.027 | 0.000 | 0.027 | 0.033 | 0.026 |
| shake | lk_ego_init | 9 | 13966 | 0.037 | 0.000 | 0.037 | 0.036 | 0.027 |
| shake | lk_ego_init | 14 | 13982 | 0.041 | 0.000 | 0.041 | 0.039 | 0.029 |
| shake | lk_ego_init | 19 | 13966 | 0.043 | 0.000 | 0.043 | 0.042 | 0.030 |
| shake | ego_h | 4 | 13968 | 0.000 | 0.000 | 0.000 | 0.017 | 0.008 |
| shake | ego_h | 9 | 13966 | 0.000 | 0.000 | 0.000 | 0.024 | 0.011 |
| shake | ego_h | 14 | 13982 | 0.000 | 0.000 | 0.000 | 0.029 | 0.013 |
| shake | ego_h | 19 | 13966 | 0.000 | 0.000 | 0.000 | 0.027 | 0.015 |
| shake | const | 4 | 13968 | 0.000 | 0.000 | 0.000 | 2.183 | 1.913 |
| shake | const | 9 | 13966 | 0.000 | 0.000 | 0.000 | 2.015 | 1.905 |
| shake | const | 14 | 13982 | 0.000 | 0.000 | 0.000 | 2.253 | 2.025 |
| shake | const | 19 | 13966 | 0.000 | 0.000 | 0.000 | 2.241 | 1.990 |
| combined | lk_fb | 4 | 12244 | 0.030 | 0.000 | 0.030 | 0.149 | 0.111 |
| combined | lk_fb | 9 | 10375 | 0.029 | 0.000 | 0.029 | 0.332 | 0.248 |
| combined | lk_fb | 14 | 8937 | 0.023 | 0.000 | 0.023 | 0.525 | 0.399 |
| combined | lk_fb | 19 | 7877 | 0.022 | 0.000 | 0.023 | 0.723 | 0.553 |
| combined | lk_nofb | 4 | 12244 | 0.027 | 0.002 | 0.029 | 0.212 | 0.111 |
| combined | lk_nofb | 9 | 10375 | 0.023 | 0.003 | 0.027 | 0.417 | 0.250 |
| combined | lk_nofb | 14 | 8937 | 0.019 | 0.002 | 0.021 | 0.573 | 0.400 |
| combined | lk_nofb | 19 | 7877 | 0.017 | 0.003 | 0.020 | 0.867 | 0.555 |
| combined | lk_ego_init | 4 | 12244 | 0.030 | 0.000 | 0.031 | 0.149 | 0.111 |
| combined | lk_ego_init | 9 | 10375 | 0.029 | 0.000 | 0.029 | 0.332 | 0.248 |
| combined | lk_ego_init | 14 | 8937 | 0.023 | 0.000 | 0.023 | 0.522 | 0.398 |
| combined | lk_ego_init | 19 | 7877 | 0.023 | 0.000 | 0.023 | 0.723 | 0.553 |
| combined | ego_h | 4 | 12244 | 0.000 | 0.000 | 0.000 | 0.047 | 0.030 |
| combined | ego_h | 9 | 10375 | 0.000 | 0.000 | 0.000 | 0.113 | 0.074 |
| combined | ego_h | 14 | 8937 | 0.000 | 0.000 | 0.000 | 0.173 | 0.116 |
| combined | ego_h | 19 | 7877 | 0.001 | 0.000 | 0.001 | 0.219 | 0.155 |
| combined | const | 4 | 12244 | 0.000 | 0.907 | 0.907 | 38.302 | 36.760 |
| combined | const | 9 | 10375 | 0.000 | 0.971 | 0.971 | 78.862 | 74.638 |
| combined | const | 14 | 8937 | 0.000 | 0.986 | 0.986 | 113.429 | 108.300 |
| combined | const | 19 | 7877 | 0.000 | 0.991 | 0.991 | 143.063 | 136.695 |


## Synthetic: paired bootstrap over sequences, lk_fb minus other arm (95% BCa CI)

| motion | gap | comparison | metric | mean | low | high | n_units |
|---|---|---|---|---|---|---|---|
| forward | 4 | lk_fb - lk_nofb | fail | 0.001 | 0.000 | 0.002 | 28 |
| forward | 4 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| forward | 4 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.001 | 28 |
| forward | 4 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 28 |
| forward | 4 | lk_fb - ego_h | fail | 0.026 | 0.021 | 0.033 | 28 |
| forward | 4 | lk_fb - ego_h | epe_on_lk | 0.078 | 0.040 | 0.100 | 28 |
| forward | 4 | lk_fb - const | fail | -0.748 | -0.795 | -0.686 | 28 |
| forward | 4 | lk_fb - const | epe_on_lk | -18.707 | -21.232 | -16.362 | 28 |
| forward | 9 | lk_fb - lk_nofb | fail | 0.001 | 0.000 | 0.001 | 28 |
| forward | 9 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| forward | 9 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.001 | 28 |
| forward | 9 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 28 |
| forward | 9 | lk_fb - ego_h | fail | 0.026 | 0.021 | 0.035 | 28 |
| forward | 9 | lk_fb - ego_h | epe_on_lk | 0.190 | 0.134 | 0.238 | 28 |
| forward | 9 | lk_fb - const | fail | -0.894 | -0.913 | -0.867 | 28 |
| forward | 9 | lk_fb - const | epe_on_lk | -40.190 | -45.398 | -35.325 | 28 |
| forward | 14 | lk_fb - lk_nofb | fail | 0.001 | 0.000 | 0.002 | 28 |
| forward | 14 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| forward | 14 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.001 | 28 |
| forward | 14 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 28 |
| forward | 14 | lk_fb - ego_h | fail | 0.024 | 0.020 | 0.029 | 28 |
| forward | 14 | lk_fb - ego_h | epe_on_lk | 0.322 | 0.244 | 0.398 | 28 |
| forward | 14 | lk_fb - const | fail | -0.935 | -0.946 | -0.919 | 28 |
| forward | 14 | lk_fb - const | epe_on_lk | -59.392 | -66.703 | -52.545 | 28 |
| forward | 19 | lk_fb - lk_nofb | fail | 0.001 | 0.000 | 0.001 | 28 |
| forward | 19 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| forward | 19 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.001 | 28 |
| forward | 19 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | -0.000 | 0.000 | 28 |
| forward | 19 | lk_fb - ego_h | fail | 0.023 | 0.019 | 0.030 | 28 |
| forward | 19 | lk_fb - ego_h | epe_on_lk | 0.472 | 0.378 | 0.579 | 28 |
| forward | 19 | lk_fb - const | fail | -0.951 | -0.958 | -0.941 | 28 |
| forward | 19 | lk_fb - const | epe_on_lk | -76.831 | -85.894 | -68.280 | 28 |
| fast_forward | 4 | lk_fb - lk_nofb | fail | 0.008 | 0.004 | 0.017 | 28 |
| fast_forward | 4 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| fast_forward | 4 | lk_fb - lk_ego_init | fail | -0.000 | -0.001 | 0.001 | 28 |
| fast_forward | 4 | lk_fb - lk_ego_init | epe_on_lk | 0.039 | 0.000 | 0.182 | 28 |
| fast_forward | 4 | lk_fb - ego_h | fail | 0.057 | 0.041 | 0.089 | 28 |
| fast_forward | 4 | lk_fb - ego_h | epe_on_lk | 0.373 | 0.300 | 0.512 | 28 |
| fast_forward | 4 | lk_fb - const | fail | -0.901 | -0.918 | -0.874 | 28 |
| fast_forward | 4 | lk_fb - const | epe_on_lk | -57.998 | -63.912 | -53.208 | 28 |
| fast_forward | 9 | lk_fb - lk_nofb | fail | 0.004 | 0.002 | 0.007 | 28 |
| fast_forward | 9 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| fast_forward | 9 | lk_fb - lk_ego_init | fail | -0.000 | -0.001 | 0.000 | 28 |
| fast_forward | 9 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.001 | -0.000 | 28 |
| fast_forward | 9 | lk_fb - ego_h | fail | 0.049 | 0.037 | 0.064 | 28 |
| fast_forward | 9 | lk_fb - ego_h | epe_on_lk | 0.773 | 0.693 | 0.858 | 28 |
| fast_forward | 9 | lk_fb - const | fail | -0.940 | -0.952 | -0.925 | 28 |
| fast_forward | 9 | lk_fb - const | epe_on_lk | -111.602 | -120.377 | -103.608 | 28 |
| fast_forward | 14 | lk_fb - lk_nofb | fail | 0.006 | 0.003 | 0.009 | 28 |
| fast_forward | 14 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| fast_forward | 14 | lk_fb - lk_ego_init | fail | -0.000 | -0.001 | 0.000 | 28 |
| fast_forward | 14 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.001 | -0.000 | 28 |
| fast_forward | 14 | lk_fb - ego_h | fail | 0.042 | 0.033 | 0.052 | 28 |
| fast_forward | 14 | lk_fb - ego_h | epe_on_lk | 1.321 | 1.187 | 1.456 | 28 |
| fast_forward | 14 | lk_fb - const | fail | -0.953 | -0.961 | -0.944 | 28 |
| fast_forward | 14 | lk_fb - const | epe_on_lk | -159.046 | -173.142 | -146.029 | 28 |
| fast_forward | 19 | lk_fb - lk_nofb | fail | 0.005 | 0.002 | 0.010 | 28 |
| fast_forward | 19 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| fast_forward | 19 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| fast_forward | 19 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 28 |
| fast_forward | 19 | lk_fb - ego_h | fail | 0.059 | 0.045 | 0.074 | 28 |
| fast_forward | 19 | lk_fb - ego_h | epe_on_lk | 2.000 | 1.753 | 2.226 | 28 |
| fast_forward | 19 | lk_fb - const | fail | -0.937 | -0.951 | -0.923 | 28 |
| fast_forward | 19 | lk_fb - const | epe_on_lk | -190.923 | -206.847 | -176.233 | 28 |
| yaw | 4 | lk_fb - lk_nofb | fail | 0.000 | 0.000 | 0.001 | 28 |
| yaw | 4 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 4 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 4 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 28 |
| yaw | 4 | lk_fb - ego_h | fail | 0.016 | 0.012 | 0.023 | 28 |
| yaw | 4 | lk_fb - ego_h | epe_on_lk | 0.018 | 0.013 | 0.021 | 28 |
| yaw | 4 | lk_fb - const | fail | -0.984 | -0.988 | -0.977 | 28 |
| yaw | 4 | lk_fb - const | epe_on_lk | -36.571 | -41.353 | -31.372 | 28 |
| yaw | 9 | lk_fb - lk_nofb | fail | 0.001 | 0.000 | 0.003 | 28 |
| yaw | 9 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 9 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 9 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 9 | lk_fb - ego_h | fail | 0.017 | 0.013 | 0.025 | 28 |
| yaw | 9 | lk_fb - ego_h | epe_on_lk | 0.024 | 0.018 | 0.032 | 28 |
| yaw | 9 | lk_fb - const | fail | -0.983 | -0.987 | -0.975 | 28 |
| yaw | 9 | lk_fb - const | epe_on_lk | -82.083 | -92.772 | -70.434 | 28 |
| yaw | 14 | lk_fb - lk_nofb | fail | 0.000 | 0.000 | 0.001 | 28 |
| yaw | 14 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 14 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 14 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 14 | lk_fb - ego_h | fail | 0.021 | 0.016 | 0.033 | 28 |
| yaw | 14 | lk_fb - ego_h | epe_on_lk | 0.023 | 0.009 | 0.031 | 28 |
| yaw | 14 | lk_fb - const | fail | -0.979 | -0.984 | -0.967 | 28 |
| yaw | 14 | lk_fb - const | epe_on_lk | -127.343 | -143.874 | -109.357 | 28 |
| yaw | 19 | lk_fb - lk_nofb | fail | 0.001 | 0.000 | 0.003 | 28 |
| yaw | 19 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 19 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| yaw | 19 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | -0.000 | 0.000 | 28 |
| yaw | 19 | lk_fb - ego_h | fail | 0.021 | 0.016 | 0.028 | 28 |
| yaw | 19 | lk_fb - ego_h | epe_on_lk | 0.028 | 0.015 | 0.036 | 28 |
| yaw | 19 | lk_fb - const | fail | -0.979 | -0.983 | -0.972 | 28 |
| yaw | 19 | lk_fb - const | epe_on_lk | -172.407 | -194.751 | -148.149 | 28 |
| shake | 4 | lk_fb - lk_nofb | fail | 0.000 | 0.000 | 0.001 | 28 |
| shake | 4 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| shake | 4 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| shake | 4 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | -0.000 | 0.000 | 28 |
| shake | 4 | lk_fb - ego_h | fail | 0.028 | 0.022 | 0.036 | 28 |
| shake | 4 | lk_fb - ego_h | epe_on_lk | 0.016 | -0.010 | 0.023 | 28 |
| shake | 4 | lk_fb - const | fail | 0.028 | 0.022 | 0.036 | 28 |
| shake | 4 | lk_fb - const | epe_on_lk | -2.148 | -2.517 | -1.822 | 28 |
| shake | 9 | lk_fb - lk_nofb | fail | 0.001 | 0.000 | 0.002 | 28 |
| shake | 9 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| shake | 9 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| shake | 9 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| shake | 9 | lk_fb - ego_h | fail | 0.037 | 0.029 | 0.046 | 28 |
| shake | 9 | lk_fb - ego_h | epe_on_lk | 0.013 | -0.024 | 0.022 | 28 |
| shake | 9 | lk_fb - const | fail | 0.037 | 0.029 | 0.046 | 28 |
| shake | 9 | lk_fb - const | epe_on_lk | -1.977 | -2.370 | -1.688 | 28 |
| shake | 14 | lk_fb - lk_nofb | fail | 0.001 | 0.001 | 0.002 | 28 |
| shake | 14 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| shake | 14 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| shake | 14 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | -0.000 | 0.000 | 28 |
| shake | 14 | lk_fb - ego_h | fail | 0.041 | 0.033 | 0.052 | 28 |
| shake | 14 | lk_fb - ego_h | epe_on_lk | 0.010 | -0.043 | 0.024 | 28 |
| shake | 14 | lk_fb - const | fail | 0.041 | 0.033 | 0.052 | 28 |
| shake | 14 | lk_fb - const | epe_on_lk | -2.205 | -2.601 | -1.901 | 28 |
| shake | 19 | lk_fb - lk_nofb | fail | 0.001 | 0.001 | 0.003 | 28 |
| shake | 19 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| shake | 19 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 28 |
| shake | 19 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 28 |
| shake | 19 | lk_fb - ego_h | fail | 0.043 | 0.034 | 0.054 | 28 |
| shake | 19 | lk_fb - ego_h | epe_on_lk | 0.016 | -0.013 | 0.024 | 28 |
| shake | 19 | lk_fb - const | fail | 0.043 | 0.034 | 0.054 | 28 |
| shake | 19 | lk_fb - const | epe_on_lk | -2.198 | -2.645 | -1.859 | 28 |
| combined | 4 | lk_fb - lk_nofb | fail | 0.001 | 0.001 | 0.002 | 28 |
| combined | 4 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| combined | 4 | lk_fb - lk_ego_init | fail | -0.000 | -0.001 | 0.000 | 28 |
| combined | 4 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| combined | 4 | lk_fb - ego_h | fail | 0.031 | 0.026 | 0.037 | 28 |
| combined | 4 | lk_fb - ego_h | epe_on_lk | 0.104 | 0.085 | 0.124 | 28 |
| combined | 4 | lk_fb - const | fail | -0.879 | -0.914 | -0.826 | 28 |
| combined | 4 | lk_fb - const | epe_on_lk | -38.186 | -42.868 | -33.215 | 28 |
| combined | 9 | lk_fb - lk_nofb | fail | 0.002 | 0.001 | 0.004 | 28 |
| combined | 9 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| combined | 9 | lk_fb - lk_ego_init | fail | -0.000 | -0.000 | 0.000 | 28 |
| combined | 9 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| combined | 9 | lk_fb - ego_h | fail | 0.030 | 0.024 | 0.038 | 28 |
| combined | 9 | lk_fb - ego_h | epe_on_lk | 0.226 | 0.159 | 0.272 | 28 |
| combined | 9 | lk_fb - const | fail | -0.943 | -0.956 | -0.920 | 28 |
| combined | 9 | lk_fb - const | epe_on_lk | -79.130 | -88.247 | -69.240 | 28 |
| combined | 14 | lk_fb - lk_nofb | fail | 0.002 | 0.001 | 0.003 | 28 |
| combined | 14 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| combined | 14 | lk_fb - lk_ego_init | fail | -0.000 | -0.001 | 0.000 | 28 |
| combined | 14 | lk_fb - lk_ego_init | epe_on_lk | 0.002 | 0.000 | 0.014 | 28 |
| combined | 14 | lk_fb - ego_h | fail | 0.024 | 0.019 | 0.031 | 28 |
| combined | 14 | lk_fb - ego_h | epe_on_lk | 0.358 | 0.273 | 0.429 | 28 |
| combined | 14 | lk_fb - const | fail | -0.964 | -0.972 | -0.951 | 28 |
| combined | 14 | lk_fb - const | epe_on_lk | -114.823 | -127.844 | -100.831 | 28 |
| combined | 19 | lk_fb - lk_nofb | fail | 0.003 | 0.001 | 0.004 | 28 |
| combined | 19 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| combined | 19 | lk_fb - lk_ego_init | fail | -0.000 | -0.001 | 0.000 | 28 |
| combined | 19 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | 0.000 | 0.000 | 28 |
| combined | 19 | lk_fb - ego_h | fail | 0.023 | 0.018 | 0.028 | 28 |
| combined | 19 | lk_fb - ego_h | epe_on_lk | 0.514 | 0.422 | 0.614 | 28 |
| combined | 19 | lk_fb - const | fail | -0.969 | -0.975 | -0.960 | 28 |
| combined | 19 | lk_fb - const | epe_on_lk | -144.583 | -161.389 | -127.200 | 28 |


## Synthetic: points the FB check kept that still drifted at the last gap (aliasing-like failures FB cannot see)

| motion | tracked_at_last_gap | drifted_but_fb_kept | of_which_on_lane_paint |
|---|---|---|---|
| forward | 8392 | 0 | 0 |
| fast_forward | 3414 | 13 | 9 |
| yaw | 11703 | 1 | 1 |
| shake | 13363 | 0 | 0 |
| combined | 7700 | 1 | 1 |


## Real clips: per clip

| clip | n_pairs | n_point_steps | kept_frac | fb_median | fb_p90 | fb_over_thr | lk_fail_frac | survival_19 | redetect_events | ego_inlier_frac | res_median_in_box | res_median_road | res_median_offroad | n_in_box | n_road | n_offroad | outward_frac | foe_x | foe_y | ego_inconsistent_road | kept_moving_vehicle | fail_left_frame | fail_on_vehicle | fail_occluded_by_vehicle | fail_large_motion_or_blur | fail_low_texture | fail_other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0530_1492626047222176976_0 | 19 | 6512 | 0.963 | 0.007 | 0.062 | 0.014 | 0.023 | 0.516 | 0 | 0.892 | 2.179 | 0.697 | 6.676 | 1112 | 1616 | 3542 | 0.964 | 447.990 | 227.951 | 297 | 578 | 156 | 2 | 0 | 28 | 0 | 56 |
| 0530_1492627847264792356_0 | 19 | 6740 | 0.518 | 0.211 | 48.087 | 0.411 | 0.120 | 0.136 | 6 | 0.801 | 0.434 | 0.733 | 2.315 | 37 | 2183 | 1271 | 0.911 | 640.557 | 273.664 | 582 | 0 | 1818 | 0 | 0 | 1405 | 4 | 22 |
| 0530_1492630090472339216_0 | 19 | 6026 | 0.956 | 0.006 | 0.112 | 0.022 | 0.023 | 0.464 | 0 | 0.816 | nan | 0.938 | 3.760 | 0 | 1947 | 3811 | 0.975 | 1062.724 | 201.842 | 521 | 0 | 161 | 0 | 0 | 65 | 0 | 42 |
| 0530_1492634887689149786_0 | 19 | 6858 | 0.968 | 0.003 | 0.044 | 0.007 | 0.025 | 0.566 | 0 | 0.752 | 1.620 | 1.113 | 4.176 | 131 | 1082 | 5428 | 0.973 | 911.717 | 190.773 | 348 | 45 | 174 | 0 | 0 | 13 | 0 | 30 |
| 0530_1492638561944067468_0 | 19 | 4453 | 0.924 | 0.010 | 0.121 | 0.031 | 0.046 | 0.326 | 0 | 0.899 | 2.965 | 0.444 | 12.848 | 1100 | 745 | 2271 | 0.858 | 931.139 | 172.816 | 91 | 807 | 245 | 9 | 0 | 68 | 1 | 14 |
| 0531_1492628850321379797 | 19 | 5796 | 0.956 | 0.005 | 0.037 | 0.026 | 0.019 | 0.486 | 0 | 0.960 | 1.212 | 0.428 | 2.611 | 278 | 1062 | 4199 | 0.991 | 821.044 | 189.885 | 97 | 52 | 159 | 0 | 0 | 94 | 0 | 4 |
| 0531_1492637313530668555 | 19 | 4956 | 0.841 | 0.013 | 0.773 | 0.098 | 0.067 | 0.282 | 1 | 0.906 | 8.189 | 0.545 | 1.929 | 1583 | 1450 | 1137 | 0.899 | 666.643 | 220.125 | 209 | 1119 | 495 | 17 | 1 | 271 | 0 | 2 |
| 0531_1492729680305230439 | 19 | 5432 | 0.864 | 0.014 | 0.973 | 0.099 | 0.042 | 0.234 | 1 | 0.811 | 3.967 | 0.622 | 9.652 | 903 | 614 | 3175 | 0.900 | 686.714 | 293.508 | 151 | 598 | 404 | 38 | 4 | 253 | 1 | 40 |
| 0601_1494453269704435488 | 19 | 6732 | 0.968 | 0.005 | 0.086 | 0.008 | 0.024 | 0.572 | 0 | 0.858 | 2.430 | 0.700 | 18.432 | 798 | 478 | 5242 | 0.915 | 658.247 | 295.541 | 82 | 478 | 169 | 1 | 0 | 27 | 2 | 15 |
| 0601_1495058685574423476 | 19 | 4434 | 0.923 | 0.010 | 0.132 | 0.047 | 0.032 | 0.316 | 0 | 0.725 | 2.467 | 1.159 | 7.282 | 1500 | 1143 | 1449 | 0.826 | 704.685 | 309.958 | 426 | 880 | 147 | 23 | 5 | 64 | 0 | 103 |


## Real clips: pooled forward-backward error (px, all LK point steps that converged)

| n | median | p90 | p99 | frac_over_thr |
|---|---|---|---|---|
| 55499 | 0.008 | 0.314 | 72.907 | 0.076 |


## Real clips: bootstrap CIs over clips

| quantity | mean | low | high | n_clips |
|---|---|---|---|---|
| per-clip median FB error (px) | 0.028 | 0.007 | 0.109 | 10 |
| kept fraction per frame pair | 0.888 | 0.736 | 0.939 | 10 |
| frame-1 corners alive at frame 20 | 0.390 | 0.296 | 0.474 | 10 |
| ego homography inlier fraction | 0.842 | 0.797 | 0.885 | 10 |
| road vectors pointing away from the VP | 0.921 | 0.887 | 0.951 | 10 |
| median ego residual, road points outside boxes (px) | 0.738 | 0.605 | 0.912 | 10 |
| median ego residual, above the road (px) | 6.968 | 4.469 | 10.934 | 10 |
| median ego residual in vehicle boxes - road (px) | 2.113 | 1.098 | 4.267 | 9 |


## Real clips: causes of lost points (rule cascade, rsa.flow.classify_failures)

| category | count | share |
|---|---|---|
| left_frame | 3928 | 0.590 |
| on_vehicle | 90 | 0.014 |
| occluded_by_vehicle | 10 | 0.002 |
| large_motion_or_blur | 2288 | 0.344 |
| low_texture | 8 | 0.001 |
| other | 328 | 0.049 |


## Real clips: kept vectors the ego model does not explain

| kept_vector_type | count |
|---|---|
| inside a vehicle box, ego residual > residual_thr_px (moving car: tracked, not ego motion) | 4557 |
| road (below horizon + margin), outside boxes, ego residual > residual_thr_px (off-plane parallax, e.g. barriers, or a wrong match such as dash aliasing) | 2804 |


## Manual labels (clicked points, tools/label_points.py)

| arm | gap | n | lost | drifted | fail | epe_mean | epe_median |
|---|---|---|---|---|---|---|---|
| lk_fb | 4 | 80 | 0.025 | 0.050 | 0.075 | 4.063 | 1.448 |
| lk_fb | 9 | 72 | 0.028 | 0.056 | 0.083 | 9.649 | 1.684 |
| lk_fb | 14 | 72 | 0.042 | 0.153 | 0.194 | 11.977 | 1.777 |
| lk_fb | 19 | 72 | 0.056 | 0.139 | 0.194 | 14.691 | 1.996 |
| lk_nofb | 4 | 80 | 0.013 | 0.050 | 0.062 | 4.058 | 1.452 |
| lk_nofb | 9 | 72 | 0.014 | 0.056 | 0.069 | 9.588 | 1.694 |
| lk_nofb | 14 | 72 | 0.028 | 0.167 | 0.194 | 11.988 | 1.791 |
| lk_nofb | 19 | 72 | 0.042 | 0.153 | 0.194 | 14.890 | 2.003 |
| lk_ego_init | 4 | 80 | 0.025 | 0.050 | 0.075 | 4.063 | 1.448 |
| lk_ego_init | 9 | 72 | 0.028 | 0.056 | 0.083 | 9.649 | 1.684 |
| lk_ego_init | 14 | 72 | 0.042 | 0.153 | 0.194 | 11.977 | 1.778 |
| lk_ego_init | 19 | 72 | 0.056 | 0.139 | 0.194 | 14.691 | 1.995 |
| ego_h | 4 | 80 | 0.013 | 0.312 | 0.325 | 21.186 | 8.736 |
| ego_h | 9 | 72 | 0.014 | 0.625 | 0.639 | 23.124 | 16.233 |
| ego_h | 14 | 72 | 0.028 | 0.722 | 0.750 | 31.780 | 24.437 |
| ego_h | 19 | 72 | 0.042 | 0.764 | 0.806 | 40.882 | 32.920 |
| const | 4 | 80 | 0.000 | 0.525 | 0.525 | 12.623 | 11.113 |
| const | 9 | 72 | 0.000 | 0.625 | 0.625 | 23.591 | 12.649 |
| const | 14 | 72 | 0.000 | 0.694 | 0.694 | 37.078 | 13.892 |
| const | 19 | 72 | 0.000 | 0.847 | 0.847 | 55.494 | 28.377 |


## Manual labels: paired bootstrap over clips, lk_fb minus other arm

| gap | comparison | metric | mean | low | high | n_units |
|---|---|---|---|---|---|---|
| 4 | lk_fb - lk_nofb | fail | 0.013 | 0.000 | 0.054 | 10 |
| 4 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 10 |
| 4 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 10 |
| 4 | lk_fb - lk_ego_init | epe_on_lk | 0.000 | -0.000 | 0.000 | 10 |
| 4 | lk_fb - ego_h | fail | -0.250 | -0.550 | -0.050 | 10 |
| 4 | lk_fb - ego_h | epe_on_lk | -16.902 | -60.158 | -4.100 | 10 |
| 4 | lk_fb - const | fail | -0.450 | -0.762 | -0.138 | 10 |
| 4 | lk_fb - const | epe_on_lk | -7.890 | -16.515 | 0.773 | 10 |
| 9 | lk_fb - lk_nofb | fail | 0.014 | 0.000 | 0.056 | 9 |
| 9 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 9 |
| 9 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 9 |
| 9 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | -0.000 | 9 |
| 9 | lk_fb - ego_h | fail | -0.556 | -0.861 | -0.236 | 9 |
| 9 | lk_fb - ego_h | epe_on_lk | -13.346 | -24.464 | -6.341 | 9 |
| 9 | lk_fb - const | fail | -0.542 | -0.847 | -0.222 | 9 |
| 9 | lk_fb - const | epe_on_lk | -12.274 | -35.558 | 10.373 | 9 |
| 14 | lk_fb - lk_nofb | fail | 0.000 | 0.000 | 0.000 | 9 |
| 14 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 9 |
| 14 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 9 |
| 14 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 9 |
| 14 | lk_fb - ego_h | fail | -0.556 | -0.889 | -0.222 | 9 |
| 14 | lk_fb - ego_h | epe_on_lk | -19.123 | -40.726 | -9.632 | 9 |
| 14 | lk_fb - const | fail | -0.500 | -0.806 | -0.222 | 9 |
| 14 | lk_fb - const | epe_on_lk | -21.641 | -67.829 | 9.647 | 9 |
| 19 | lk_fb - lk_nofb | fail | 0.000 | 0.000 | 0.000 | 9 |
| 19 | lk_fb - lk_nofb | epe_on_lk | 0.000 | 0.000 | 0.000 | 9 |
| 19 | lk_fb - lk_ego_init | fail | 0.000 | 0.000 | 0.000 | 9 |
| 19 | lk_fb - lk_ego_init | epe_on_lk | -0.000 | -0.000 | 0.000 | 9 |
| 19 | lk_fb - ego_h | fail | -0.611 | -0.889 | -0.306 | 9 |
| 19 | lk_fb - ego_h | epe_on_lk | -23.621 | -55.972 | -4.837 | 9 |
| 19 | lk_fb - const | fail | -0.653 | -0.889 | -0.333 | 9 |
| 19 | lk_fb - const | epe_on_lk | -35.824 | -112.897 | 3.344 | 9 |

