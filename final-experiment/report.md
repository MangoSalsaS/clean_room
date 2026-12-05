# Rooms with 1–5 garments

All methods use the same 200 unseen scenes, 40 at each item count, and a 512-action limit. Checkpoint selection uses separate validation episodes. Training covers the complete appearance catalog.

| Method | Full-room completion (95% CI) | Correctly stored | Rejected actions | Mean inference ms |
|---|---:|---:|---:|---:|
| imitation | 3.5% (1.7%–7.0%) | 24.2% | 53.8% | 4.02 |
| ppo | 23.0% (17.7%–29.3%) | 58.2% | 10.8% | 3.98 |
| dagger | 21.0% (15.9%–27.2%) | 50.0% | 7.0% | 3.94 |
| smolvlm-42 | 1.5% (0.5%–4.3%) | 23.8% | 82.3% | 96.42 |
| smolvlm-43 | 3.0% (1.4%–6.4%) | 28.7% | 79.4% | 97.43 |
| smolvlm-44 | 3.5% (1.7%–7.0%) | 25.3% | 82.1% | 96.60 |

| Method | Items | Episodes | Full-room completion | Correctly stored | Steps per success |
|---|---:|---:|---:|---:|---:|
| imitation | 1 | 40 | 5.0% | 15.0% | 21.5 |
| imitation | 2 | 40 | 7.5% | 27.5% | 36.0 |
| imitation | 3 | 40 | 2.5% | 20.8% | 61.0 |
| imitation | 4 | 40 | 2.5% | 23.1% | 79.0 |
| imitation | 5 | 40 | 0.0% | 27.5% | — |
| ppo | 1 | 40 | 25.0% | 47.5% | 31.4 |
| ppo | 2 | 40 | 32.5% | 61.3% | 51.76923076923077 |
| ppo | 3 | 40 | 25.0% | 60.8% | 78.2 |
| ppo | 4 | 40 | 25.0% | 57.5% | 108.1 |
| ppo | 5 | 40 | 7.5% | 58.0% | 127.66666666666667 |
| dagger | 1 | 40 | 47.5% | 65.0% | 30.157894736842106 |
| dagger | 2 | 40 | 30.0% | 68.8% | 74.83333333333333 |
| dagger | 3 | 40 | 15.0% | 59.2% | 115.33333333333333 |
| dagger | 4 | 40 | 12.5% | 45.6% | 128.4 |
| dagger | 5 | 40 | 0.0% | 37.5% | — |
| smolvlm-42 | 1 | 40 | 2.5% | 15.0% | 23.0 |
| smolvlm-42 | 2 | 40 | 2.5% | 21.2% | 40.0 |
| smolvlm-42 | 3 | 40 | 2.5% | 20.0% | 43.0 |
| smolvlm-42 | 4 | 40 | 0.0% | 28.1% | — |
| smolvlm-42 | 5 | 40 | 0.0% | 25.5% | — |
| smolvlm-43 | 1 | 40 | 5.0% | 20.0% | 19.0 |
| smolvlm-43 | 2 | 40 | 7.5% | 26.2% | 32.0 |
| smolvlm-43 | 3 | 40 | 2.5% | 25.0% | 50.0 |
| smolvlm-43 | 4 | 40 | 0.0% | 34.4% | — |
| smolvlm-43 | 5 | 40 | 0.0% | 29.0% | — |
| smolvlm-44 | 1 | 40 | 12.5% | 27.5% | 17.0 |
| smolvlm-44 | 2 | 40 | 5.0% | 25.0% | 39.5 |
| smolvlm-44 | 3 | 40 | 0.0% | 24.2% | — |
| smolvlm-44 | 4 | 40 | 0.0% | 21.9% | — |
| smolvlm-44 | 5 | 40 | 0.0% | 28.5% | — |
