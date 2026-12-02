
**100,000 passages**

| Index | IoT (512 MB, 1 core) | Pi 4 (4 GB, 4 cores) | Phone (6 GB, 8 cores) |
|---|---|---|---|
| `flat_fp32` | 14.52 ms · 337 MB | 16.56 ms · 338 MB | 11.13 ms · 340 MB |
| `flat_fp16` | 9.58 ms · 191 MB | 10.10 ms · 191 MB | 10.39 ms · 191 MB |
| `flat_int8` | 9.08 ms · 118 MB | 10.36 ms · 118 MB | 14.45 ms · 118 MB |
| `flat_int4` | 15.16 ms · 81 MB | 15.86 ms · 81 MB | 17.33 ms · 81 MB |
| `pq96` | 2.06 ms · 62 MB | 2.11 ms · 62 MB | 2.18 ms · 62 MB |
| `hnsw_fp32` | 0.56 ms · 364 MB | 0.55 ms · 364 MB | 0.54 ms · 364 MB |
| `hnsw_int8` | 0.42 ms · 144 MB | 0.39 ms · 144 MB | 0.39 ms · 144 MB |
| `qhnsw_pq96` | 0.15 ms · 62 MB | 0.16 ms · 62 MB | 0.16 ms · 62 MB |

**1,000,000 passages**

| Index | IoT (512 MB, 1 core) | Pi 4 (4 GB, 4 cores) | Phone (6 GB, 8 cores) |
|---|---|---|---|
| `flat_fp32` | **out of memory (killed)** | 137.75 ms · 2974 MB | 111.89 ms · 2976 MB |
| `flat_fp16` | **out of memory (killed)** | 97.25 ms · 1509 MB | 95.69 ms · 1509 MB |
| `flat_int8` | **out of memory (killed)** | 132.53 ms · 776 MB | 121.97 ms · 777 MB |
| `flat_int4` | 152.96 ms · 410 MB ⚠ >80% RAM | 162.48 ms · 410 MB | 152.42 ms · 411 MB |
| `pq96` | 19.97 ms · 136 MB | 20.51 ms · 136 MB | 19.66 ms · 137 MB |
| `hnsw_fp32` | **out of memory (killed)** | 0.70 ms · 3235 MB | 0.69 ms · 3235 MB |
| `hnsw_int8` | **out of memory (killed)** | 0.53 ms · 1038 MB | 0.49 ms · 1038 MB |
| `qhnsw_pq96` | 0.31 ms · 159 MB | 0.30 ms · 159 MB | 0.30 ms · 159 MB |
