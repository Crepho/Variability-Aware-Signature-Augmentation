# Data access and input layout

Both datasets require applications to their providers. Keep licensed data outside the repository and supply the dataset root with `--data`. No signature trajectories, biometric embeddings or model weights are distributed here.

## MSDS

Use the [MSDS project](https://github.com/HCIILAB/MSDS) of HCIILAB. Complete both agreements and submit them through the application portal linked under Usage & Download. Use online signatures from both sessions. Exclude token digit strings and images.

The default root is `data/msds`. Example paths relative to the root are `session1/0/series/g_0_0.txt` and `session2/401/series/f_401_9.txt`. Writer indices are 0–401 and signature indices are 0–9 per class per session. Skip the header and read x, y, pressure and timestamp from the first four whitespace-separated columns. Each file needs at least three points.

## DeepSignDB, MCYT subset

See [BiDA Lab's DeepSignDB instructions and license](https://github.com/BiDAlab/DeepSignDB). Follow the provider's license and email process. Obtain both development and evaluation partitions. Use only MCYT stylus signatures. The entry point expects the DeepSignDB text representation, not the standalone MCYT binary format.

Under `data/mcyt` or the specified root, provide `Development/` with 230 writers and `Evaluation/` with 100. Keep globally distinct writer IDs across partitions. Each writer must have 25 genuine and 25 skilled samples. The parser accepts names beginning with u, numeric writer ID, underscore, g or s and a numeric sample ID, optionally separated by an underscore or hyphen. For example, `u0001_g_01.txt` and `u0001_s01.txt` illustrate the syntax. It sorts IDs numerically. Check that the sample number follows the class code in your release. Duplicate IDs are rejected. Isolate MCYT before running the command.

The reader skips one header and follows the source conversion to integers for x, y, timestamp and the last column (pressure). Compare these fields and ordering with your copy before a full run. The original cache builder used filesystem enumeration. It did not preserve a manifest, so historical file order cannot be certified.

## Writer partition

Positions below are zero-based and inclusive within each benchmark. MCYT positions concatenate the sorted development and evaluation lists.

| Dataset | CNN development | Auxiliary | Evaluation | CNN training / validation per class per session |
|---|---|---|---|---|
| MSDS | 0–101 | 102–201 | 202–401 | first 8 / last 2 |
| MCYT | 0–129 | 130–229 | 230–329 | first 20 / last 5 |

For each held-out writer and session, enroll the first r genuine signatures, then test on the remaining genuine signatures and all skilled forgeries. Test counts are 10−r and 10 on MSDS, 25−r and 25 on MCYT. The DeepSignDB comparison-list experiment uses a different protocol and is excluded.
