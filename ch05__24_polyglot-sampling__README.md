# Polyglot Sampling: One Algorithm in Many Languages

The same small algorithm, written in 20 programming languages: temperature softmax, then top-k (k=4), then top-p (p=0.9, nucleus) on the logits `[2.0, 1.0, 0.1, -1.0, 0.5, 3.0]`. Every program prints the six resulting probabilities with six decimals, and all must produce exactly the line in [`expected_output.txt`](ch05__24_polyglot-sampling__expected_output.txt):

```
0.244728 0.090031 0.000000 0.000000 0.000000 0.665241
```

This reference output is also checked against the NumPy implementation in [20_sampling-strategies](ch05__20_sampling-strategies__README.md).

## Status

| Language | Folder | Status |
|---|---|---|
| Python | `languages/python` | **Verified** (reference) |
| C | `languages/c` | **Verified** (gcc) |
| C++ | `languages/cpp` | **Verified** (g++, C++17) |
| Java | `languages/java` | **Verified** (OpenJDK 21, `java Sample.java`) |
| JavaScript | `languages/javascript` | **Verified** (Node 22) |
| TypeScript | `languages/typescript` | **Verified** (`tsc` then Node) |
| Perl | `languages/perl` | **Verified** |
| awk | `languages/awk` | **Verified** |
| Go, Rust, Ruby, PHP, Lua, Julia, R, Kotlin, Swift, C#, Dart, Scala | `languages_unverified/*` | **Not run**: the toolchains were not available where these were written, so they are untested ports. They follow the same algorithm line by line and may need small fixes. |

"Verified" means the program was compiled/run and its output matched `expected_output.txt` exactly. The twelve unverified ports are provided as a starting point; please run them yourself with `run_all.py`.

## Run

```bash
python run_all.py                 # runs every language whose toolchain is installed, skips the rest
python run_all.py --verbose       # print actual vs. expected output on failures
python run_all.py --require c,cpp # treat these as mandatory
pytest tests.py
```

Per-language commands are listed at the top of each source file. This does not cover "all" programming languages; add a new folder and one entry in `LANGS` in `run_all.py` to contribute another.
