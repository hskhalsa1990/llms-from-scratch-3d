# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Bonus: run every language implementation that has a toolchain installed and
# compare its output with expected_output.txt.
#
#   python run_all.py                  # run whatever is installed, skip the rest
#   python run_all.py --require c,cpp  # fail if these are not installed/passing
#   python run_all.py --verbose        # also print the actual output on failure

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = (HERE / "expected_output.txt").read_text().strip()

# name, folder, tool needed, command template ({d}=source folder, {t}=temp dir)
LANGS = [
    ("python", "languages", "python3", ["python3", "{d}/python/sample.py"]),
    ("c", "languages", "gcc", ["sh", "-c", "gcc {d}/c/sample.c -o {t}/c_out -lm && {t}/c_out"]),
    ("cpp", "languages", "g++", ["sh", "-c", "g++ -std=c++17 {d}/cpp/sample.cpp -o {t}/cpp_out && {t}/cpp_out"]),
    ("java", "languages", "java", ["java", "{d}/java/Sample.java"]),
    ("javascript", "languages", "node", ["node", "{d}/javascript/sample.js"]),
    ("typescript", "languages", "tsc",
     ["sh", "-c", "tsc {d}/typescript/sample.ts --target es2020 --lib es2020,dom --outDir {t}/ts && node {t}/ts/sample.js"]),
    ("perl", "languages", "perl", ["perl", "{d}/perl/sample.pl"]),
    ("awk", "languages", "awk", ["awk", "-f", "{d}/awk/sample.awk"]),
    # Written but never executed by the author's environment: they will run here if you have the toolchain.
    ("go", "languages_unverified", "go", ["go", "run", "{d}/go/sample.go"]),
    ("rust", "languages_unverified", "rustc", ["sh", "-c", "rustc {d}/rust/sample.rs -o {t}/rs_out && {t}/rs_out"]),
    ("ruby", "languages_unverified", "ruby", ["ruby", "{d}/ruby/sample.rb"]),
    ("php", "languages_unverified", "php", ["php", "{d}/php/sample.php"]),
    ("lua", "languages_unverified", "lua", ["lua", "{d}/lua/sample.lua"]),
    ("julia", "languages_unverified", "julia", ["julia", "{d}/julia/sample.jl"]),
    ("r", "languages_unverified", "Rscript", ["Rscript", "{d}/r/sample.R"]),
    ("kotlin", "languages_unverified", "kotlinc",
     ["sh", "-c", "kotlinc {d}/kotlin/sample.kt -include-runtime -d {t}/k.jar && java -jar {t}/k.jar"]),
    ("swift", "languages_unverified", "swiftc", ["sh", "-c", "swiftc {d}/swift/sample.swift -o {t}/sw_out && {t}/sw_out"]),
    ("csharp", "languages_unverified", "dotnet", ["dotnet", "run", "--project", "{d}/csharp"]),
    ("dart", "languages_unverified", "dart", ["dart", "run", "{d}/dart/sample.dart"]),
    ("scala", "languages_unverified", "scala-cli", ["scala-cli", "run", "{d}/scala/sample.scala"]),
]


def run_one(folder, tool, cmd):
    if shutil.which(tool) is None:
        return "SKIP", ""
    with tempfile.TemporaryDirectory() as tmp:
        d = str(HERE / folder)
        full = [part.replace("{d}", d).replace("{t}", tmp) for part in cmd]
        try:
            r = subprocess.run(full, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return "FAIL", "timeout"
    out = r.stdout.strip().splitlines()[-1].strip() if r.stdout.strip() else ""
    if r.returncode == 0 and out == EXPECTED:
        return "PASS", out
    return "FAIL", out or r.stderr.strip()[:300]


def main():
    args = sys.argv[1:]
    verbose = "--verbose" in args
    required = set()
    if "--require" in args:
        required = set(args[args.index("--require") + 1].split(","))
    failed = []
    for name, folder, tool, cmd in LANGS:
        status, detail = run_one(folder, tool, cmd)
        tag = "" if folder == "languages" else "  (unverified port)"
        print(f"{name:>11}: {status}{tag}")
        if status == "FAIL" and verbose:
            print(f"             got: {detail}\n             exp: {EXPECTED}")
        if status == "FAIL" or (status == "SKIP" and name in required):
            failed.append(name)
    print(f"\nexpected: {EXPECTED}")
    if failed:
        print("problems:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
