#!/bin/bash
# Short DA-QD vs MAP-Elites comparison on the hexapod omni-directional task (CPU only).
# DEMO_EVALS: real-evaluation budget per method (default 500); DEMO_CORES: worker processes (default 8);
# DEMO_OUT: output directory (default: a new temporary directory).
set -u
cd "$(dirname "$0")/.." || exit 1
EVALS=${DEMO_EVALS:-500}
CORES=${DEMO_CORES:-8}
OUT=${DEMO_OUT:-$(mktemp -d)}
mkdir -p "$OUT/daqd" "$OUT/me"
echo "[demo] RobotDART/DART check"
python3 -c "import RobotDART as rd, dartpy; print('[demo] RobotDART and dartpy import ok')" || { echo "[demo] RESULT: FAIL"; exit 1; }
echo "[demo] DA-QD, $EVALS real evaluations, $CORES cores -> $OUT/daqd"
python3 -u docker/run_qd.py daqd --num_cores "$CORES" --log_dir "$OUT/daqd" --dump_period 1000000 \
    --max_evals "$EVALS" > "$OUT/daqd/stdout.txt" 2>&1
rc1=$?
tail -n 3 "$OUT/daqd/stdout.txt"
echo "[demo] MAP-Elites, $EVALS real evaluations -> $OUT/me"
python3 -u docker/run_qd.py me --num_cores "$CORES" --log_dir "$OUT/me" --dump_period 1000000 \
    --max_evals "$EVALS" > "$OUT/me/stdout.txt" 2>&1
rc2=$?
tail -n 3 "$OUT/me/stdout.txt"
if [ $rc1 -ne 0 ] || [ $rc2 -ne 0 ] || [ ! -s "$OUT/daqd/log_file.dat" ] || [ ! -s "$OUT/me/log_file.dat" ]; then
    echo "[demo] RESULT: FAIL (daqd rc=$rc1, me rc=$rc2)"
    exit 1
fi
python3 docker/compare.py "$OUT/daqd" "$OUT/me" || { echo "[demo] RESULT: FAIL"; exit 1; }
echo "[demo] RESULT: PASS"
