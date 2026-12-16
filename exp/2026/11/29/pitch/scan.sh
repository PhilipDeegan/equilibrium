#!/bin/bash
# torus-knot pitch scan on the doubled torus (r0 60, a 20, R125: integer N 8 held 8 turns to 16k there)
cd /home/p/git/eq/exp/2026/11/29/pitch
run() { p=$1; Q=$2; S=$3; th=$4
  PYTHONPATH=/home/p/git/eq python3 -u knot_cpp.py --p $p --Qt $Q --S $S --a 20 --r0 60 --R 125 --m 0.8 --xi 3.9 \
    --walk_xi --T 13000 --n_plot 13 --recentre 500 --threads $th > knot_p${p}_Q${Q}_S${S}.log 2>&1; }
run 7 2 1 3 & run 9 2 1 3 & run 4 1 2 2 & wait
