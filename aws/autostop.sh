#!/bin/bash
# Power off (EC2 stop) once B3 seed 2 (run_ours.sh) and E4 seeds (run_seeds.sh) are done, or after 4 hours regardless.
cd ~/sr; t=0
until { grep -q "ALL DONE" ours.log && grep -q "SEEDS DONE" seeds.log; } || [ $t -ge 240 ]; do sleep 60; t=$((t+1)); done
echo "autostop at $(date) after $t min" >> autostop.log; sleep 120; sudo shutdown -h now
