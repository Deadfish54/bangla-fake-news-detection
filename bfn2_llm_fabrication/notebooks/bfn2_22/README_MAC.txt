BFN2-22 on your Mac (M4) - the 7 models the PC did not finish:
body-only seed 44, and seeds 45 and 46 (full, cut, body).
The PC's 8 finished models are already in bfn2_22_mac_out, so they are skipped.

1. Unzip this folder somewhere easy, e.g. Documents/BFN2_22_mac
2. Open Terminal (Cmd+Space, type Terminal, press Enter)
3. Type:  cd ~/Documents/BFN2_22_mac      (or drag the folder into Terminal after typing "cd ")
4. Type:  bash run_mac.sh
   - First time it installs packages and downloads BanglaBERT + the data (needs internet, ~10 min).
   - Then a 5-10 minute quick check, then the real run (~1.5-2 h per model, roughly 10-14 h total).

Keep the Mac awake:
- The script uses "caffeinate", so the Mac will not sleep while it trains.
- DO NOT close the lid (a closed MacBook sleeps anyway). Turn brightness down instead.
- Keep the charger in when you have power; on battery it lasts roughly 2-4 hours of training.
- Do not close the Terminal window.

If it stops (lid closed, battery died, Terminal closed): run "bash run_mac.sh" again.
Finished models are skipped.

Results are in the folder bfn2_22_mac_out (results.csv, swap.csv, epochs.csv).
