# MuJoCo 3.17 → 4.0.1 and speculative contacts

Drivers for the four-group comparison (3.17; 4.0.1; 4.0.1 + speculative contacts; 4.0.1 + speculative + extra collision
bodies), standard evaluation `--hard 0.6`, held-out seeds from 1000.
- `ev.sh` one group, `chain.sh` all groups in sequence, `table.py` result table, `same.py` row-by-row identity check, `fig.py` figure.

Result: 4.0.1 matches 3.17 in success and false claims (p = 1) at about 3 % slower physics steps; speculative contacts never
triggered in this scene. The default is now 4.0.1 without speculative contacts.
