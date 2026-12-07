"""Per-robot constants for the new bots (EEPROM limits, reference poses, calibration file). Select with env BOT=A|B."""
import os
BOT = os.environ.get('BOT', 'B')
LIMITS = {'A': {'1': (1106, 2975), '2': (934, 3419), '3': (871, 3095), '4': (795, 3078), '5': (764, 3323), '6': (2009, 3167)},
          'B': {'1': (1064, 2935), '2': (877, 3371), '3': (870, 3097), '4': (874, 3148), '5': (662, 3292), '6': (2027, 3207)}}[BOT]
# approach reference view (elbow on its stop, wrist tilted to see the sill top) and the servo start view
REF = {'A': 'set 2=960 3=3070 4=2000 1=2031', 'B': 'set 2=925 3=3077 4=2150 1=1988'}[BOT]
START = {'A': {'1': 1931, '2': 960, '3': 3070, '4': 2150}, 'B': {'1': 1888, '2': 925, '3': 3077, '4': 2300}}[BOT]
J1C = {'A': 2031, 'B': 1988}[BOT]
ROLL0 = {'A': 1987, 'B': 1932}[BOT]
CAL = f'evidence/newbots/{BOT}_planecal.json'
