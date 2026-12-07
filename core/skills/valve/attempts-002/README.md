# valve attempts-002 — B, 2026-10-29 07:47–08:31 (NOT successful; no demo)

The valve stood on A's deck, with the lever about 0.32 m above the floor. Per the owner: no teaching. B has to perceive the valve itself, and grasp it by sinking the hand and reaching out horizontally, not from above.

What B did by itself
- `valve_scan.py`: wrist RGB-D scan over pan × wrist-pitch from a folded arm. Found the orange lever about 0.49 m ahead.
- `valve_obst.py`: depth obstacle bands. Gave A's body front (x ≈ 0.55 → 0.42 → 0.26 as B advanced). B drove forward about 20 cm in two steps.
- `valve_view.py`: high viewing pose with depth measurement. Valve geometry: the stem is HORIZONTAL, coming out of the side of the white pipe and pointing about −y. The lever is horizontal, pointing at B, length 6.4 cm. A quarter turn means lifting the tip about 90° around the stem.
- `valve_horiz.py`: horizontal reach. Tool pitch is 0.3, since pitch 0 at this height puts joint 4 past its limit. Wrist roll is 3053, which makes the jaws close vertically. Then a radial approach, a stepwise close, a cage, and an arc lift around the stem. Includes a ±1.5 cm (side, z) tactile search.

Why it failed (8 closes, all empty, jaw at about 2095)
1. Absolute FK is inconsistent across arm configurations. The same lever measured from two high views differs by 3.5 cm in x (0.315 vs 0.350). The grasp configuration is different again.
2. Depth fails when the lever is within about 12 cm of the wrist camera, so the hand cannot measure at grasp range. The near view (8 cm back, 5 cm up) gave noisy depth that pushed y 3.6 cm the wrong way.
3. RGB rays onto the lever plane are useless once the camera sits below the lever plane, which is the case for the sunk hand.
4. The jaw tips are out of the wrist image, so the camera can't tell whether the lever is between the jaws.

Next: `valve_servo.py` (written, probe not yet run because the room was dark at 19:40). Project the grasp centre into the wrist image through the tcp→camera extrinsic only, so FK cancels. Servo the lever centre-line onto it, moving perpendicular to the approach, then reach in.
