# Motion spec (motionspec/0.1)

Source: 640x400, 767 ms, 47 frames. Median frame interval: 16.67 ms. Positions are in source pixels.

| id | visible change (ms) | estimated design timing: easing, start-end (duration) | kind | change | fitted curve | confidence |
|---|---|---|---|---|---|---|
| s1 | 167-517 (350 ms) | out-cubic, 167-567 (400 ms) | transform | tracked anchor moves (+299.4, +0) px | cubic-bezier(0.322, 0.855, 0.66, 0.986) rmse=0.0001; nearest named: out-cubic over 400 ms (rmse=0.0015) | high |

"Visible change" is the detected interval; it may omit slow or invisible parts. "Estimated design timing" aligns a named easing curve to those measurements and estimates the authored start, end and duration. It is not ground truth. Unavailable design timing must remain unknown; do not substitute the visible interval. JSON timing uses the same calculation.

- s1: region [36, 116, 572, 268], sheet `s1.png`

Source-resolution evidence frames:
- `frame-00000000-e3d9c9a42acc9ed8569c682528adab00a9725f461ee429ed62816b2e4b8c9f6d.png` at 0 ms (range-start)
- `frame-00000010-e3d9c9a42acc9ed8569c682528adab00a9725f461ee429ed62816b2e4b8c9f6d.png` at 166.667 ms (s1:start)
- `frame-00000011-8d13e2a0da87073eb70740e961f7867bac8b3bd45524181dceb9d8778dfce58d.png` at 183.333 ms (s1:peak-velocity)
- `frame-00000015-98217e7711076478120b4044fb30391e85893a11a1534c9e230559c38a2cca87.png` at 250 ms (s1:midpoint)
- `frame-00000031-00eee72412fc191a226e4a5dc605b2f20382836cff48a106f943acacec3ee6c0.png` at 516.667 ms (s1:end)
- `frame-00000046-35f5c4cfd33087757ea81b7451a86d99ec55a67483d541a9d9d43a502ccadc71.png` at 766.667 ms (range-end)
