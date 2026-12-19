# Code Art — Daily Reels

A daily series of generative-art reels written in Python (pygame + numpy). Every frame is computed from code — no footage, no AI video. Each script runs as an interactive window or exports a 1440x2560 vertical reel with its own source code scrolling underneath.

Made by [@abhi_buildz](https://www.instagram.com/abhi_buildz/).

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python day01_galaxy.py              # interactive window
python export_all.py day01_galaxy   # export the reel to video/
python export_all.py --all          # every day, in parallel chunks
```

## Scripts

### Day 01 — galaxy

`day01_galaxy.py` — Day 01 - one galaxy, 100,000 suns.

### Day 02 — ocean

`day02_ocean.py` — Day 02: an open ocean at sunset, ray traced one pixel at a time.

### Day 03 — rain window

`day03_rain_window.py` — A rainy night seen through a window: the city melts into bokeh, the glass holds the rain.

### Day 04 — aurora

`day04_aurora.py` — Northern lights over a frozen lake, like a long-exposure night photograph.

### Day 05 — fireworks

`day05_fireworks.py` — Day 05 - a fireworks show over a city river, shot like a long-lens night photo.

### Day 06 — fireflies

`day06_fireflies.py` — Fireflies at blue hour: a forest clearing fills with fireflies that slowly learn to flash together.

### Day 07 — chaos

`day07_chaos.py` — Day 07 - chaos, made of light.

### Day 08 — black hole

`day08_black_hole.py` — Day 08 - a black hole, ray-traced through curved spacetime.

### Day 09 — candle

`day09_candle.py` — Day 09 - one candle in a dark room.

### Day 10 — pendulum wave

`day10_pendulum_wave.py` — Day 10 - the pendulum wave.

### Day 11 — reef

`day11_reef.py` — Day 11: a shallow reef seen from below, where the light comes down in pieces.

### Day 12 — neon drive

`day12_neon_drive.py` — Day 12 - neon drive, a night road that never ends.

### Day 13 — orbit sunrise

`day13_orbit_sunrise.py` — Day 13: an orbital sunrise, ray traced against a planet one pixel at a time.

### Day 14 — ink

`day14_ink.py` — Day 14 - ink in water.

### Day 15 — illusions

`day15_illusions.py` — Day 15 - don't trust your eyes: four classic optical illusions, each one followed by the truth.

### Day 16 — typewriter

`day16_typewriter.py` — Day 16: a short poem, typed on cream paper by a typewriter you never see.

### Day 17 — domino

`day17_domino.py` — Day 17: one push, and a long winding chain of dominoes falls all the way into a heart.

### Day 18 — soap bubbles

`day18_soap_bubbles.py` — Day 18: soap bubbles drifting through a dark room, each one a film a few hundred nanometres thick.

### Day 19 — hourglass

`day19_hourglass.py` — Day 19: an hourglass, two thousand grains of sand, and one flip.

### Day 20 — murmuration

`day20_murmuration.py` — Day 20: a murmuration, thousands of starlings turning as one against a sunset.

### Day 21 — pixel city

`day21_pixel_city.py` — Day 21: a pixel-art city skyline, from dusk to night.

### Day 22 — paper planes

`day22_paper_planes.py` — Day 22: folded paper planes gliding and looping through a soft morning sky.

### Day 23 — coffee

`day23_coffee.py` — Day 23 - a cup of coffee, seen from above.

### Day 24 — sky lanterns

`day24_sky_lanterns.py` — Day 24: hundreds of paper sky lanterns rising over a still lake at night.

### Day 25 — snowflake

`day25_snowflake.py` — Day 25: a snowflake grows on Christmas morning, one frozen hexagon at a time.

### Day 26 — lightning

`day26_lightning.py` — Day 26: lightning, grown the way real lightning grows.

### Day 27 — cube puzzle

`day27_cube_puzzle.py` — Day 27 - a puzzle, undone and done again.

### Day 28 — watch movement

`day28_watch_movement.py` — Day 28: the inside of a mechanical watch, ticking at 21,600 beats an hour.

### Day 29 — waterfall

`day29_waterfall.py` — Day 29: a waterfall of particles pouring over mossy cliffs into a plunge pool.

### Day 30 — sea of clouds

`day30_sea_of_clouds.py` — Day 30: the finale. Flying above a sea of clouds at sunrise.

### Day 31 — live coding

`day31_live_coding.py` — Day 31: watch 30 lines of code become a flower.

### Day 32 — neural paint

`day32_neural_paint.py` — Day 32 - a tiny neural network learns to paint.

### Day 33 — ray tracer

`day33_ray_tracer.py` — Day 33: a ray tracer, written from scratch, rendering live.

### Day 34 — sorting

`day34_sorting.py` — Day 34: four sorting algorithms race to put a shuffled sunset back together.

### xmas name tree

`xmas_name_tree.py` — Christmas - a fir tree coded out of one person's name.

### solstice 2026

`solstice_2026.py` — Winter solstice 2026: the longest night, as a solargraph of 184 sun paths.

## Shared modules

- `daily_common.py` — Shared base for the daily reel series: one scene a day, every one a different idea.
- `love_common.py` — Shared parts of the "I love you" scenes: 222 languages, multilingual text, letter grid, 3D point rendering, captions, HUD, glow, video export and the window loop.
- `export_all.py` — Export reels one at a time, each one split across every CPU core, skipping reels already done.
- `day32_neural_paint.npz` — precomputed data used by `day32_neural_paint.py`
- `day33_ray_tracer.npz` — precomputed data used by `day33_ray_tracer.py`

Rendered videos are not stored in the repo; export them locally into `video/`.
