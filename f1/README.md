# F1 doughnut ASCII video (work in progress)

An offline renderer for a looping 4K video: a Red Bull-style F1 car (navy/red/yellow,
no real logos or text) doing doughnuts on a night track, tyre smoke, fireworks,
everything turned into text characters.

Pipeline, per frame:
1. `smoke.py` / `fluid.py` - 3D smoke: stable-fluids grid (MacCormack advection,
   vorticity confinement, buoyancy, the car as a moving obstacle) plus particles
   that spray off the rear tyres and hand their smoke to the grid.
2. `car.py` - the car (stand-in made of boxes for now) and its ray casting.
3. `render.py` - camera, smoke ray-marching with the particle layer in depth order,
   depth-aware upsampling, tone mapping.
4. `asciify.py` - picture to characters: shape-matched characters at edges, a
   density ramp in smooth areas, colour from the picture, haze and glow.

Needs Python 3 with numpy, numba, scipy, pillow, and ffmpeg.

    python3 smoke_test.py --size 1920x1080 --cell 6x12 --seconds 5 --out smoke_test.mp4
