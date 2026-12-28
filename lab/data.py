"""Synthetic videos: one ball bouncing in a box.

Each clip has 8 grayscale frames of 32 x 32 pixels. The ball's radius and brightness
change from clip to clip, and every frame gets fresh noise that nobody can predict.
We know the true state of the ball, but the model never sees it during pre-training:
it is kept for the measurements in measure.py.
"""

import torch

FRAMES = 8
SIZE = 32


def make_clips(n, seed, noise=0.1):
    """Return (videos, states).

    videos: (n, 8, 32, 32), float32
    states: (n, 8, 4), the ball's x, y, vx, vy at each frame, in pixels and pixels/frame
    """
    g = torch.Generator().manual_seed(seed)

    def uniform(low, high, *shape):
        return low + (high - low) * torch.rand(*shape, generator=g)

    radius = uniform(2.0, 4.0, n)
    brightness = uniform(0.5, 1.0, n)
    low, high = radius, SIZE - 1 - radius  # the centre stays between these two walls

    speed = uniform(0.5, 2.0, n)
    angle = uniform(0.0, 2 * torch.pi, n)
    vel = torch.stack([speed * angle.cos(), speed * angle.sin()], dim=1)
    pos = low[:, None] + (high - low)[:, None] * torch.rand(n, 2, generator=g)

    grid = torch.arange(SIZE, dtype=torch.float32)
    videos = torch.empty(n, FRAMES, SIZE, SIZE)
    states = torch.empty(n, FRAMES, 4)
    for t in range(FRAMES):
        states[:, t] = torch.cat([pos, vel], dim=1)
        dx = grid[None, None, :] - pos[:, 0, None, None]
        dy = grid[None, :, None] - pos[:, 1, None, None]
        distance = (dx**2 + dy**2).sqrt()
        disc = (radius[:, None, None] - distance + 0.5).clamp(0, 1)  # soft edge
        videos[:, t] = brightness[:, None, None] * disc

        pos = pos + vel
        for wall, outside in ((low[:, None], pos < low[:, None]), (high[:, None], pos > high[:, None])):
            pos = torch.where(outside, 2 * wall - pos, pos)
            vel = torch.where(outside, -vel, vel)

    videos += noise * torch.randn(videos.shape, generator=g)
    return videos, states
