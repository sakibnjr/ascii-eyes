import math
import os
import sys
import cv2
import numpy as np
import pygame

# --- Configuration ---
VIDEO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video.mp4")
ASCII_CHARS = " .:-=+*#%@"

COLS = 160
CELL_W = 8
CELL_H = 11
FONT_SIZE = 12
BG_COLOR = (6, 6, 8)

# Intro particle animation timing (seconds)
SCATTER_HOLD = 0.65
ASSEMBLE_DURATION = 2.35
INTRO_TOTAL = SCATTER_HOLD + ASSEMBLE_DURATION

# Default rotation: video.mp4 is stored sideways (portrait); 90 deg CCW makes eyes horizontal
ROTATE_HORIZONTAL = True


def load_video_frames(path: str, cols: int, rotate_ccw: bool = True):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Error: Could not open video '{path}'")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 25.0

    raw_frames = []
    rows = None
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if rotate_ccw:
            gray = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # Subtle local contrast boost so eyes, lashes, and catchlights stay crisp
        enhanced = clahe.apply(gray)
        gray = cv2.addWeighted(gray, 0.65, enhanced, 0.35, 0)

        if rows is None:
            h, w = gray.shape
            # Adjust height for rectangular monospace character aspect ratio
            aspect_ratio = h / w
            rows = max(1, int(aspect_ratio * cols * (CELL_W / CELL_H)))

        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        raw_frames.append(small.astype(np.float32))

    cap.release()

    if not raw_frames:
        raise RuntimeError("Error: No frames found in video.")

    # Fixed contrast range for the whole video (prevents flickering)
    stack = np.stack(raw_frames, axis=0)
    lo, hi = np.percentile(stack, 5), np.percentile(stack, 95)
    if hi - lo < 1e-5:
        hi = lo + 1.0

    num_chars = len(ASCII_CHARS) - 1
    ascii_frames = []
    for frame in raw_frames:
        normalized = np.clip((frame - lo) / (hi - lo), 0.0, 1.0)
        # Subtle gamma curve so eye highlights & lashes pop cleanly
        normalized = np.power(normalized, 0.92)
        indices = np.round(normalized * num_chars).astype(np.uint8)
        ascii_frames.append(indices)

    return ascii_frames, rows, fps


def build_glyph_cache(font: pygame.font.Font):
    """Pre-render each ASCII character with stepped warm-white luminance."""
    glyphs = []
    n = len(ASCII_CHARS) - 1
    for i, ch in enumerate(ASCII_CHARS):
        if i == 0:
            glyphs.append(None)
            continue
        t = i / n
        # Stepped warm off-white palette (subtle depth, crisp contrast)
        r = int(55 + 195 * t)
        g = int(54 + 192 * t)
        b = int(52 + 186 * t)
        surf = font.render(ch, True, (r, g, b))
        glyphs.append(surf)
    return glyphs


def build_intro_particles(first_frame: np.ndarray, win_w: int, win_h: int):
    """Create scattered start positions and target grid coordinates for the opening swarm."""
    ys, xs = np.nonzero(first_frame > 0)
    target_x = (xs * CELL_W).astype(np.float32)
    target_y = (ys * CELL_H).astype(np.float32)
    char_idx = first_frame[ys, xs]

    count = len(xs)
    rng = np.random.default_rng()

    # Random initial positions across the entire window
    start_x = rng.uniform(0, max(1, win_w - CELL_W), size=count).astype(np.float32)
    start_y = rng.uniform(0, max(1, win_h - CELL_H), size=count).astype(np.float32)

    # Gentle drift velocity during scatter phase
    drift_x = rng.uniform(-35.0, 35.0, size=count).astype(np.float32)
    drift_y = rng.uniform(-35.0, 35.0, size=count).astype(np.float32)

    # Staggered arrival delay (center arrives slightly earlier, outer edges swirl in)
    cx, cy = win_w * 0.5, win_h * 0.5
    dist = np.hypot(target_x - cx, target_y - cy)
    max_dist = max(1.0, float(dist.max())) if count > 0 else 1.0
    delay = (0.28 * (dist / max_dist) + rng.uniform(0.0, 0.22, size=count)).astype(np.float32)

    # Slight swirl offset mid-flight
    swirl_angle = rng.uniform(-math.pi, math.pi, size=count).astype(np.float32)
    swirl_amp = rng.uniform(15.0, 75.0, size=count).astype(np.float32)

    return {
        "target_x": target_x,
        "target_y": target_y,
        "start_x": start_x,
        "start_y": start_y,
        "drift_x": drift_x,
        "drift_y": drift_y,
        "delay": delay,
        "swirl_x": np.cos(swirl_angle) * swirl_amp,
        "swirl_y": np.sin(swirl_angle) * swirl_amp,
        "char_idx": char_idx,
    }


def render_ascii_frame(screen: pygame.Surface, frame_idx_grid: np.ndarray, glyphs, grid_xy):
    ys, xs = np.nonzero(frame_idx_grid > 0)
    vals = frame_idx_grid[ys, xs]
    blit_list = [
        (glyphs[int(v)], (int(grid_xy[0][x]), int(grid_xy[1][y])))
        for y, x, v in zip(ys, xs, vals)
    ]
    screen.blits(blit_list, doreturn=False)


def render_intro_frame(screen: pygame.Surface, particles, glyphs, elapsed: float):
    if elapsed < SCATTER_HOLD:
        # Drifting scattered characters
        px = particles["start_x"] + particles["drift_x"] * elapsed
        py = particles["start_y"] + particles["drift_y"] * elapsed
    else:
        # Smooth ease-in-out convergence into target ASCII eyes
        t_raw = (elapsed - SCATTER_HOLD) / ASSEMBLE_DURATION
        t = np.clip((t_raw - particles["delay"]) / np.maximum(0.01, 1.0 - particles["delay"]), 0.0, 1.0)
        # Cubic ease-in-out
        ease = np.where(t < 0.5, 4.0 * t * t * t, 1.0 - np.power(-2.0 * t + 2.0, 3) / 2.0)

        sx = particles["start_x"] + particles["drift_x"] * SCATTER_HOLD
        sy = particles["start_y"] + particles["drift_y"] * SCATTER_HOLD

        # Swirl arc peaks at t = 0.5 and vanishes at t = 0 and t = 1
        arc = np.sin(t * math.pi)
        px = sx + (particles["target_x"] - sx) * ease + particles["swirl_x"] * arc
        py = sy + (particles["target_y"] - sy) * ease + particles["swirl_y"] * arc

    blit_list = [
        (glyphs[int(c)], (int(x), int(y)))
        for x, y, c in zip(px, py, particles["char_idx"])
    ]
    screen.blits(blit_list, doreturn=False)


def main():
    print("Loading and processing video frames...")
    rotate_ccw = ROTATE_HORIZONTAL
    ascii_frames, rows, video_fps = load_video_frames(VIDEO_PATH, COLS, rotate_ccw=rotate_ccw)
    print(f"Loaded {len(ascii_frames)} frames ({COLS}x{rows} ASCII grid @ {video_fps:.1f} FPS)")

    pygame.init()
    win_w = COLS * CELL_W
    win_h = rows * CELL_H

    fullscreen = False
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("ASCII Eyes")
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("consolas,couriernew,monospace", FONT_SIZE, bold=True)
    glyphs = build_glyph_cache(font)

    grid_x = np.arange(COLS, dtype=np.int32) * CELL_W
    grid_y = np.arange(rows, dtype=np.int32) * CELL_H
    grid_xy = (grid_x, grid_y)

    # Find the first clearly visible frame (skip leading black fade-in frames)
    start_frame_idx = 0
    min_lit = int(COLS * rows * 0.15)
    for idx, fr in enumerate(ascii_frames):
        if int(np.count_nonzero(fr > 0)) >= min_lit:
            start_frame_idx = idx
            break

    particles = build_intro_particles(ascii_frames[start_frame_idx], win_w, win_h)

    paused = False
    in_intro = True
    intro_elapsed = 0.0
    frame_pos = float(start_frame_idx)
    num_frames = len(ascii_frames)

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    in_intro = True
                    intro_elapsed = 0.0
                    frame_pos = float(start_frame_idx)
                    particles = build_intro_particles(ascii_frames[start_frame_idx], win_w, win_h)
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    if fullscreen:
                        screen = pygame.display.set_mode((win_w, win_h), pygame.FULLSCREEN | pygame.SCALED)
                    else:
                        screen = pygame.display.set_mode((win_w, win_h))

        screen.fill(BG_COLOR)

        if in_intro:
            if not paused:
                intro_elapsed += dt
            render_intro_frame(screen, particles, glyphs, intro_elapsed)
            if intro_elapsed >= INTRO_TOTAL:
                in_intro = False
                frame_pos = float(start_frame_idx)
        else:
            if not paused:
                frame_pos = (frame_pos + dt * video_fps) % num_frames
            render_ascii_frame(screen, ascii_frames[int(frame_pos)], glyphs, grid_xy)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
