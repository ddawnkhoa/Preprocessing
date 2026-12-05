"""Draw a frequency-scaled word cloud using Pillow."""

import math
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager


def draw_word_cloud(frequencies, seed=42, limit=50, width=1100, height=600):
    """Place frequent tokens in non-overlapping rectangles and return image and boxes."""
    words = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))[:limit]
    if not words:
        raise ValueError("Word frequencies cannot be empty.")
    rng = random.Random(seed)
    font_path = font_manager.findfont("DejaVu Sans")
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    occupied = np.zeros((height, width), dtype=bool)
    boxes, omitted = [], []
    highest = words[0][1]
    for word, frequency in words:
        font_size = max(14, min(84, round(18 + 66 * math.sqrt(frequency / highest))))
        placed = False
        for size in range(font_size, 9, -2):
            font = ImageFont.truetype(font_path, size)
            left, top, right, bottom = draw.textbbox((0, 0), word, font=font)
            text_width, text_height = right - left, bottom - top
            padded_width, padded_height = text_width + 8, text_height + 8
            if padded_width >= width or padded_height >= height:
                continue
            for _ in range(250):
                x = rng.randrange(width - padded_width)
                y = rng.randrange(height - padded_height)
                if occupied[y:y + padded_height, x:x + padded_width].any():
                    continue
                occupied[y:y + padded_height, x:x + padded_width] = True
                color = rng.choice(("#245579", "#276749", "#9c4221", "#6b46a1", "#744210"))
                draw.text((x + 4 - left, y + 4 - top), word, font=font, fill=color)
                boxes.append((word, x, y, x + padded_width, y + padded_height))
                placed = True
                break
            if placed:
                break
        if not placed:
            omitted.append(word)
    return canvas, boxes, omitted
