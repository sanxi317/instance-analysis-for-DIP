from improved import estimate_background
from improved import normalize_background
from sauvola import sauvola

def improved_sauvola(gray, background_size, window_size, k, r):
    background = estimate_background(gray, background_size)
    norm = normalize_background(gray, background)
    threshold, result_mask = sauvola(norm, window_size, k, r)
    return threshold, result_mask