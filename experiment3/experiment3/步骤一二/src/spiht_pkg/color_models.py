import numpy as np

# colour-science 为可选依赖：本实验 color_model=None，并不使用它；
# 仅在需要任意色彩空间转换时才要求安装，避免阻塞主流水线。
try:
    import colour
    SUPPORTED_MODELS = set(colour.COLOURSPACE_MODELS)
except ImportError:
    colour = None
    SUPPORTED_MODELS = set()

def convert(im, src, dest):
    if colour is None:
        raise ImportError("需要安装 colour-science 才能进行色彩空间转换")
    if src not in SUPPORTED_MODELS:
        raise ValueError(f'{src} is not a supported color model. Supported models are {SUPPORTED_MODELS}')
    if dest not in SUPPORTED_MODELS:
        raise ValueError(f'{dest} is not a supported color model. Supported models are {SUPPORTED_MODELS}')
    im = np.moveaxis(im, 0, -1)
    im = colour.convert(im, src, dest)
    return np.moveaxis(im, -1, 0)
