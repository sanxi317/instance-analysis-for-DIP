import numpy as np
from src.sauvola.sauvola import sauvola_base, sauvola_fast, sauvola

# 基础测试
test = np.array(
    [
        [10, 20],
        [30, 40]
    ],
    dtype = np.uint8
)
window_size = 3
k = 0.2
r = 128.0
test_thresold, test_mask = sauvola_base(test, window_size, k, r)

ans_thresold = np.array(
    [
        [20.4367, 20.4367],
        [20.4367, 20.4367]
    ],
)
ans_mask = np.array(
    [
        [True, True],
        [False, False]
    ]
)


assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

print("基础测试通过")

# k = 0 均值测试
test = np.array(
    [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ],
    dtype = np.uint8
)
window_size = 3
k = 0
r = 128.0
test_thresold, test_mask = sauvola_base(test, window_size, k, r)

ans_thresold = np.array(
    [
        [3, 3.5, 4],
        [4.5, 5, 5.5],
        [6, 6.5, 7]
    ],
)
ans_mask = np.array(
    [
        [True, True, True],
        [True, True, False],
        [False, False, False]
    ]
)


assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

print("均值测试通过")

# 全白测试
test = np.full((3, 3), 255, dtype = np.uint8)
window_size = 3
k = 0.2
r = 128.0
test_thresold, test_mask = sauvola_base(test, window_size, k, r)

ans_thresold = np.full((3, 3), 204, dtype = np.float64)
ans_mask = np.full((3, 3), False, dtype = bool)


assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

print("全白测试通过")

# 全黑测试
test = np.full((3, 3), 0, dtype = np.uint8)
window_size = 3
k = 0.2
r = 128.0
test_thresold, test_mask = sauvola_base(test, window_size, k, r)

ans_thresold = np.full((3, 3), 0, dtype = np.float64)
ans_mask = np.full((3, 3), True, dtype = bool)


assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

print("全黑测试通过")

# window_size = 1 最小窗口测试
test = np.array(
    [
        [10, 20],
        [30, 40]
    ],
    dtype = np.uint8
)
window_size = 1
k = 0.2
r = 128.0
test_thresold, test_mask = sauvola_base(test, window_size, k, r)

ans_thresold = np.array(
    [
        [8, 16],
        [24, 32]
    ],
)
ans_mask = np.array(
    [
        [False, False],
        [False, False],
    ]
)


assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

test_thresold, test_mask = sauvola(test, window_size, k, r)
assert np.allclose(test_thresold, ans_thresold, atol=0.0001, rtol=0), "阈值图不正确"
assert np.array_equal(test_mask, ans_mask), "掩膜图不正确"

print("最小窗口测试通过")

# 非法参数测试
# 空输入图片
test = np.empty((0, 0), dtype=np.uint8)
window_size = 3
k = 0.2
r = 128.0
try:
    test_thresold, test_mask = sauvola_base(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("空输入测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("空输入测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola(test, window_size, k, r)
except ValueError:
    print("空输入测试通过：成功抛出异常")
else:
    raise AssertionError("空输入测试失败：没有抛出异常")

# 窗口为0
test = np.array(
    [
        [10, 20],
        [30, 40]
    ],
    dtype = np.uint8
)
window_size = 0
k = 0.2
r = 128.0
try:
    test_thresold, test_mask = sauvola_base(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("窗口为0测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("窗口为0测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola(test, window_size, k, r)
except ValueError:
    print("窗口为0测试通过：成功抛出异常")
else:
    raise AssertionError("窗口为0测试失败：没有抛出异常")

#窗口为偶数
test = np.array(
    [
        [10, 20],
        [30, 40]
    ],
    dtype = np.uint8
)
window_size = 4
k = 0.2
r = 128.0
try:
    test_thresold, test_mask = sauvola_base(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("窗口为偶数测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("窗口为偶数测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola(test, window_size, k, r)
except ValueError:
    print("窗口为偶数测试通过：成功抛出异常")
else:
    raise AssertionError("窗口为偶数测试失败：没有抛出异常")

# r = 0
test = np.array(
    [
        [10, 20],
        [30, 40]
    ],
    dtype = np.uint8
)
window_size = 3
k = 0.2
r = 0
try:
    test_thresold, test_mask = sauvola_base(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("r = 0 测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola_fast(test, window_size, k, r)
except ValueError:
    pass
else:
    raise AssertionError("r = 0 测试失败：没有抛出异常")
try:
    test_thresold, test_mask = sauvola(test, window_size, k, r)
except ValueError:
    print("r = 0 测试通过：成功抛出异常")
else:
    raise AssertionError("r = 0 测试失败：没有抛出异常")