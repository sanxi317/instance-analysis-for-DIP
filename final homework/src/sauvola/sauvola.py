import numpy as np

def sauvola_base(gray, window_size, k, r = 128.0):
    if window_size <= 0:
        raise ValueError("窗口大小应为正整数")
    if window_size % 2 == 0:
        raise ValueError("窗口大小应为奇数")
    if r <= 0:
        raise ValueError("R 应大于 0")
    if gray.size == 0:
        raise ValueError("输入图像为空")

    n, m = gray.shape
    matrix1 = np.zeros((n + 1, m + 1), dtype = np.int64)
    matrix2 = np.zeros((n + 1, m + 1), dtype = np.int64)
    threshold = np.empty((n, m), dtype = np.float64)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            matrix1[i, j] = matrix1[i - 1, j] + matrix1[i, j - 1] - matrix1[i - 1, j - 1] + gray[i - 1, j - 1]
            matrix2[i, j] = matrix2[i - 1, j] + matrix2[i, j - 1] - matrix2[i - 1, j - 1] + int(gray[i - 1, j - 1]) ** 2
    radius = window_size // 2
    for i in range(1, n + 1):
        down = max(1, i - radius)
        up = min(n, i + radius)
        for j in range(1, m + 1):
            left = max(1, j - radius)
            right = min(m, j + radius)
            count = (up - down + 1) * (right - left + 1)
            sum1 = matrix1[up,right] - matrix1[up, left - 1] - matrix1[down - 1, right] + matrix1[down - 1, left - 1]
            sum2 = matrix2[up,right] - matrix2[up, left - 1] - matrix2[down - 1, right] + matrix2[down - 1, left - 1]
            
            mean = sum1 / count
            std_2 = sum2 / count - mean ** 2
            std_2 = max(0, std_2)
            std = np.sqrt(std_2)

            threshold[i - 1, j - 1] = mean * (1 + k * (std / r - 1))
    gray_mask = gray <= threshold
    
    return threshold, gray_mask


def sauvola_fast(gray, window_size, k, r = 128.0):
    if window_size <= 0:
        raise ValueError("窗口大小应为正整数")
    if window_size % 2 == 0:
        raise ValueError("窗口大小应为奇数")
    if r <= 0:
        raise ValueError("R 应大于 0")
    if gray.size == 0:
        raise ValueError("输入图像为空")

    n, m = gray.shape
    matrix1 = np.zeros((n + 1, m + 1), dtype = np.int64)
    matrix2 = np.zeros((n + 1, m + 1), dtype = np.int64)
    threshold = np.empty((n, m), dtype = np.float64)
    matrix1[1:, 1:] = gray
    np.cumsum(matrix1, axis = 0, out = matrix1)
    np.cumsum(matrix1, axis = 1, out = matrix1)
    matrix2[1:, 1:] = gray
    matrix2 **= 2
    np.cumsum(matrix2, axis = 0, out = matrix2)
    np.cumsum(matrix2, axis = 1, out = matrix2)

    radius = window_size // 2
    for i in range(1, n + 1):
        down = max(1, i - radius)
        up = min(n, i + radius)
        for j in range(1, m + 1):
            left = max(1, j - radius)
            right = min(m, j + radius)
            count = (up - down + 1) * (right - left + 1)
            sum1 = matrix1[up,right] - matrix1[up, left - 1] - matrix1[down - 1, right] + matrix1[down - 1, left - 1]
            sum2 = matrix2[up,right] - matrix2[up, left - 1] - matrix2[down - 1, right] + matrix2[down - 1, left - 1]
            
            mean = sum1 / count
            std_2 = sum2 / count - mean ** 2
            std_2 = max(0, std_2)
            std = np.sqrt(std_2)

            threshold[i - 1, j - 1] = mean * (1 + k * (std / r - 1))
    gray_mask = gray <= threshold
    
    return threshold, gray_mask



def sauvola(gray, window_size, k, r = 128.0):
    if window_size <= 0:
        raise ValueError("窗口大小应为正整数")
    if window_size % 2 == 0:
        raise ValueError("窗口大小应为奇数")
    if r <= 0:
        raise ValueError("R 应大于 0")
    if gray.size == 0:
        raise ValueError("输入图像为空")

    n, m = gray.shape
    matrix1 = np.zeros((n + 1, m + 1), dtype = np.int64)
    matrix2 = np.zeros((n + 1, m + 1), dtype = np.int64)
    threshold = np.empty((n, m), dtype = np.float64)

    matrix1[1:, 1:] = gray
    np.cumsum(matrix1, axis = 0, out = matrix1)
    np.cumsum(matrix1, axis = 1, out = matrix1)
    matrix2[1:, 1:] = gray
    matrix2 **= 2
    np.cumsum(matrix2, axis = 0, out = matrix2)
    np.cumsum(matrix2, axis = 1, out = matrix2)

    radius = window_size // 2
    down = np.maximum(1, np.arange(1, n + 1) - radius)
    up = np.minimum(n, np.arange(1, n + 1) + radius)
    left = np.maximum(1, np.arange(1, m + 1) - radius)
    right = np.minimum(m, np.arange(1, m + 1) + radius)
    for i in range(n):
        count = (up[i] - down[i] + 1) * (right - left + 1)
        sum1 = matrix1[up[i], right] - matrix1[up[i], left - 1] - matrix1[down[i] - 1, right] + matrix1[down[i] - 1, left - 1]
        sum2 = matrix2[up[i], right] - matrix2[up[i], left - 1] - matrix2[down[i] - 1, right] + matrix2[down[i] - 1, left - 1]

        mean = sum1 / count
        std_2 = sum2 / count - mean ** 2
        std_2 = np.maximum(0, std_2)
        std = np.sqrt(std_2)
        threshold[i, :] = mean * (1 + k * (std / r - 1))

    gray_mask = gray <= threshold
    
    return threshold, gray_mask


    


    


    

