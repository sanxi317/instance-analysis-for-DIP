# 文件结构
```text
 final homework
├── 数字图像处理结课实践测评（五个实践作业）.pdf
├── dataset
│   ├── DIBCO2017
│   ├── DIBCO2019
│   └── pairs.csv
├── document
│   ├── interface.md
│   ├── machine_learning_for_improvement.md
│   └── sauvola_report.md
├── experiments
│   ├── improved
│   ├── otsu
│   ├── preprocessing
│   └── sauvola
├── README.md
├── results
│   ├── grayscale
│   ├── histograms
│   ├── improved
│   ├── otsu_cases
│   └── sauvola
├── src
│   ├── common
│   ├── improved
│   ├── improved_machine_learning
│   ├── __init__.py
│   ├── otsu
│   └── sauvola
└── tests
    ├── __init__.py
    ├── __pycache__
    └── sauvola_test.py



```

# 运行测试

在该文件夹运行：
``` text
# 正确性测试
python -m tests.sauvola_test

# 灰度直方图
python -m experiments.preprocessing.histogram

# Otsu
python -m experiments.otsu.otsu_caseboard

# Sauvola
python -m experiments.sauvola.sauvola_experiment

# 改进算法
python -m experiments.improved.experiment_c

# 综合可视化
python -m experiments.improved.visualize_c

```