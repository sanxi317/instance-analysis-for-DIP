# 随机森林改进图像二值化算法


## 特征选取
我们将围绕以下四个方面选取特征：
- 灰度特征：这个像素有多暗；
- 局部统计特征：周围环境有多暗；
- 结构特征：周围的几何形态;
- 纹理特征：周围灰度具有怎么样的排列规律。

---
### 局部统计特征
我们采用了一下来描述：

| 特征 | 数学表达式 |
| --- | --- |
| 原始灰度 | $I(x,y)$ |
| 局部均值 | $\mu_w$ |
| 局部标准差 | $\sigma_w$ |
| 局部灰度差 | $I - \mu_w$ |
| 标准化局部灰度 | $\dfrac{I-\mu_w}{\sigma_w+\varepsilon}$ |
| 局部极差 | $I_{\max} - I_{\min}$ |
| 局部归一化灰度 | $\dfrac{I-I_{\min}}{I_{\max}-I_{\min}+\varepsilon}$ |

对于 $w$，我们采取了三个尺度 $w \in \{5,15,31\}$，一共 19个维度

### 相对暗度特征
这里参考了DIBCO 2017 的参赛方法，定义$
RD_w(x,y)=\frac{1}{|\Omega_w|}
\sum_{(i,j)\in\Omega_w}
\mathbf 1[I(i,j)>I(x,y)+\delta]
$ 来表示邻域中有多大比例的像素明显比当前像素亮。

这里 $w\in \{5,15,31\},\;\;\delta\in \{5,15\}$，共有6个维度

### 梯度与边缘特征

我文字笔画通常有较明显的边缘变化，因此我们也采取了以下的特征：

| 特征 | 表达式 |
| --- | --- |
| 水平方向梯度 | $|G_x|$ |
| 垂直方向梯度 | $|G_y|$ |
| 梯度幅值 | $\sqrt{G_x^2 + G_y^2}$ |
| Laplacian 响应 | $\nabla^2 I$ |
| 局部梯度幅值均值 | $\mu_w(G)$ |
| 局部梯度幅值标准差 | $\sigma_w(G)$ |

共 10个维度

### 纹理与方向特征

这一部分主要针对莎草，因为莎草纸本身具有明显的纤维纹理和方向性结构，这些结构很容易被误认为文字笔画。

**Gabor滤波特征**：Gabor 滤波器可以提取不同方向和空间频率的纹理信息。

二维实部 Gabor 滤波器的数学表达式为：
\[
\boxed{
G(x,y)=
\exp\left(
-\frac{x'^2+\gamma^2y'^2}{2\sigma^2}
\right)
\cos\left(
2\pi\frac{x'}{\lambda}+\psi
\right)
}
\]

其中，$
\begin{cases}
x'=x\cos\theta+y\sin\theta\\
y'=-x\sin\theta+y\cos\theta
\end{cases}
$

这里我们选取了四个方向 $\theta\in \{0,\pi/4,\pi/2,3\pi/4,\pi\}$，三个波长 $\sigma\in \{4,8,12\}$，标准差 $\sigma=0.56\lambda$，纵横比 $\gamma=0.5$。为了为了减弱这种相位影响，我们设置了两个相位，分别计算：$
G_{\mathrm{real}}=
e^{-\frac{x'^2+\gamma^2y'^2}{2\sigma^2}}
\cos\left(\frac{2\pi x'}{\lambda}\right),\;\;
G_{\mathrm{imag}}=
e^{-\frac{x'^2+\gamma^2y'^2}{2\sigma^2}}
\sin\left(\frac{2\pi x'}{\lambda}\right)
$，再分别进行滤波：$
R_{\mathrm{real}}=I*G_{\mathrm{real}},\;\;
R_{\mathrm{imag}}=I*G_{\mathrm{imag}}$

然后计算响应幅值：
$A_{\theta,\lambda}(x,y)=
\sqrt{
R_{\mathrm{real}}^2(x,y)+
R_{\mathrm{imag}}^2(x,y)
}$

最后计算邻域内的平均能量：
\[
\boxed{
E_{\theta,\lambda}(x,y)=
\frac1{|\Omega|}
\sum_{(i,j)\in\Omega(x,y)}
A_{\theta,\lambda}^2(i,j)
}
\]




**结构张量**：描述局部纹理的方向一致性

这里定义结构张量：$
J=
\begin{bmatrix}
\mathbb E[G_x^2]&\mathbb E[G_xG_y]\\
\mathbb E[G_xG_y]&\mathbb E[G_y^2]
\end{bmatrix}
$，期望表示局部加权平均。这样可以得到两个特征值 $
\lambda_1\geq\lambda_2\geq0
$，从而构造出两个特征：局部结构强度 $E=\lambda_1+\lambda_2$与方向一致性 $
C=\frac{\lambda_1-\lambda_2}
{\lambda_1+\lambda_2+\varepsilon}
$

共53个维度。

## 实验配置
| 参数 | 初始配 |
|---|---|
| 训练采样| 50000,分层采样|
|交叉验证|五折划分|
|决策树数量|50|
|实验组数|6（进行消融实验，每一步针对特定的特征）|
|最大候选特征数|sqrt|
|随机种子|42|
|树的最大深度|12|
|最小分裂样本数|20|
|最小叶节点样本数|5|
|分裂准则|Gini|
|Boostrap|true|
## 消融实验

为了探明每一步特征提取的改进，我们需要进行消融实验。
| 实验 | 统计 | 相对暗度 | 梯度 | Gabor | 结构张量 | 维度 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| RF-1 | ✓ |  |  |  |  | 19 |
| RF-2 | ✓ | ✓ |  |  |  | 25 |
| RF-3 | ✓ | ✓ | ✓ |  |  | 35 |
| RF-4 | ✓ | ✓ | ✓ | ✓ |  | 47 |
| RF-5 | ✓ | ✓ | ✓ |  | ✓ | 41 |
| RF-6 | ✓ | ✓ | ✓ | ✓ | ✓ | 53 |

## 实验流程
我们会首先进行6组消融实验。每组实验，我们将用五折验证，每组结束后我们恰好对每一张图片得到了一套评价指标数据，$\overline{FM}=\frac1{20}\sum_{i=1}^{20}FM_i$，PSNR，DRD也是如此。最后比较这6组消融实验谁最好，就用哪组的特征对20张图进行训练，去运行19的20张图。

在实验过程中，我们还可以完善特征重要性提取：随机森林可以通过平均不纯度下降量（Mean Decrease in Impurity，MDI）衡量特征重要性。
假设节点 $t$ 使用特征 $j$ 进行分裂，其不纯度下降量为:$\Delta I(t)=I(t)-\frac{N_L}{N_t}I(t_L)-\frac{N_R}{N_t}I(t_R)$

其中：
- $I(t)$ 为当前节点的 Gini 不纯度。
- $N_t$ 为当前节点的加权样本数。
- $N_L,N_R$ 为两个子节点的加权样本数。
对于某一棵树，特征 $j$ 的原始重要性为：$FI_j=\sum_{t:v(t)=j}\frac{N_t}{N}\Delta I(t)$
对每棵树的重要性进行归一化，再对森林中的决策树求平均并归一化，得到最终的重要性。


## 文件说明
### feature.py(特征提取)
**函数调用关系**
```mermaid
flowchart TD
    main --> extract_all_images
    extract_all_images --> build_metadata
    extract_all_images --> create_feature_tables
    extract_all_images --> extract_single_image
    extract_all_images --> save_metadata

    extract_single_image --> extract_statistics
    extract_single_image --> extract_rd
    extract_single_image --> sobel_xy
    extract_single_image --> extract_gabor
    extract_single_image --> 标签表

    sobel_xy --> extract_gradient
    sobel_xy --> extract_structure_tensor

    extract_statistics --> write_feature
    extract_rd --> write_feature
    extract_gradient --> write_feature
    extract_structure_tensor --> write_feature
    extract_gabor --> write_feature

    write_feature --> 五张特征表
```

## main.py(模型的6个五折交叉验证试验)
```mermaid
flowchart TD
    main["main()"] --> run_all["run_all_experiments()"]

    run_all --> init["初始化阶段"]
    run_all --> loop["消融实验循环"]
    run_all --> final["最终汇总阶段"]

    init --> read_data["读取特征与标签"]
    init --> check_cv["校验采样与划分五折"]
    init --> save_set["save_settings()"]

    loop --> single_fold["run_single_fold()"]
    loop --> sum_fold["summarize_fold()"]
    loop --> sum_exp["summarize_experiment()"]
    loop --> save_csv1["save_csv()"]

    final --> importance["summarize_importance()"]
    final --> save_csv2["save_csv()"]

```

## train.py（提供数据采样、训练、预测、评价等基础函数）
```mermaid
flowchart TD
    main["main.py:<br/>run_all_experiments()"]

    main --> load_meta["load_metadata_labels()"]
    main --> load_feat["load_feature_tables()"]
    main --> validate["validate_samples()"]
    main --> build_fold["build_fold()"]
    main --> run_fold["run_single_fold()"]

    run_fold --> build_train["build_train_data()"]
    run_fold --> train_rf["train_random_forest()"]
    run_fold --> feat_imp["extract_feature_importance()"]
    run_fold --> get_val["get_validation_images()"]
    run_fold --> eval_img["evaluate_single_image()"]
    run_fold --> bin_img["binary_to_image()"]

    build_train --> get_idx["get_train_indices()"]
    build_train --> build_mat["build_feature_matrix()"]

    train_rf --> build_rf["build_random_forest()"]
    train_rf --> fit["model.fit()"]

    feat_imp --> build_names["build_feature_names()"]
```

## model.py（在17年的数据集训练，作用在19年的数据）
```mermaid
flowchart TD
    main["main()"]

    main --> train_final["train_final_model()"]
    main --> dump["joblib.dump()"]
    main --> eval_final["evaluate_final_model()"]
    main --> summarize_test["summarize_test_results()"]
    main --> save_csv_main["save_csv()"]

    train_final --> tf_load_meta["train.py:<br/>load_metadata_labels()"]
    train_final --> tf_load_feat["train.py: load_feature_tables()"]
    train_final --> tf_validate["train.py: validate_samples()"]
    train_final --> tf_build_mat["train.py:<br/>build_feature_matrix()"]
    train_final --> tf_train_rf["train.py:<br/>train_random_forest()"]

    eval_final --> ef_load_meta["train.py:<br/>load_metadata_labels()"]
    eval_final --> ef_load_feat["train.py: load_feature_tables()"]
    eval_final --> ef_eval_single["train.py:<br/>evaluate_single_image()"]
    eval_final --> ef_get_gt["train.py: get_image_gt()"]
    eval_final --> ef_conf["confusion_matrix()"]
    eval_final --> ef_bin_img["train.py: binary_to_image()"]
    eval_final --> ef_imwrite["cv2.imwrite()"]
```
## papyrus_ablation.py（莎草纸消融实验）
```mermaid
flowchart TD
    main["main()"]

    main --> load_rf6["load_rf6_results()"]
    main --> run_exp["run_single_experiment()"]
    main --> add_err["add_error_rates()"]
    main --> summarize["summarize_results()"]
    main --> save_csv1["save_csv()"]

    load_rf6 --> check_ref["check_reference_settings()"]

    run_exp --> train_final["model.py: train_final_model()"]
    run_exp --> dump["joblib.dump()"]
    run_exp --> eval_final["model.py: evaluate_final_model()"]
    run_exp --> save_csv2["save_csv()"]
```
