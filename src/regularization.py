import torch


def sensitivity(m, x, q):
    z = m(x).ravel()
    # 有效感受野为最后 7 步，展平后每个样本有 7×33=231 个梯度分量。
    gradient = torch.autograd.grad(z.sum(), x, create_graph=True)[0][:, -7:, :].reshape(
        len(x), -1
    )
    # q 的列为正交基；q=None 表示约束全部输入方向。
    residual = gradient if q is None else gradient - (gradient @ q) @ q.T
    # 按被约束子空间的维数归一化能量。
    dim = gradient.shape[1] - (0 if q is None else q.shape[1])
    return residual.square().sum(1).mean() / dim
