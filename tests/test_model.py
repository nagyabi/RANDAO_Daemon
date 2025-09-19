import torch
from ai.model import Med1DNet, Small1DNet


def test_model_inference():
    single_out = Small1DNet(input_size=9, m=None).cuda()
    bin_array = torch.tensor([0, 1, 1, 0, 0, 1, 0, 1, 0]).cuda()
    batched_bin_array = torch.tensor(
        [[0, 1, 1, 0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1, 0, 1, 0]]
    ).cuda()
    alphas = torch.tensor([0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.33]).cuda()
    batched_alphas_array = torch.tensor(
        [
            [0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.33],
            [0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.33],
        ]
    ).cuda()
    out = single_out(bin_array, alphas)
    assert len(out) == 1
    b_out = single_out(batched_bin_array, batched_alphas_array)
    assert tuple(b_out.shape) == (2,)

    multi_out = Small1DNet(input_size=9, m=3).cuda()
    out = multi_out(bin_array, alphas)
    assert tuple(out.shape) == (1, 3)
    b_out = multi_out(batched_bin_array, batched_alphas_array)
    assert tuple(b_out.shape) == (2, 3)


def test_bigger_model_interface():
    single_out = Med1DNet(input_size=9, m=None).cuda()
    bin_array = torch.tensor([0, 1, 1, 0, 0, 1, 0, 1, 0]).cuda()
    batched_bin_array = torch.tensor(
        [[0, 1, 1, 0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1, 0, 1, 0]]
    ).cuda()
    alphas = torch.tensor([0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.33]).cuda()
    batched_alphas_array = torch.tensor(
        [
            [0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.33],
            [0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.23, 0.19, 0.33],
        ]
    ).cuda()
    out = single_out(bin_array, alphas)
    assert len(out) == 1
    b_out = single_out(batched_bin_array, batched_alphas_array)
    assert tuple(b_out.shape) == (2,)

    multi_out = Med1DNet(input_size=9, m=3).cuda()
    out = multi_out(bin_array, alphas)
    assert tuple(out.shape) == (1, 3)
    b_out = multi_out(batched_bin_array, batched_alphas_array)
    assert tuple(b_out.shape) == (2, 3)
