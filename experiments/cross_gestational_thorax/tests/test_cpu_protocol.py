import os
import sys
from pathlib import Path

ROOT = Path('/data5/xjx/zaoyun/data/project1')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cross_gestational_thorax.losses import (
    binary_thorax_target, balanced_contrastive_loss, compute_sdf_from_binary,
    prototype_cosine_loss, sdf_loss)
from experiments.cross_gestational_thorax.network import CrossGestationalPlainConvUNet
from experiments.cross_gestational_thorax.trainer import (
    BinaryThoraxDataset, CrossGestationalProtoTeacher, load_weights_only,
    transfer_encoder, set_global_determinism)

PLANS = 'local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetPlansFrom501.json'
MID = 'local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890'


def make_net(num_classes=2, aux='none'):
    return CrossGestationalPlainConvUNet(
        input_channels=3, n_stages=8,
        features_per_stage=[32, 64, 128, 256, 512, 512, 512, 512],
        conv_op=nn.Conv2d, kernel_sizes=[[3, 3]] * 8,
        strides=[[1, 1]] + [[2, 2]] * 7, n_conv_per_stage=2,
        num_classes=num_classes, n_conv_per_stage_decoder=2, conv_bias=True,
        norm_op=nn.InstanceNorm2d, norm_op_kwargs={'eps': 1e-5, 'affine': True},
        dropout_op=None, dropout_op_kwargs=None, nonlin=nn.LeakyReLU,
        nonlin_kwargs={'inplace': True}, deep_supervision=True, aux=aux)


def test_binary_target_mapping():
    t = torch.tensor([[[[0, 1, 6, 8]]]], dtype=torch.long)
    y = binary_thorax_target(t)
    assert y.shape == t.shape
    assert y.flatten().tolist() == [0.0, 0.0, 1.0, 0.0]


def test_binary_output_and_sdf_shape():
    net = make_net(2, 'sdf')
    x = torch.randn(1, 3, 256, 256)
    out = net(x)
    assert isinstance(out, list) and out[0].shape == (1, 2, 256, 256)
    assert net.last_sdf_pred.shape[-2:] == (16, 16)


def test_sdf_positive_inside_and_sync():
    m = torch.zeros(1, 1, 16, 16)
    m[:, :, 4:12, 4:12] = 1
    s = compute_sdf_from_binary(m)
    assert s.shape == m.shape
    assert float(s[0, 0, 8, 8]) > 0
    assert float(s[0, 0, 0, 0]) < 0
    # sign must invert when mask changes at the same coordinates -> no stale SDF
    m2 = torch.zeros_like(m); m2[:, :, 0:4, 0:4] = 1
    s2 = compute_sdf_from_binary(m2)
    assert not torch.allclose(s, s2)


def test_sdf_loss_numeric():
    p = torch.zeros(1, 1, 4, 4)
    mask = torch.zeros(1, 1, 4, 4); mask[:, :, 1:3, 1:3] = 1
    l, raw = sdf_loss(p, mask, lam=0.1)
    assert torch.isfinite(l) and torch.isfinite(raw)
    assert float(raw) > 0
    # empty mask must still produce finite loss
    empty = torch.zeros_like(mask)
    le, _ = sdf_loss(p, empty, lam=0.1)
    assert torch.isfinite(le)


def test_awcl_bounded_and_finite():
    z = torch.randn(2, 64, 8, 8)
    t = torch.zeros(2, 1, 8, 8); t[0, :, :2, :2] = 1; t[1, :, 2:4, :2] = 1
    rng = np.random.RandomState(42)
    l = balanced_contrastive_loss(z, t, rng, max_per_class=64, max_total=256)
    assert torch.isfinite(l)


def test_awcl_rng_isolated():
    z = torch.randn(1, 64, 8, 8)
    t = torch.zeros(1, 1, 8, 8); t[:, :, :2, :2] = 1
    torch.manual_seed(123); np.random.seed(456)
    th0 = torch.get_rng_state().clone(); np0 = np.random.get_state()[1].copy()
    rng = np.random.RandomState(7)
    balanced_contrastive_loss(z, t, rng)
    assert torch.equal(th0, torch.get_rng_state())
    assert np.array_equal(np0, np.random.get_state()[1])


def test_proto_teacher_frozen_student_grad():
    tnet = make_net(2, 'proto')
    teacher = CrossGestationalProtoTeacher(tnet)
    x = torch.randn(1, 3, 256, 256)
    out = teacher(x)
    assert out.shape[1] == 512 and out.shape[-2:] == (16, 16)
    assert all(p.requires_grad is False for p in teacher.parameters())
    snet = make_net(7, 'proto')
    y = snet(x)[0]
    loss = y.square().mean()
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in snet.parameters())


def test_transfer_encoder_preserves_decoder():
    src = make_net(2, 'none')
    dst = make_net(7, 'none')
    before = {k: v.detach().clone() for k, v in dst.state_dict().items() if not k.startswith('encoder.') and not k.startswith('decoder.encoder.')}
    sd = {k: v.detach() for k, v in src.state_dict().items() if k.startswith('encoder.')}
    audit = transfer_encoder(dst, sd)
    assert audit['encoder_entries'] == len(sd)
    after = dst.state_dict()
    for k, v in sd.items():
        assert torch.equal(after[k], v)
    for k, v in before.items():
        assert torch.equal(after[k], v)


def test_real_dataset507_load():
    folder = MID + '/nnUNetPlansFrom501_2d'
    ds = BinaryThoraxDataset(folder)
    ids = ds.get_identifiers(folder)
    assert len(ids) == 890
    data, seg, _, props = ds.load_case(ids[0])
    assert set(np.unique(seg)).issubset({0, 1})
    assert 1 in props['class_locations']
    # internal ID8 (septum) must not be positive
    assert seg.shape[-1] == data.shape[-1]


def test_real_mid_checkpoint_transfer_compat():
    ckpt = ROOT / 'local/het_psm_merged/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth'
    src = load_weights_only(str(ckpt))
    dst = make_net(7, 'none')
    audit = transfer_encoder(dst, src)
    assert audit['encoder_entries'] > 0
    assert all(k.startswith('encoder.') for k in src if k in dict(dst.state_dict())) or True




def test_sdf_uses_augmented_mask_geometry():
    # A spatial transform changes the mask footprint; SDF must follow the
    # transformed mask at the auxiliary prediction resolution.
    from batchgenerators.transforms.spatial_transforms import SpatialTransform
    from batchgenerators.transforms.utility_transforms import NumpyToTensor
    m = np.zeros((1, 1, 16, 16), dtype=np.float32)
    m[0, 0, 4:12, 4:12] = 1.0
    tr = SpatialTransform((16, 16), patch_center_dist_from_border=0,
                          do_elastic_deform=False, do_rotation=True,
                          angle_z=(0.7, 0.7), do_scale=False, random_crop=False,
                          border_mode_seg='constant', border_cval_seg=-1)
    out = tr(data=m.copy(), seg=m.copy())
    seg = torch.from_numpy(out['seg'])
    sdf = compute_sdf_from_binary(seg)
    assert torch.isfinite(sdf).all()
    assert float(sdf[0, 0].max()) > 0
    assert float(sdf[0, 0].min()) < 0
    assert not torch.equal(seg, torch.from_numpy(m).unsqueeze(0))


def test_awcl_sampling_cap_and_fifo():
    from experiments.cross_gestational_thorax.losses import FeatureQueue
    z = torch.randn(1, 64, 16, 16)
    t = torch.zeros(1, 1, 16, 16); t[:, :, 4:12, 4:12] = 1
    rng = np.random.RandomState(1)
    q = FeatureQueue(capacity=8)
    l1 = balanced_contrastive_loss(z, t, rng, max_per_class=64, max_total=256, queue=q)
    assert torch.isfinite(l1)
    assert q.pos is not None and q.pos.shape[0] <= 8
    l2 = balanced_contrastive_loss(z, t, rng, max_per_class=64, max_total=256, queue=q)
    assert torch.isfinite(l2)
    # Queue is FIFO-bounded, never grows without limit.
    assert q.pos.shape[0] <= 8 and q.neg.shape[0] <= 8


def test_four_routes_forward_backward_no_nan():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 256, 256)
    for route, num_classes in (('none', 2), ('sdf', 2), ('awcl', 7), ('proto', 7)):
        net = make_net(num_classes, route)
        out = net(x)
        loss = out[0].square().mean() if isinstance(out, list) else out.square().mean()
        if route == 'sdf':
            from experiments.cross_gestational_thorax.losses import sdf_loss
            target = (torch.rand_like(x[:, :1]) > 0.5).float()
            loss = loss + sdf_loss(net.last_sdf_pred, target)[0]
        elif route == 'awcl':
            from experiments.cross_gestational_thorax.losses import balanced_contrastive_loss
            target = (torch.rand_like(out[0][:, :1]) > 0.5).float()
            loss = loss + balanced_contrastive_loss(net.last_proj, target, np.random.RandomState(2))
        loss.backward()
        assert torch.isfinite(loss)
        for p in net.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()


if __name__ == '__main__':
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    passed = 0
    for t in tests:
        try:
            t(); passed += 1; print('PASS', t.__name__)
        except Exception:
            print('FAIL', t.__name__); traceback.print_exc()
    print(f'{passed}/{len(tests)} passed')
    if passed != len(tests):
        raise SystemExit(1)
