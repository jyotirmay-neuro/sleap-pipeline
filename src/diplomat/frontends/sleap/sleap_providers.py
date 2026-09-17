from abc import ABC, abstractmethod
from io import BytesIO
from typing import List, Optional, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import correlate1d
from typing_extensions import TypedDict

from diplomat.processing import TrackingData
from diplomat.utils.lazy_import import resolve_lazy_imports

from .run_utils import _dict_get_path
from .sleap_imports import omegaconf, sleap_nn, torch


class SleapMetadata(TypedDict):
    bp_names: List[str]
    skeleton: Optional[List[Tuple[str, str]]]
    input_scaling: float
    sigma: float
    batch_size: int


Configs = List[Tuple[str, dict]]


# noinspection PyTypeChecker
def _normalize_edges(edge_list) -> List[Tuple[str, str]]:
    return sorted({tuple(sorted([str(a), str(b)])) for a, b in edge_list})


_HEAD_PRIORITY = (
    "centered_instance",
    "multi_class_topdown",
    "bottomup",
    "multi_class_bottomup",
    "single_instance",
    "centroid",
)


def _cfg_get(cfg, dotted: str, default=None):
    """Read a dotted path out of a sleap-nn OmegaConf config (or plain dict)."""
    return _dict_get_path(cfg, dotted.split("."), default)


def _model_type_of(cfg, candidates) -> str:
    """Return the name of the first head config present in ``cfg``."""
    for path in candidates:
        if _dict_get_path(cfg, path) is not None:
            return path[-1]
    raise ValueError("No supported head configuration found in the model config!")


def sleap_metadata_from_config(configs: Configs) -> SleapMetadata:
    """Pull body parts, skeleton and scaling info out of sleap-nn configs.

    sleap-nn keeps this under ``data_config`` and ``model_config.head_configs``,
    unlike SLEAP <= 1.4, which used ``data.labels.skeletons`` and ``model.heads``.
    """
    parts = None
    edge_list = None

    for _, cfg in configs:
        skeletons = _cfg_get(cfg, "data_config.skeletons")
        if not skeletons:
            continue
        skeleton = skeletons[0]
        parts = [
            str(_cfg_get(node, "name")) for node in (_cfg_get(skeleton, "nodes") or [])
        ]
        edge_list = _normalize_edges(
            (_cfg_get(edge, "source.name"), _cfg_get(edge, "destination.name"))
            for edge in (_cfg_get(skeleton, "edges") or [])
        )
        break

    input_scaling = 1.0
    sigma = None
    batch_size = 4
    best_rank = len(_HEAD_PRIORITY)

    # Several configs may be passed (a top-down pair, say). Prefer the model
    # that actually emits body-part confidence maps over the centroid model.
    for _, cfg in configs:
        heads = _cfg_get(cfg, "model_config.head_configs")
        if heads is None:
            continue
        for head_name in _HEAD_PRIORITY:
            head = _cfg_get(heads, head_name)
            if head is None:
                continue
            rank = _HEAD_PRIORITY.index(head_name)
            if rank >= best_rank:
                continue
            confmaps = _cfg_get(head, "confmaps", head)
            head_sigma = _cfg_get(confmaps, "sigma")
            if head_sigma is None:
                continue

            best_rank = rank
            sigma = float(head_sigma)
            input_scaling = float(
                _cfg_get(cfg, "data_config.preprocessing.scale", 1.0) or 1.0
            )
            batch_size = int(
                _cfg_get(cfg, "trainer_config.train_data_loader.batch_size", 4) or 4
            )
            head_parts = _cfg_get(confmaps, "part_names")
            if head_parts:
                parts = [str(p) for p in head_parts]

    if sigma is None:
        raise ValueError("Unable to find needed model info!")
    if parts is None:
        raise ValueError("Unable to find a list of parts in the config files passed!")

    return SleapMetadata(
        bp_names=parts,
        skeleton=edge_list,
        input_scaling=input_scaling,
        sigma=sigma,
        batch_size=batch_size,
    )



class SleapModelExtractor(ABC):
    """
    Takes a SLEAP Predictor, and modifies it so that it outputs TrackingData instead of SLEAP predictions.
    """

    @classmethod
    def can_build(cls, models: Configs) -> bool:
        return False

    @abstractmethod
    def __init__(
        self, models: Configs, device: str, refinement_kernel_size: int, **kwargs
    ):
        if not self.can_build(models):
            raise ValueError("Unable to build with passed model configuration!")
        self.__p = models

    def get_metadata(self) -> SleapMetadata:
        return sleap_metadata_from_config(self.__p)

    @abstractmethod
    def extract(
        self, data: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        pass


def _fix_conf_map(conf_map: np.ndarray) -> np.ndarray:
    return np.clip(conf_map, 0, 1)


def _get_config_paths(cfg, paths, default=None):
    return [_dict_get_path(cfg, path, default) for path in paths]


_LIGHTNING_MODULES = {
    "centroid": "CentroidLightningModule",
    "centered_instance": "TopDownCenteredInstanceLightningModule",
    "multi_class_topdown": "TopDownCenteredInstanceMultiClassLightningModule",
    "single_instance": "SingleInstanceLightningModule",
    "bottomup": "BottomUpLightningModule",
    "multi_class_bottomup": "BottomUpMultiClassLightningModule",
}

_CONFMAP_HEAD_KEYS = (
    "MultiInstanceConfmapsHead",
    "CenteredInstanceConfmapsHead",
    "SingleInstanceConfmapsHead",
    "CentroidConfmapsHead",
)


@resolve_lazy_imports
def _load_lightning_model(model_dir: str, cfg, model_type: str, device: str):
    """Load a trained sleap-nn model the way sleap-nn's own predictors do."""
    from pathlib import Path

    # Imported here rather than through the module-level lazy importer: that
    # only resolves the top-level `sleap_nn` package, not its submodules.
    from sleap_nn.config.utils import get_backbone_type_from_cfg
    from sleap_nn.training import lightning_modules

    cls = getattr(lightning_modules, _LIGHTNING_MODULES[model_type])

    checkpoint = Path(model_dir) / "best.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No best.ckpt found in model directory: {model_dir}")

    trainer = cfg.trainer_config
    mining = trainer.online_hard_keypoint_mining

    model = cls.load_from_checkpoint(
        checkpoint_path=str(checkpoint),
        model_type=model_type,
        backbone_type=get_backbone_type_from_cfg(cfg),
        backbone_config=cfg.model_config.backbone_config,
        head_configs=cfg.model_config.head_configs,
        pretrained_backbone_weights=None,
        pretrained_head_weights=None,
        init_weights=cfg.model_config.init_weights,
        lr_scheduler=trainer.lr_scheduler,
        online_mining=mining.online_mining,
        hard_to_easy_ratio=mining.hard_to_easy_ratio,
        min_hard_keypoints=mining.min_hard_keypoints,
        max_hard_keypoints=mining.max_hard_keypoints,
        loss_scale=mining.loss_scale,
        optimizer=trainer.optimizer_name,
        learning_rate=trainer.optimizer.lr,
        amsgrad=trainer.optimizer.amsgrad,
        map_location=device,
    )
    return model.eval().to(device)


@resolve_lazy_imports
def _run_model(model, images: np.ndarray, cfg, device: str) -> Tuple[np.ndarray, float]:
    """Run a sleap-nn model over NHWC images, returning NHWC confmaps + downscale.

    sleap-nn's LightningModules take rank-5 ``(B, 1, C, H, W)`` tensors, do their
    own normalisation on the GPU (accepting uint8 or 0-255 floats), and return
    the head output directly. The returned downscale is in original-image pixels
    per output cell, which is what DIPLOMAT's TrackingData expects.
    """
    scale = float(_cfg_get(cfg, "data_config.preprocessing.scale", 1.0) or 1.0)
    max_stride = int(
        _cfg_get(cfg, "model_config.backbone_config.unet.max_stride", 1) or 1
    )

    x = torch.from_numpy(np.ascontiguousarray(images)).to(device)
    x = x.permute(0, 3, 1, 2).float()  # NHWC -> NCHW

    if bool(_cfg_get(cfg, "data_config.preprocessing.ensure_grayscale", False)):
        if x.shape[1] > 1:
            x = x.mean(dim=1, keepdim=True)
    elif bool(_cfg_get(cfg, "data_config.preprocessing.ensure_rgb", False)):
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)

    if scale != 1.0:
        x = torch.nn.functional.interpolate(
            x, scale_factor=scale, mode="bilinear", align_corners=False
        )
    scaled_h, scaled_w = int(x.shape[2]), int(x.shape[3])

    # The backbone needs spatial dims divisible by its max stride.
    pad_h = (max_stride - scaled_h % max_stride) % max_stride
    pad_w = (max_stride - scaled_w % max_stride) % max_stride
    if pad_h or pad_w:
        x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h))

    with torch.no_grad():
        confmaps = model(x.unsqueeze(1))

    if isinstance(confmaps, dict):
        for key in _CONFMAP_HEAD_KEYS:
            if key in confmaps:
                confmaps = confmaps[key]
                break
        else:
            confmaps = next(iter(confmaps.values()))

    confmaps = confmaps.detach().cpu().numpy().transpose(0, 2, 3, 1)  # NCHW -> NHWC

    row_stride = x.shape[2] / confmaps.shape[1]
    col_stride = x.shape[3] / confmaps.shape[2]
    downscale = row_stride / scale
    # Drop output cells that only cover the padding we added.
    confmaps = confmaps[
        :,
        : int(np.ceil(scaled_h / row_stride)),
        : int(np.ceil(scaled_w / col_stride)),
    ]

    return _fix_conf_map(confmaps), downscale


def _cap_peaks_per_frame(crop_centers, confmaps, stride, max_per_frame):
    """Keep only the ``max_per_frame`` strongest peaks in each frame.

    Without this a noisy frame can emit hundreds of centroids, and every one of
    them costs a crop through the centered-instance model.
    """
    if not max_per_frame:
        return crop_centers

    batch, rows, cols, parts = crop_centers
    if len(batch) == 0:
        return crop_centers

    row_idx = np.clip(
        np.round(rows / stride - 0.5).astype(int), 0, confmaps.shape[1] - 1
    )
    col_idx = np.clip(
        np.round(cols / stride - 0.5).astype(int), 0, confmaps.shape[2] - 1
    )
    scores = confmaps[batch, row_idx, col_idx, parts]

    keep = []
    for frame in np.unique(batch):
        selected = np.nonzero(batch == frame)[0]
        if len(selected) > max_per_frame:
            selected = selected[np.argsort(scores[selected])[::-1][:max_per_frame]]
        keep.append(selected)

    keep = np.sort(np.concatenate(keep))
    return (batch[keep], rows[keep], cols[keep], parts[keep])


class BottomUpModelExtractor(SleapModelExtractor):
    MODEL_CONFIGS = [
        ("model_config", "head_configs", "bottomup"),
        ("model_config", "head_configs", "multi_class_bottomup"),
        ("model_config", "head_configs", "single_instance"),
    ]

    @classmethod
    def can_build(cls, models: Configs) -> bool:
        return len(models) == 1 and any(
            _get_config_paths(models[0][1], cls.MODEL_CONFIGS)
        )

    def __init__(
        self, models: Configs, device: str, refinement_kernel_size: int, **kwargs
    ):
        super().__init__(models, device, refinement_kernel_size, **kwargs)
        self._config_path, self._config = models[0]
        self._device = device
        self._refinement_kernel_size = refinement_kernel_size
        self._model = _load_lightning_model(
            self._config_path,
            self._config,
            _model_type_of(self._config, self.MODEL_CONFIGS),
            device,
        )

    def extract(
        self, data: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        confmaps, downscale = _run_model(self._model, data, self._config, self._device)
        offsets = (
            _create_integral_offsets(confmaps, downscale, self._refinement_kernel_size)
            if self._refinement_kernel_size > 1
            else None
        )
        return confmaps, offsets, downscale


class TopDownModelExtractor(SleapModelExtractor):
    CENTROID_MODELS = [
        ("model_config", "head_configs", "centroid"),
    ]
    CENTERED_INST_MODELS = [
        ("model_config", "head_configs", "centered_instance"),
        ("model_config", "head_configs", "multi_class_topdown"),
    ]

    @classmethod
    def can_build(cls, models: Configs) -> bool:
        return (
            len(models) == 2
            and any(
                found
                for _, cfg in models
                for found in _get_config_paths(cfg, cls.CENTROID_MODELS)
            )
            and any(
                found
                for _, cfg in models
                for found in _get_config_paths(cfg, cls.CENTERED_INST_MODELS)
            )
        )

    def __init__(
        self,
        models: Configs,
        device: str,
        refinement_kernel_size: int,
        peak_threshold: float = 0.1,
        peak_slack: float = 2.0,
        max_instances: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(models, device, refinement_kernel_size, **kwargs)
        self._device = device
        self._refinement_kernel_size = refinement_kernel_size
        self._peak_threshold = peak_threshold
        self._peak_slack = max(1.0, float(peak_slack))
        self._max_instances = max_instances

        self._centroid_cfg = None
        self._cent_inst_cfg = None
        self._centroid_model = None
        self._cent_inst_model = None
        self._crop_size = None

        for path, cfg in models:
            if any(_get_config_paths(cfg, self.CENTROID_MODELS)):
                self._centroid_cfg = cfg
                self._centroid_model = _load_lightning_model(
                    path, cfg, "centroid", device
                )
            if any(_get_config_paths(cfg, self.CENTERED_INST_MODELS)):
                crop_size = _cfg_get(cfg, "data_config.preprocessing.crop_size")
                if crop_size is None:
                    raise ValueError("Provided top-down model doesn't have crop size!")
                self._crop_size = int(crop_size)
                self._cent_inst_cfg = cfg
                self._cent_inst_model = _load_lightning_model(
                    path, cfg, _model_type_of(cfg, self.CENTERED_INST_MODELS), device
                )

        if self._centroid_model is None or self._cent_inst_model is None:
            raise ValueError(
                "A top-down setup needs both a centroid and a centered-instance model."
            )

        self._n_parts = len(self.get_metadata()["bp_names"])
        # Resolve the instance downscale once, from a dummy crop, so the stride
        # we report stays identical on frames where nothing is detected.
        probe = np.zeros((1, self._crop_size, self._crop_size, 1), dtype=np.float32)
        _, self._inst_downscale = _run_model(
            self._cent_inst_model, probe, self._cent_inst_cfg, device
        )

    def extract(
        self, orig_img: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        batch_size, height, width = orig_img.shape[:3]

        # Stage 1 -- find centroids over the whole frame.
        confs, centroid_downscale = _run_model(
            self._centroid_model, orig_img, self._centroid_cfg, self._device
        )
        if _on_gpu(self._device):
            crop_centers = _local_peak_estimation_torch(
                confs,
                centroid_downscale,
                local_search_area=5,
                threshold=self._peak_threshold,
                integral_refinement=self._refinement_kernel_size,
                device=self._device,
            )
        else:
            crop_centers = _local_peak_estimation(
                confs,
                None,
                centroid_downscale,
                local_search_area=5,
                threshold=self._peak_threshold,
                integral_refinement=self._refinement_kernel_size,
            )
        # Deliberately allow more centroids than there are animals. DIPLOMAT
        # does not want one detection per animal - it wants a probability map
        # that Viterbi picks a path through, and it already caps cells itself
        # via max_cells_per_frame. Capping here at exactly num_outputs gives it
        # no slack: a real animal with a weak peak loses its slot to a spurious
        # strong one, and the animal is then occluded for that frame. Measured
        # on a 6-animal session, this stage returned 4.91 peaks/frame.
        crop_centers = _cap_peaks_per_frame(
            crop_centers, confs, centroid_downscale,
            int(np.ceil(self._max_instances * self._peak_slack)),
        )

        conf_h = int(np.ceil(height / self._inst_downscale) + 1)
        conf_w = int(np.ceil(width / self._inst_downscale) + 1)

        if len(crop_centers[0]) == 0:
            empty = np.zeros(
                (batch_size, conf_h, conf_w, self._n_parts), dtype=np.float32
            )
            return empty, None, self._inst_downscale

        # Stage 2 -- body parts within a crop around each centroid.
        crops = _extract_crops(orig_img, crop_centers, self._crop_size)
        crop_confs, inst_downscale = _run_model(
            self._cent_inst_model, crops[..., None], self._cent_inst_cfg, self._device
        )
        n_crops, crop_h, crop_w, n_parts = crop_confs.shape

        # _restore_crops paints one (crop_h, crop_w) plane per entry and uses the
        # part index to choose the destination channel, so each (crop, body part)
        # pair has to become its own entry.
        batch, rows, cols, _ = crop_centers
        flat_crops = crop_confs.transpose(0, 3, 1, 2).reshape(
            n_crops * n_parts, crop_h, crop_w
        )
        canvas_shape = (batch_size, conf_h, conf_w, n_parts)
        entries = (
            np.repeat(batch, n_parts),
            np.repeat(rows, n_parts) / inst_downscale,
            np.repeat(cols, n_parts) / inst_downscale,
            np.tile(np.arange(n_parts), n_crops),
        )

        if _on_gpu(self._device):
            # The canvas is full resolution and nearly all zero; it stays on the
            # GPU, and tracking copies back only the cells it keeps.
            canvas = _restore_crops_torch(canvas_shape, entries, flat_crops, self._device)
            offsets = (
                _integral_offsets_on_device(
                    canvas, inst_downscale, self._refinement_kernel_size
                )
                if self._refinement_kernel_size > 1
                else None
            )
            return torch.clamp(canvas, 0, 1), offsets, inst_downscale

        canvas = _restore_crops(canvas_shape, entries, flat_crops)
        offsets = (
            _create_integral_offsets(canvas, inst_downscale, self._refinement_kernel_size)
            if self._refinement_kernel_size > 1
            else None
        )
        return _fix_conf_map(canvas), offsets, inst_downscale




EXTRACTORS = [
    BottomUpModelExtractor,
    TopDownModelExtractor,
]


def _convolve_2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Fast-ish manual 2D convolution written using numpy's sliding windows implementation.
    """
    pad_h = kernel.shape[-2] - 1
    pad_w = kernel.shape[-1] - 1
    img = np.pad(
        img,
        (
            (0, 0),
            (pad_h // 2, pad_h - pad_h // 2),
            (pad_w // 2, pad_w - pad_w // 2),
            (0, 0),
        ),
    )
    conv_view = sliding_window_view(img, (kernel.shape[0], kernel.shape[1]), (1, 2))
    return np.einsum("...ij,...kij->...k", conv_view, kernel)


def _local_peak_estimation(
    img: np.ndarray,
    offsets: Optional[np.ndarray],
    stride: float,
    local_search_area: int,
    threshold: float,
    integral_refinement: int = 0,
):
    pad = local_search_area - 1
    h_pad = pad // 2
    padded = np.pad(img, ((0, 0), (h_pad, pad - h_pad), (h_pad, pad - h_pad), (0, 0)))
    conv_view = sliding_window_view(
        padded, (local_search_area, local_search_area), (1, 2)
    )
    center_idx = (local_search_area * local_search_area - 1) // 2
    conv_view = conv_view.reshape(
        conv_view.shape[:-2] + (local_search_area * local_search_area,)
    )

    # A peak is a cell that IS the maximum of its local window. Comparing
    # against the unpadded img keeps this aligned with conv_view, whose
    # sliding-window reduction already restores the original spatial shape.
    peaks = (center_idx == np.argmax(conv_view, axis=-1, keepdims=False)) & (
        img > threshold
    )
    rb, r_row, r_col, rp = np.nonzero(peaks)

    if len(rb) == 0:
        # Nothing cleared the threshold in this batch, e.g. every animal hidden.
        # Cutting refinement windows around zero peaks took np.min of an empty
        # array and ended the whole run; callers already handle no peaks.
        empty = np.zeros(0, dtype=np.float32)
        return (rb, empty, empty.copy(), rp)

    if offsets is not None:
        offsets_per_crop = offsets[rb, r_row, r_col, rp]
    elif integral_refinement > 1:
        if integral_refinement % 2 == 0:
            integral_refinement += 1
        kernel = _get_integral_offset_kernels(integral_refinement, stride, img.dtype)
        kernel = kernel.reshape(3, integral_refinement, integral_refinement)
        # _extract_crops starts a crop at floor(centre - size / 2), so a whole
        # cell index has to be nudged by half a cell to land in the middle of
        # an odd-sized window.
        neighborhoods = _extract_crops(
            img, [rb, r_row + 0.5, r_col + 0.5, rp], integral_refinement
        )
        # (M, k, k) x (3, k, k) summed over the window -> (M, 3), the x and y
        # weighted-position sums followed by the plain weight sum.
        moments = np.sum(neighborhoods[:, None] * kernel[None], axis=(-2, -1))
        with np.errstate(divide="ignore", invalid="ignore"):
            offsets_per_crop = np.nan_to_num(moments[:, :2] / moments[:, 2:])
    else:
        offsets_per_crop = np.zeros((len(r_row), 2), dtype=np.float32)

    # Offset channel 0 is the x (column) component and channel 1 the y (row)
    # component -- see _get_integral_offset_kernels, which stacks
    # [x_kernel, y_kernel, ones]. Consumers (_extract_crops / _restore_crops)
    # unpack this tuple as (batch, row, column, part), so row must come first.
    true_row = (r_row + 0.5) * stride + offsets_per_crop[:, 1]
    true_col = (r_col + 0.5) * stride + offsets_per_crop[:, 0]

    return (rb, true_row, true_col, rp)


def _interpolate_crop(x: np.ndarray, y: np.ndarray, crops: np.ndarray) -> np.ndarray:
    crops = np.pad(crops, ((0, 0), (1, 1), (1, 1)))
    x = np.reshape(x % 1, [-1, 1, 1])
    y = np.reshape(y % 1, [-1, 1, 1])

    # With one cell of padding on each side, the unshifted sample is [1:-1],
    # not [:-1] -- the latter is offset by one and yields an array one cell
    # larger than the crop it is meant to reproduce. `x` is the column
    # fraction and `y` the row fraction, and the first spatial axis is the row.
    return (
        x * y * crops[:, 2:, 2:]
        + (1 - x) * y * crops[:, 2:, 1:-1]
        + x * (1 - y) * crops[:, 1:-1, 2:]
        + (1 - x) * (1 - y) * crops[:, 1:-1, 1:-1]
    )


def _restore_crops(
    img_shape: tuple,
    crop_centers: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    crops: np.ndarray,
):
    batch, y, x, part = crop_centers
    crop_h, crop_w = crops.shape[-2:]
    y = np.clip(y, 0, img_shape[1])
    x = np.clip(x, 0, img_shape[2])
    crop_start_x = np.floor(x - crop_w / 2).astype(int)
    crop_end_x = crop_start_x + crop_w
    crop_start_y = np.floor(y - crop_h / 2).astype(int)
    crop_end_y = crop_start_y + crop_h

    pad_x = (
        -min(0, np.min(crop_start_x)),
        max(img_shape[2], np.max(crop_end_x)) - img_shape[2],
    )
    pad_y = (
        -min(0, np.min(crop_start_y)),
        max(img_shape[1], np.max(crop_end_y)) - img_shape[1],
    )

    img = np.zeros(
        (
            img_shape[0],
            img_shape[1] + sum(pad_y),
            img_shape[2] + sum(pad_x),
            img_shape[3],
        ),
        dtype=np.float32,
    )

    crop_shift_x = np.reshape(crop_start_x + pad_x[0], (-1, 1, 1))
    crop_shift_y = np.reshape(crop_start_y + pad_y[0], (-1, 1, 1))
    gy, gx = np.ogrid[0:crop_h, 0:crop_w]

    img[
        np.reshape(batch, (-1, 1, 1)),
        crop_shift_y + gy,
        crop_shift_x + gx,
        np.reshape(part, (-1, 1, 1)),
    ] = _interpolate_crop(x - crop_w / 2, y - crop_h / 2, crops)

    return img[
        :, pad_y[0] : img.shape[1] - pad_y[1], pad_x[0] : img.shape[2] - pad_x[1], :
    ]


def _extract_crops(
    img: np.ndarray,
    crop_centers: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    crop_size: int,
):
    batch, y, x, part = crop_centers
    y = np.clip(y, 0, img.shape[1])
    x = np.clip(x, 0, img.shape[2])
    crop_start_x = np.floor(x - crop_size / 2).astype(int)
    crop_end_x = crop_start_x + crop_size
    crop_start_y = np.floor(y - crop_size / 2).astype(int)
    crop_end_y = crop_start_y + crop_size

    pad_x = (
        -min(0, np.min(crop_start_x)),
        max(img.shape[2], np.max(crop_end_x)) - img.shape[2],
    )
    pad_y = (
        -min(0, np.min(crop_start_y)),
        max(img.shape[1], np.max(crop_end_y)) - img.shape[1],
    )

    if any(v != 0 for pad in [pad_x, pad_y] for v in pad):
        img = np.pad(img, ((0, 0), pad_y, pad_x, (0, 0)))

    crop_shift_x = np.reshape(crop_start_x + pad_x[0], (-1, 1, 1))
    crop_shift_y = np.reshape(crop_start_y + pad_y[0], (-1, 1, 1))
    gy, gx = np.ogrid[0:crop_size, 0:crop_size]

    # Indexing magic...
    crops = img[
        np.reshape(batch, (-1, 1, 1)),
        crop_shift_y + gy,
        crop_shift_x + gx,
        np.reshape(part, (-1, 1, 1)),
    ]
    return crops


def _get_integral_offset_kernels(
    kernel_size: int, stride: float, dtype: np.dtype = np.float32
):
    # Construct kernels for computing centers of mass computed around a point...
    kernel_half = (kernel_size - 1) // 2
    y_kernel, x_kernel = [
        v * stride
        for v in np.mgrid[
            -kernel_half : kernel_half + 1, -kernel_half : kernel_half + 1
        ]
    ]
    # Simple summation kernel, adds all values in an area...
    ones_kernel = np.ones((kernel_size, kernel_size), dtype=dtype)
    return (
        np.stack([x_kernel, y_kernel, ones_kernel], axis=0)
        .reshape((3, 1, *x_kernel.shape))
        .astype(dtype)
    )


def _create_integral_offsets(
    probs: np.ndarray, stride: float, kernel_size: int
) -> np.ndarray:
    """
    Compute estimated offsets for parts based on confidence values in source map. Does this via a
    center-of-mass style calculation locally for each pixel.
    """
    # Concept: We can do localized position integration via 3 convolutions...
    # Two kernels for summing positions * weights in
    if kernel_size % 2 == 0:
        kernel_size += 1

    # The square window is separable: both position kernels are a ramp along
    # one axis and a constant along the other, so the whole thing is six 1-D
    # correlations instead of materialising a (batch, h, w, part, k, k) window
    # view and contracting it. On a 790x1192x3 canvas with k=5 that view holds
    # ~70M elements per frame and dominated the runtime of the entire pipeline.
    half = (kernel_size - 1) // 2
    ramp = (np.arange(kernel_size, dtype=probs.dtype) - half) * stride
    ones = np.ones(kernel_size, dtype=probs.dtype)

    # Axis 1 is the row (y) axis, axis 2 the column (x) axis. correlate1d, not
    # convolve1d: the window contraction being replaced is a correlation, and
    # flipping the ramp would negate the offsets.
    row_summed = correlate1d(probs, ones, axis=1, mode="constant")
    col_summed = correlate1d(probs, ones, axis=2, mode="constant")

    weights = correlate1d(row_summed, ones, axis=2, mode="constant")
    x_moments = correlate1d(row_summed, ramp, axis=2, mode="constant")
    y_moments = correlate1d(col_summed, ramp, axis=1, mode="constant")

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(
            np.stack([x_moments, y_moments], axis=-1) / weights[..., None]
        )


# ── GPU versions of the two costly post-processing steps ─────────────────────
#
# Only the neural networks used to run on the GPU. Their confidence maps came
# back to the CPU, where refining peaks over every cell of a full-resolution
# canvas took 78% of inference time and finding the peaks another 9%, with the
# GPU idle. These are the same computations in torch, giving the same results
# (to float32 rounding), and are used whenever the models run on a CUDA device.


def _on_gpu(device) -> bool:
    return str(device).startswith("cuda")


@resolve_lazy_imports
def _local_peak_estimation_torch(
    img: np.ndarray,
    stride: float,
    local_search_area: int,
    threshold: float,
    integral_refinement: int,
    device: str,
):
    """_local_peak_estimation computed on the GPU.

    Keeps its rules exactly: a cell is a peak when it is the first maximum of
    its zero-padded window and clears the threshold, and a refinement window is
    centred on the peak cell. Peaks come back in the same order as numpy's
    nonzero over (batch, row, column, part).
    """
    functional = torch.nn.functional
    batch, height, width, parts = img.shape
    x = (
        torch.as_tensor(np.ascontiguousarray(img), device=device)
        .permute(0, 3, 1, 2)
        .reshape(batch * parts, 1, height, width)
    )

    pad = local_search_area - 1
    h_pad = pad // 2
    windows = functional.unfold(
        functional.pad(x, (h_pad, pad - h_pad, h_pad, pad - h_pad)),
        kernel_size=local_search_area,
    )  # (batch * parts, k * k, height * width)
    centre = (local_search_area * local_search_area - 1) // 2
    is_peak = (windows.argmax(dim=1) == centre) & (
        x.reshape(batch * parts, height * width) > threshold
    )
    del windows
    plane, position = torch.nonzero(is_peak, as_tuple=True)

    rb = (plane // parts).cpu().numpy().astype(np.int64)
    rp = (plane % parts).cpu().numpy().astype(np.int64)
    r_row = (position // width).cpu().numpy().astype(np.int64)
    r_col = (position % width).cpu().numpy().astype(np.int64)
    order = np.lexsort((rp, r_col, r_row, rb))

    if len(rb) == 0:
        empty = np.zeros(0, dtype=np.float32)
        return (rb, empty, empty.copy(), rp)

    if integral_refinement > 1:
        if integral_refinement % 2 == 0:
            integral_refinement += 1
        half = (integral_refinement - 1) // 2
        neighbourhoods = functional.unfold(
            functional.pad(x, (half, half, half, half)), kernel_size=integral_refinement
        )[plane, :, position]  # (peaks, k * k), rows first, as in the numpy version
        kernel = torch.as_tensor(
            _get_integral_offset_kernels(integral_refinement, stride, img.dtype).reshape(
                3, integral_refinement * integral_refinement
            ),
            device=device,
        )
        moments = (neighbourhoods @ kernel.T).cpu().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            offsets_per_crop = np.nan_to_num(moments[:, :2] / moments[:, 2:])
    else:
        offsets_per_crop = np.zeros((len(rb), 2), dtype=np.float32)

    rb, rp, r_row, r_col = rb[order], rp[order], r_row[order], r_col[order]
    offsets_per_crop = offsets_per_crop[order]
    true_row = (r_row + 0.5) * stride + offsets_per_crop[:, 1]
    true_col = (r_col + 0.5) * stride + offsets_per_crop[:, 0]
    return (rb, true_row, true_col, rp)


@resolve_lazy_imports
def _create_integral_offsets_torch(
    probs: np.ndarray, stride: float, kernel_size: int, device: str
) -> np.ndarray:
    """_create_integral_offsets computed on the GPU: the same six 1-D correlations."""
    return (
        _integral_offsets_on_device(
            torch.as_tensor(np.ascontiguousarray(probs), device=device),
            stride,
            kernel_size,
        )
        .contiguous()
        .cpu()
        .numpy()
    )


@resolve_lazy_imports
def _integral_offsets_on_device(probs, stride: float, kernel_size: int):
    """
    The six 1-D correlations of _create_integral_offsets on a (batch, height,
    width, parts) tensor, returning (batch, height, width, parts, 2) offsets on
    the same device.
    """
    functional = torch.nn.functional
    if kernel_size % 2 == 0:
        kernel_size += 1
    half = (kernel_size - 1) // 2
    batch, height, width, parts = probs.shape
    device = probs.device

    x = probs.permute(0, 3, 1, 2).reshape(batch * parts, 1, height, width)
    ramp = (torch.arange(kernel_size, device=device, dtype=x.dtype) - half) * stride
    ones = torch.ones(kernel_size, device=device, dtype=x.dtype)

    # torch's conv2d is a correlation, like scipy's correlate1d, and zero padding
    # matches its mode="constant". Rows are the y axis, columns the x axis.
    def along_rows(t, weights):
        return functional.conv2d(t, weights.view(1, 1, -1, 1), padding=(half, 0))

    def along_cols(t, weights):
        return functional.conv2d(t, weights.view(1, 1, 1, -1), padding=(0, half))

    row_summed = along_rows(x, ones)
    col_summed = along_cols(x, ones)
    weights = along_cols(row_summed, ones)
    x_moments = along_cols(row_summed, ramp)
    y_moments = along_rows(col_summed, ramp)
    del row_summed, col_summed

    offsets = torch.nan_to_num(
        torch.stack([x_moments, y_moments], dim=-1) / weights.unsqueeze(-1)
    )  # (batch * parts, 1, height, width, 2)
    return offsets.reshape(batch, parts, height, width, 2).permute(0, 2, 3, 1, 4)


@resolve_lazy_imports
def _restore_crops_torch(
    img_shape: tuple,
    crop_centers: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    crops: np.ndarray,
    device: str,
):
    """
    _restore_crops painted on the device, as a float32 tensor. The interpolation
    runs in float64 and is cast to float32 as it is painted, as numpy does, and
    crops are painted in order, so where they overlap the later crop wins, as in
    numpy's assignment.
    """
    batch, y, x, part = crop_centers
    crop_h, crop_w = crops.shape[-2:]
    y = np.clip(y, 0, img_shape[1])
    x = np.clip(x, 0, img_shape[2])
    crop_start_x = np.floor(x - crop_w / 2).astype(int)
    crop_end_x = crop_start_x + crop_w
    crop_start_y = np.floor(y - crop_h / 2).astype(int)
    crop_end_y = crop_start_y + crop_h

    pad_x = (
        -min(0, np.min(crop_start_x)),
        max(img_shape[2], np.max(crop_end_x)) - img_shape[2],
    )
    pad_y = (
        -min(0, np.min(crop_start_y)),
        max(img_shape[1], np.max(crop_end_y)) - img_shape[1],
    )

    img = torch.zeros(
        (
            img_shape[0],
            img_shape[1] + sum(pad_y),
            img_shape[2] + sum(pad_x),
            img_shape[3],
        ),
        dtype=torch.float32,
        device=device,
    )

    # _interpolate_crop, term for term.
    padded = torch.nn.functional.pad(torch.as_tensor(crops, device=device), (1, 1, 1, 1))
    fx = torch.as_tensor(np.reshape((x - crop_w / 2) % 1, [-1, 1, 1]), device=device)
    fy = torch.as_tensor(np.reshape((y - crop_h / 2) % 1, [-1, 1, 1]), device=device)
    painted = (
        fx * fy * padded[:, 2:, 2:]
        + (1 - fx) * fy * padded[:, 2:, 1:-1]
        + fx * (1 - fy) * padded[:, 1:-1, 2:]
        + (1 - fx) * (1 - fy) * padded[:, 1:-1, 1:-1]
    )

    shift_x = crop_start_x + pad_x[0]
    shift_y = crop_start_y + pad_y[0]
    for i in range(len(batch)):
        img[
            batch[i],
            shift_y[i] : shift_y[i] + crop_h,
            shift_x[i] : shift_x[i] + crop_w,
            part[i],
        ] = painted[i]

    return img[
        :, pad_y[0] : img.shape[1] - pad_y[1], pad_x[0] : img.shape[2] - pad_x[1], :
    ]


class DeviceTrackingData(TrackingData):
    """
    TrackingData whose maps stay on the torch device that computed them.

    The top-down frontend paints a full-resolution map for every part, nearly all
    of it zero. Copying those maps and their offsets to the CPU every batch, then
    scanning them there for the few cells tracking keeps, took most of the time
    spent on each frame. Anything that reads the maps (get_source_map,
    get_offset_map, get_prob_table...) gets them copied over once, so it sees the
    same numbers; cells_above sends only the cells above a threshold, which is
    all sparsification reads.
    """

    def __init__(self, probs, offsets, stride: float):
        self._probs_device = probs
        self._offsets_device = offsets
        self._scmap_host = None
        self._locref_host = None
        self._scaling = stride
        self._cells = {}

    @property
    def _scmap(self) -> np.ndarray:
        if self._scmap_host is None:
            self._scmap_host = self._probs_device.cpu().numpy()
        return self._scmap_host

    @_scmap.setter
    def _scmap(self, value: np.ndarray):
        self._scmap_host = value
        self._probs_device = None
        self._cells = {}

    @property
    def _locref(self) -> Optional[np.ndarray]:
        if self._locref_host is None and self._offsets_device is not None:
            self._locref_host = self._offsets_device.cpu().numpy()
        return self._locref_host

    @_locref.setter
    def _locref(self, value: Optional[np.ndarray]):
        self._locref_host = value
        self._offsets_device = None
        self._cells = {}

    def _shape(self) -> tuple:
        if self._probs_device is not None:
            return tuple(self._probs_device.shape)
        return self._scmap_host.shape

    def get_frame_count(self) -> int:
        return self._shape()[0]

    def get_frame_height(self) -> int:
        return self._shape()[1]

    def get_frame_width(self) -> int:
        return self._shape()[2]

    def get_bodypart_count(self) -> int:
        return self._shape()[3]

    def cells_above(
        self, frame: int, bodypart: int, threshold: float
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        The cells of one frame and part with a probability above threshold, as
        SparseTrackingData.sparsify reads them from dense maps: row and column
        indices in row-major order, their probabilities, and their x and y
        offsets. None if the maps have since been replaced on the host.
        """
        if self._probs_device is None or (
            self._offsets_device is None and self._locref_host is not None
        ):
            return None

        # numpy compares a float32 map to a Python float in float32, and to a
        # numpy float64 in float64; follow suit.
        dtype = np.result_type(np.float32, threshold)
        key = (dtype.str, float(threshold))
        if key not in self._cells:
            self._cells[key] = self._all_cells_above(np.asarray(threshold, dtype))
        index, probs, offsets = self._cells[key]

        # Rows run in (frame, row, column, part) order, so one frame and part's
        # rows are already in the row-major order np.nonzero gives.
        mine = (index[:, 0] == frame) & (index[:, 3] == bodypart)
        return (
            index[mine, 1],
            index[mine, 2],
            probs[mine],
            offsets[mine, 0],
            offsets[mine, 1],
        )

    @resolve_lazy_imports
    def _all_cells_above(self, threshold: np.ndarray):
        probs = self._probs_device
        limit = torch.as_tensor(threshold, device=probs.device)
        if limit.dtype != probs.dtype:
            above = probs.to(limit.dtype) > limit
        else:
            above = probs > limit
        index = torch.nonzero(above)
        values = probs[above]
        if self._offsets_device is not None:
            offsets = self._offsets_device[above].cpu().numpy()
        else:
            offsets = np.zeros((len(values), 2), dtype=np.float32)
        return index.cpu().numpy().astype(np.int64), values.cpu().numpy(), offsets


class PredictorExtractor:
    def __init__(
        self, configs: Configs, device: str, refinement_kernel_size: int, **kwargs
    ):
        super().__init__()
        self._configs = configs
        self._refinement_kernel_size = refinement_kernel_size

        for model_extractor in EXTRACTORS:
            if model_extractor.can_build(configs):
                self._model_extractor = model_extractor(
                    self._configs,
                    device=device,
                    refinement_kernel_size=refinement_kernel_size,
                    **kwargs,
                )
                break
        else:
            raise NotImplementedError(
                f"Could not find model handler for provided model type."
            )

    def get_metadata(self) -> SleapMetadata:
        return self._model_extractor.get_metadata()

    def extract(self, frames: np.ndarray) -> TrackingData:
        probs, offsets, downscale = self._model_extractor.extract(frames)

        # Trim the resulting outputs so they match expected area for poses from the original video.
        h, w = frames.shape[1:3]
        trim_h, trim_w = int(np.ceil(h / downscale)), int(np.ceil(w / downscale))
        probs = probs[:, :trim_h, :trim_w]
        if offsets is not None:
            offsets = offsets[:, :trim_h, :trim_w]

        if not isinstance(probs, np.ndarray):
            return DeviceTrackingData(probs, offsets, downscale)
        return TrackingData(probs, offsets, downscale)
