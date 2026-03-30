"""Arena crop coordinate mapping between original and display coordinates."""

from typing import List, Optional, Tuple

import numpy as np


class CoordTransform:
    """
    Arena crop coordinate mapping.

    When ``no_crop=False``:  ``x_disp = x_orig - crop_x0``,
                              ``y_disp = y_orig - crop_y0``.
    When ``no_crop=True``:   identity -- raw pixel coordinates unchanged.

    CSVs and HDF5 always store **original** image coordinates.
    """

    def __init__(self, no_crop: bool, crop_x0: int = 0, crop_y0: int = 0,
                 crop_x1: Optional[int] = None, crop_y1: Optional[int] = None,
                 img_w: int = 0, img_h: int = 0) -> None:
        self.no_crop = no_crop
        self.crop_x0 = crop_x0
        self.crop_y0 = crop_y0
        self.crop_x1 = crop_x1 if crop_x1 is not None else img_w
        self.crop_y1 = crop_y1 if crop_y1 is not None else img_h
        self.img_w = img_w
        self.img_h = img_h

    @property
    def display_width(self) -> int:
        if self.no_crop:
            return self.img_w if self.img_w > 0 else self.crop_x1
        return self.crop_x1 - self.crop_x0

    @property
    def display_height(self) -> int:
        if self.no_crop:
            return self.img_h if self.img_h > 0 else self.crop_y1
        return self.crop_y1 - self.crop_y0

    def to_display(self, x: np.ndarray, y: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert original-image coordinates to display (cropped) coordinates."""
        if self.no_crop:
            return x, y
        return x - self.crop_x0, y - self.crop_y0

    def crop_image(self, img: np.ndarray) -> np.ndarray:
        """Crop an image array to the arena bounding box."""
        if self.no_crop:
            return img
        return img[self.crop_y0:self.crop_y1, self.crop_x0:self.crop_x1]

    @classmethod
    def from_zone_polygons(cls, zones: List[dict], padding: int,
                           img_w: int, img_h: int,
                           no_crop: bool) -> "CoordTransform":
        """Build a transform from zone polygon bounding boxes + padding."""
        if no_crop or not zones:
            return cls(no_crop=True, img_w=img_w, img_h=img_h)
        all_pts = []
        for z in zones:
            c = np.array(z["coordinates"])[:, ::-1]  # (row,col) -> (x,y)
            all_pts.append(c)
        pts = np.vstack(all_pts)
        x0 = max(0, int(pts[:, 0].min()) - padding)
        y0 = max(0, int(pts[:, 1].min()) - padding)
        x1 = min(img_w, int(pts[:, 0].max()) + padding)
        y1 = min(img_h, int(pts[:, 1].max()) + padding)
        return cls(no_crop=False,
                   crop_x0=x0, crop_y0=y0, crop_x1=x1, crop_y1=y1,
                   img_w=img_w, img_h=img_h)

    @classmethod
    def from_crop_region(cls, crop_region: dict,
                         img_w: int, img_h: int) -> "CoordTransform":
        """Build a transform from a crop region dict with x0/y0/x1/y1 keys."""
        return cls(
            no_crop=False,
            crop_x0=int(crop_region["x0"]),
            crop_y0=int(crop_region["y0"]),
            crop_x1=int(crop_region["x1"]),
            crop_y1=int(crop_region["y1"]),
            img_w=img_w, img_h=img_h,
        )
