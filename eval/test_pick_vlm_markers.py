"""Local image tests for blind pick references."""

import base64
import io
import unittest

import numpy as np
from PIL import Image

from eval.pick_vlm_markers import MarkerError, render_reference


def _blank(size=(224, 224)):
    data = io.BytesIO()
    Image.new("RGB", size, (128, 128, 128)).save(data, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def _pixels(url):
    raw = base64.b64decode(url.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(raw), formats=["JPEG"]) as im:
        return np.array(im, dtype=int)


class MarkerTest(unittest.TestCase):
    def test_repeatable_symmetric_layout_changes_only_digits_when_swapped(self):
        url = _blank()
        a, b = (80, 110), (145, 110)
        first = render_reference(url, a, b)
        self.assertEqual(first, render_reference(url, a, b))
        self.assertTrue(first.startswith("data:image/jpeg;base64,"))
        image, reverse = _pixels(first), _pixels(render_reference(url, b, a))
        self.assertEqual(image.shape, reverse.shape)
        self.assertGreater(image.shape[0], 224)
        # On a uniform surface the two badges sit horizontally outwards.
        changed = (np.abs(image - reverse) > 30).any(axis=2)
        self.assertTrue(changed[:, :200].any())
        self.assertTrue(changed[:, -200:].any())
        self.assertFalse(changed[:, 200:-200].any())

    def test_centers_remain_visible_for_stacks_edges_and_subpixel_inputs(self):
        for points in (((104, 160), (104, 164)), ((0, 0), (5, 7)),
                       ((8.5, 12.25), (217, 223)), ((110, 100), (118, 108))):
            with self.subTest(points=points):
                image = _pixels(render_reference(_blank(), *points))
                border = (len(image) - 672) / 2
                for x, y in points:
                    cx, cy = round(x * 3 + 1 + border), round(y * 3 + 1 + border)
                    self.assertLess(np.max(np.abs(image[cy, cx] - 128)), 35)
                    # A hollow marker surrounds the unchanged gray center.
                    patch = image[cy - 12:cy + 13, cx - 12:cx + 13]
                    self.assertGreater(np.max(patch[:, :, 0] - patch[:, :, 2]), 70)
                # No leader or badge is clipped by the outer image boundary.
                for edge in (image[0], image[-1], image[:, 0], image[:, -1]):
                    self.assertLess(np.max(np.abs(edge[:, 0] - edge[:, 2])), 35)

    def test_reject_invalid_points_without_silently_clamping(self):
        for code, point in (("invalid_point", None), ("invalid_point", (True, 0)),
                            ("invalid_point", (1, 2, 3)), ("invalid_point", (3, float("nan"))),
                            ("outside_frame", (-.01, 3)), ("outside_frame", (3, 224)),
                            ("indistinguishable", (10, 10)), ("indistinguishable", (13.9, 10))):
            with self.subTest(code=code, point=point):
                with self.assertRaises(MarkerError) as error:
                    render_reference(_blank(), (10, 10), point)
                self.assertEqual(error.exception.code, code)
        with self.assertRaisesRegex(MarkerError, "indistinguishable"):
            render_reference(_blank((448, 448)), (10, 10), (15, 10))

    def test_only_embedded_jpegs(self):
        with self.assertRaisesRegex(ValueError, "embedded JPEG"):
            render_reference("https://example.invalid/image.jpg", (0, 1), (12, 13))


if __name__ == "__main__":
    unittest.main()
