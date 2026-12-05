import unittest

from PIL import Image

from fruitlab.exposure import DEFAULT_DARK_EXPOSURE, correct_if_dark


class DarkExposureTest(unittest.TestCase):
    def test_underexposed_photo_is_lightened_without_moving_pixels(self):
        original = Image.new("RGB", (20, 10), (28, 40, 55))
        corrected, changed = correct_if_dark(original, **DEFAULT_DARK_EXPOSURE)
        self.assertTrue(changed)
        self.assertEqual(corrected.size, original.size)
        self.assertEqual(original.getpixel((1, 1)), (28, 40, 55))
        self.assertGreater(corrected.getpixel((1, 1))[0], 28)

    def test_normal_or_high_contrast_photo_is_left_unchanged(self):
        normal = Image.new("RGB", (20, 10), (123, 123, 123))
        contrast = Image.new("RGB", (20, 10), "black")
        contrast.paste("white", (0, 0, 4, 10))
        for photo in (normal, contrast):
            with self.subTest():
                result, changed = correct_if_dark(photo, **DEFAULT_DARK_EXPOSURE)
                self.assertFalse(changed)
                self.assertIs(result, photo)
