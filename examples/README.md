# Trolley example

[Input image](images/trolley.jpg) · [YOLO labels](labels/trolley.txt) · [App screenshot](../docs/assets/fruitlab-demo.jpg)

The reference count is **one banana and two oranges**. The lemon, clock and trolley are outside the four target classes. This example comes from the team's validation split (`mixed_020.jpg`) and serves as a functional check.

| YOLO ID | Fruit | Expected count |
| ---: | --- | ---: |
| 0 | apple | 0 |
| 1 | banana | 1 |
| 2 | pear | 0 |
| 3 | orange | 2 |

**Photo** — [Vintage small old-fashioned clock and banana in a shopping trolley](https://commons.wikimedia.org/wiki/File%3AVintage_small_old-fashioned_clock_and_banana_in_a_shopping_trolley_%2851967668049%29.jpg) by Nenad Stojkovic, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The example uses a resized copy. The screenshot shows the photo scaled inside FruitLab with detection overlays. The team added the bounding-box labels.
