# image-stitching

* Implementation of panorama image stitching using several helper methods from
OpenCV. 
* Proof of concept for modelling week project in 2025.

## Usage

Requirements: Python 3.11+.

Setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run from the repo root:

```bash
python -m image_stitching.main --example example_1
```

Options:

* `--example NAME`: subfolder of `examples/` to stitch (default: `image_subdir` in
`configs/image_stitching.yml`).
* `--data-dir PATH`: folder that contains your own example subfolders.
* `--output PATH`: where to save the panorama (default: `output/<example>.png`).
* `--debug`: also save the intermediate image pairs to `debug/<example>/` next to
the output file.

The panorama is saved as a grayscale PNG. Nothing is displayed.

To use your own images, put the overlapping photos into one folder, with names that sort
left to right (files are loaded in plain alphabetical order, so use `img_01, img_02, ...`
rather than `img_1, ..., img_10`). The folder must contain only images. Then run
`python -m image_stitching.main --data-dir <parent> --example <folder>`.
