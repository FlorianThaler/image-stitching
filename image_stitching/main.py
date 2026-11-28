import argparse
import logging
from pathlib import Path
from confuse import Configuration
import cv2

from image_stitching.ImageStitcher import OpenCVImageStitcher

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def setup_config_file(config_subdir_name: str = 'configs') -> Configuration:
    config = Configuration('image_stitching')
    config_subdir_path = PROJECT_ROOT / config_subdir_name
    config_files = sorted(p for p in config_subdir_path.iterdir()
                          if p.is_file() and p.suffix in ('.yml', '.yaml'))
    for file in config_files:
        config.set_file(str(file))

    return config

def setup_logger() -> None:
    logging.basicConfig(level=logging.INFO,
                        format='[{asctime}.{msecs:0<3.0f}][{levelname}] {message}',
                        style='{', datefmt='%Y-%m-%dT%H:%M:%S',
                        handlers=[logging.StreamHandler()])

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Stitch the images of one example folder into a panorama.')
    parser.add_argument(
        '--example', 
        metavar='NAME',
        help='name of the image subfolder to stitch (overrides image_subdir in '
             'configs/image_stitching.yml), e.g. example_1')
    parser.add_argument(
        '--data-dir', 
        metavar='PATH',
        help='folder that contains the example subfolders (overrides root_path in '
             'configs/image_stitching.yml); relative paths are resolved against the '
             'current working directory')
    parser.add_argument(
        '--output',
        metavar='PATH',
        help='file to save the panorama to (default: output/<example>.png in the project root); '
             'relative paths are resolved against the current working directory; missing parent '
             'folders are created')
    parser.add_argument(
        '--debug',
        action='store_true',
        help='also save a debug image of every stitched image pair as pair_NN.png into '
             'debug/<example>/ next to the panorama file')
    return parser

if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    setup_logger()

    config = setup_config_file()
    if args.example is not None:
        config['image_stitcher']['data']['image_subdir'].set(args.example)
    if args.data_dir is not None:
        config['image_stitcher']['data']['root_path'].set(str(Path(args.data_dir).resolve()))
    example = config['image_stitcher']['data']['image_subdir'].get(str)

    root_path = Path(config['image_stitcher']['data']['root_path'].get(str))
    if not root_path.is_absolute():
        root_path = PROJECT_ROOT / root_path
    example_path = root_path / example
    if not example_path.is_dir():
        parser.error(f'example folder not found: {example_path}')

    if args.output is not None:
        output_path = Path(args.output).resolve()
    else:
        output_path = PROJECT_ROOT / 'output' / f'{example}.png'

    debug_dir = None
    if args.debug:
        debug_dir = output_path.parent / 'debug' / example
        logging.info(f'saving debug images to {debug_dir}')

    stitcher = OpenCVImageStitcher(config, project_root=PROJECT_ROOT, debug_dir=debug_dir)
    panorama = stitcher.stitch_images()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), panorama):
        raise IOError(f'could not write panorama to {output_path}')
    logging.info(f'saved panorama to {output_path}')
