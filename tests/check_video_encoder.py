"""Run the real encoder and independently decode every output frame."""
import argparse
import configparser
import json
import re
from pathlib import Path
import subprocess
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--config', required=True)
args = parser.parse_args()
config = configparser.ConfigParser(interpolation=None)
with open(args.config) as source:
    config.read_file(source)
settings = config['video']
timeout = settings.getint('timeout_seconds')
subprocess.run(['./build/video_encoder_check', '--config', args.config], check=True, timeout=timeout)
width, height, count = (settings.getint(key) for key in ('width', 'height', 'frames'))
output = Path(settings['output_dir'])
reports = []
for device in settings['devices'].split():
    for lane in range(settings.getint('lanes')):
        for iteration in range(settings.getint('rounds')):
            stem = f'device-{device}-lane-{lane}-round-{iteration}'
            movie = output / (stem + '.mp4')
            probe = json.loads(subprocess.check_output([
                'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                '-show_entries', 'stream=codec_name,width,height,nb_read_frames',
                '-of', 'json', str(movie)], timeout=timeout))['streams'][0]
            assert (probe['codec_name'], probe['width'], probe['height'], int(probe['nb_read_frames'])) == (
                'h264', width, height, count), probe
            headers = subprocess.run([
                'ffmpeg', '-v', 'info', '-i', str(movie), '-c:v', 'copy',
                '-bsf:v', 'trace_headers', '-f', 'null', '-'], check=True,
                capture_output=True, text=True, timeout=timeout).stderr
            for field, value in {'video_signal_type_present_flag': 1, 'video_full_range_flag': 0,
                                 'colour_description_present_flag': 1, 'colour_primaries': 1,
                                 'transfer_characteristics': 1, 'matrix_coefficients': 1}.items():
                assert re.search(r'\b' + field + r'\s+[01]+ = ' + str(value) + r'\b', headers), field
            # The installed OpenH264 decoder does not propagate these SPS fields
            # to decoded frames. Validate the fields above, then supply that exact
            # matrix/range to its YUV->RGB conversion instead of the default guess.
            raw = subprocess.check_output([
                'ffmpeg', '-v', 'error', '-threads', '1', '-i', str(movie),
                '-vf', 'scale=in_color_matrix=bt709:in_range=tv:out_range=pc',
                '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], timeout=timeout)
            expected = np.fromfile(output / (stem + '.rgb'), dtype=np.uint8).reshape(count, height, width, 3)
            actual = np.frombuffer(raw, dtype=np.uint8).reshape(expected.shape)
            error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
            frame_mae = error.mean(axis=(1, 2, 3))
            # Ignore chroma-subsampling boundaries while checking every broad
            # color region. Repeated or swapped frames cannot pass a clip average.
            region_mae = max(float(error[:, y+2:y+14, x+2:x+14].mean(axis=(1, 2, 3)).max())
                             for y in range(0, height, 16) for x in range(0, width, 16))
            assert frame_mae.max() < settings.getfloat('max_frame_mae'), (stem, frame_mae.tolist())
            assert region_mae < settings.getfloat('max_region_mae'), (stem, region_mae)
            reports.append({'clip': stem, 'frames': count, 'worst_frame_mae': float(frame_mae.max()),
                            'worst_region_mae': region_mae})
(output / 'decoded-report.json').write_text(json.dumps(reports, indent=2) + '\n')
print(f'PASS: {len(reports)} clips, {sum(r["frames"] for r in reports)} decoded frames, exact order and geometry')
