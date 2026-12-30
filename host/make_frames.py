"""Pack pictures into an image for the firmware's "frames" partition (replay self-test).

  python host/make_frames.py frames.bin cat1.jpg cat2.jpg ...
  esptool.py --chip esp32s3 write_flash 0x410000 frames.bin
"""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training"))
from evaluate import vga  # noqa: E402

files = sys.argv[2:12]  # 3 MB partition: at most 10 frames
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<4sIII", b"PREY", len(files), 640, 480).ljust(4096, b"\xff"))
    for n in files:
        f.write(vga(n)[0].tobytes())
print(len(files), "frames")
