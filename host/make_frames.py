"""Pack pictures into an image for the firmware's "frames" partition (replay self-test).

  python host/make_frames.py frames.bin cat1.jpg cat2.jpg ...
  esptool.py --chip esp32s3 write_flash 0x310000 frames.bin
"""
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training"))
from evaluate import frame  # noqa: E402

files = sys.argv[2:8]  # 4.8 MB partition: at most 6 frames
with open(sys.argv[1], "wb") as f:
    f.write(struct.pack("<4sIII", b"PREY", len(files), 1024, 768).ljust(4096, b"\xff"))
    for n in files:
        f.write(frame(n)[0].tobytes())
print(len(files), "frames")
