/** A PNG the server sent as RGB(A) whose pixels are all opaque grey (an
 * undistorted frame of a greyscale camera), written again as an 8-bit
 * greyscale PNG: the same pixels in about a third of the bytes. Anything
 * else is kept as it came. Node's zlib only, no dependency. */
import { deflateSync, inflateSync } from "node:zlib";

const SIGNATURE = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});

function crc32(bytes: Buffer): number {
  let c = 0xffffffff;
  for (const b of bytes) c = CRC_TABLE[(c ^ b) & 0xff]! ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type: string, data: Buffer): Buffer {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(data.length, 0);
  head.write(type, 4, "ascii");
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])), 0);
  return Buffer.concat([head, data, crc]);
}

/** The Paeth predictor of PNG's filter type 4. */
function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/** `png` as a greyscale PNG when every pixel is opaque grey, else `png`. */
export function greyPng(png: Buffer): Buffer {
  if (!png.subarray(0, 8).equals(SIGNATURE)) return png;
  let offset = 8;
  let width = 0;
  let height = 0;
  let channels = 0;
  const idat: Buffer[] = [];
  while (offset < png.length) {
    const length = png.readUInt32BE(offset);
    const type = png.toString("ascii", offset + 4, offset + 8);
    const data = png.subarray(offset + 8, offset + 8 + length);
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      const [depth, colour, , , interlace] = data.subarray(8, 13);
      // 8-bit, non-interlaced RGB (2) or RGBA (6) only.
      if (depth !== 8 || interlace !== 0 || (colour !== 2 && colour !== 6)) return png;
      channels = colour === 6 ? 4 : 3;
    } else if (type === "IDAT") {
      idat.push(data);
    }
    offset += 12 + length;
  }
  if (channels === 0) return png;

  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * channels;
  const pixels = Buffer.alloc(height * stride);
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)];
    const line = y * (stride + 1) + 1;
    for (let x = 0; x < stride; x += 1) {
      const left = x >= channels ? pixels[y * stride + x - channels]! : 0;
      const up = y > 0 ? pixels[(y - 1) * stride + x]! : 0;
      const corner =
        x >= channels && y > 0 ? pixels[(y - 1) * stride + x - channels]! : 0;
      const predicted =
        filter === 1
          ? left
          : filter === 2
            ? up
            : filter === 3
              ? (left + up) >> 1
              : filter === 4
                ? paeth(left, up, corner)
                : 0;
      pixels[y * stride + x] = (raw[line + x]! + predicted) & 0xff;
    }
  }

  const grey = Buffer.alloc(width * height);
  for (let i = 0; i < width * height; i += 1) {
    const r = pixels[i * channels]!;
    const opaque = channels === 3 || pixels[i * channels + 3] === 255;
    if (!opaque || pixels[i * channels + 1] !== r || pixels[i * channels + 2] !== r) {
      return png;
    }
    grey[i] = r;
  }

  const filtered = Buffer.alloc(height * (width + 1));
  for (let y = 0; y < height; y += 1) {
    filtered[y * (width + 1)] = 4;
    for (let x = 0; x < width; x += 1) {
      const left = x > 0 ? grey[y * width + x - 1]! : 0;
      const up = y > 0 ? grey[(y - 1) * width + x]! : 0;
      const corner = x > 0 && y > 0 ? grey[(y - 1) * width + x - 1]! : 0;
      filtered[y * (width + 1) + 1 + x] =
        (grey[y * width + x]! - paeth(left, up, corner)) & 0xff;
    }
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8; // bit depth
  header[9] = 0; // greyscale
  return Buffer.concat([
    SIGNATURE,
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(filtered, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}
