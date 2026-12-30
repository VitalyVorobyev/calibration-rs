//! What the image decoder of this build makes of lossy images.
//!
//! The format of a lossy image leaves the decoder some freedom: two releases
//! of one decoder can return pixels that differ by a grey level, which moves
//! the features found in them. A cached detection therefore holds only for the
//! decoder that produced its pixels. A crate cannot read the version of the
//! decoder it is built with, and decoding every image to look up its entry
//! would cost most of what the cache saves, so [`fingerprint`] decodes a few
//! small images once and hashes the pixels.

use std::sync::OnceLock;

use crate::cache::hash_bytes;

/// Small images of gradients, edges and noise, one for each way the decoders
/// reach a pixel: grey JPEG, JPEG with its colour halved in one and in both
/// directions (the second progressive), and lossy WebP.
const PROBES: [&[u8]; 4] = [
    include_bytes!("decoder_probe/gray.jpg"),
    include_bytes!("decoder_probe/color422.jpg"),
    include_bytes!("decoder_probe/color420_progressive.jpg"),
    include_bytes!("decoder_probe/lossy.webp"),
];

/// The decoder's fingerprint when `image_bytes` is a format whose pixels
/// depend on the decoder: JPEG, WebP, and TIFF, which can hold JPEG data.
/// `None` for every other format and for bytes that are no image.
pub(crate) fn fingerprint_for(image_bytes: &[u8]) -> Option<u64> {
    use image::ImageFormat::{Jpeg, Tiff, WebP};
    matches!(image::guess_format(image_bytes), Ok(Jpeg | Tiff | WebP)).then(fingerprint)
}

/// The hash of the probes' pixels, as this build decodes them.
fn fingerprint() -> u64 {
    static FINGERPRINT: OnceLock<u64> = OnceLock::new();
    *FINGERPRINT.get_or_init(|| {
        let pixels: Vec<Option<Vec<u8>>> = PROBES.iter().map(|probe| pixels(probe)).collect();
        fingerprint_of(&pixels)
    })
}

/// The pixels of an image file, or `None` when this build cannot decode it.
fn pixels(image_bytes: &[u8]) -> Option<Vec<u8>> {
    let image = image::load_from_memory(image_bytes).ok()?;
    Some(image.to_luma8().into_raw())
}

/// The hash of the probes' decoded `pixels`.
fn fingerprint_of(pixels: &[Option<Vec<u8>>]) -> u64 {
    let hashes: Vec<u8> = pixels
        .iter()
        .flat_map(|p| p.as_deref().map_or(0, hash_bytes).to_le_bytes())
        .collect();
    hash_bytes(&hashes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One pixel one grey level off, in any probe, is another decoder.
    #[test]
    fn a_grey_level_in_any_probe_changes_the_fingerprint() {
        let decoded: Vec<_> = PROBES.iter().map(|probe| pixels(probe)).collect();
        assert!(decoded.iter().all(Option::is_some), "a probe not decoded");
        assert_eq!(fingerprint_of(&decoded), fingerprint());
        for i in 0..decoded.len() {
            let mut other = decoded.clone();
            let pixel = &mut other[i].as_mut().unwrap()[100];
            *pixel = pixel.wrapping_add(1);
            assert_ne!(fingerprint_of(&other), fingerprint(), "probe {i}");
        }
    }

    /// The decoder of `Cargo.lock`. A failure here means that an update has
    /// changed the pixels of lossy images: detect the JPEG images of the public
    /// regression suite again and compare before taking it.
    #[test]
    fn the_locked_decoder_is_the_one_the_suite_was_detected_with() {
        assert_eq!(fingerprint(), 0x5855_68c6_a543_d3c6);
    }

    #[test]
    fn only_lossy_formats_depend_on_the_decoder() {
        for probe in PROBES {
            assert_eq!(fingerprint_for(probe), Some(fingerprint()));
        }
        assert_eq!(fingerprint_for(b"II*\0"), Some(fingerprint()));
        assert_eq!(fingerprint_for(b"\x89PNG\r\n\x1a\n"), None);
        assert_eq!(fingerprint_for(b"no image"), None);
        assert_eq!(fingerprint_for(b""), None);
    }
}
