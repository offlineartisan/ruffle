use super::{Decoder, SeekableDecoder};
use byteorder::{LittleEndian, ReadBytesExt};
use std::io::{Cursor, ErrorKind, Read};

fn read_bytes_upto<R: Read>(inner: &mut R, dst: &mut [u8]) -> usize {
    let mut filled = 0;
    while filled < dst.len() {
        match inner.read(&mut dst[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    filled
}

/// Decoder for PCM audio data in a Flash file.
/// Flash exports this when you use the "Raw" compression setting.
/// 8-bit unsigned or 16-bit signed PCM.
pub struct PcmDecoder<R: Read> {
    inner: R,
    sample_rate: u16,
    is_stereo: bool,
    is_16_bit: bool,
}

impl<R: Read> PcmDecoder<R> {
    pub fn new(inner: R, is_stereo: bool, sample_rate: u16, is_16_bit: bool) -> Self {
        Self {
            inner,
            is_stereo,
            sample_rate,
            is_16_bit,
        }
    }

    #[inline]
    fn read_sample(&mut self) -> Option<i16> {
        let sample = if self.is_16_bit {
            self.inner.read_i16::<LittleEndian>().ok()?
        } else {
            (i16::from(self.inner.read_u8().ok()?) - 127) * 128
        };
        Some(sample)
    }
}

impl<R: Read> Iterator for PcmDecoder<R> {
    type Item = [i16; 2];

    fn next(&mut self) -> Option<Self::Item> {
        let left = self.read_sample()?;
        let right = if self.is_stereo {
            self.read_sample()?
        } else {
            left
        };
        Some([left, right])
    }
}

impl<R: Read + Send + Sync> Decoder for PcmDecoder<R> {
    #[inline]
    fn num_channels(&self) -> u8 {
        if self.is_stereo { 2 } else { 1 }
    }

    #[inline]
    fn sample_rate(&self) -> u16 {
        self.sample_rate
    }

    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        const CHUNK_FRAMES: usize = 256;
        let bytes_per_frame =
            if self.is_16_bit { 2 } else { 1 } * if self.is_stereo { 2 } else { 1 };
        let mut raw = [0u8; CHUNK_FRAMES * 4];
        let mut written = 0;

        while written < buf.len() {
            let want_frames = (buf.len() - written).min(CHUNK_FRAMES);
            let want_bytes = want_frames * bytes_per_frame;
            let got_bytes = read_bytes_upto(&mut self.inner, &mut raw[..want_bytes]);
            let got_frames = got_bytes / bytes_per_frame;
            let dst = &mut buf[written..written + got_frames];
            let src = &raw[..got_frames * bytes_per_frame];

            match (self.is_16_bit, self.is_stereo) {
                (true, true) => {
                    for (out, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                        *out = [
                            i16::from_le_bytes([c[0], c[1]]),
                            i16::from_le_bytes([c[2], c[3]]),
                        ];
                    }
                }
                (true, false) => {
                    for (out, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                        let s = i16::from_le_bytes([c[0], c[1]]);
                        *out = [s, s];
                    }
                }
                (false, true) => {
                    for (out, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                        *out = [(i16::from(c[0]) - 127) * 128, (i16::from(c[1]) - 127) * 128];
                    }
                }
                (false, false) => {
                    for (out, &b) in dst.iter_mut().zip(src) {
                        let s = (i16::from(b) - 127) * 128;
                        *out = [s, s];
                    }
                }
            }

            written += got_frames;
            if got_bytes < want_bytes {
                break;
            }
        }

        written
    }
}

impl<R: AsRef<[u8]> + Send + Sync> SeekableDecoder for PcmDecoder<Cursor<R>> {
    #[inline]
    fn reset(&mut self) {
        self.inner.set_position(0);
    }

    #[inline]
    fn seek_to_sample_frame(&mut self, frame: u32) {
        let pos = u64::from(frame) * u64::from(self.num_channels()) * 2;
        self.inner.set_position(pos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reader that injects short reads (1..=3 bytes) and `ErrorKind::Interrupted`.
    struct ChunkyReader {
        data: Vec<u8>,
        pos: usize,
        step: usize,
    }

    impl Read for ChunkyReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.step += 1;
            if self.step % 5 == 0 {
                return Err(std::io::Error::new(ErrorKind::Interrupted, "retry"));
            }
            if self.pos >= self.data.len() {
                return Ok(0);
            }
            let max_chunk = (self.step % 3) + 1;
            let n = buf.len().min(max_chunk).min(self.data.len() - self.pos);
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }

    #[test]
    fn pcm_fill_frames_matches_next_all_modes() {
        let raw: Vec<u8> = (0..1303u32)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
            .collect();

        for is_16_bit in [false, true] {
            for is_stereo in [false, true] {
                let expected: Vec<[i16; 2]> =
                    PcmDecoder::new(Cursor::new(raw.clone()), is_stereo, 44100, is_16_bit)
                        .collect();

                // Test with short/interrupted reads and irregular block sizes.
                let reader = ChunkyReader {
                    data: raw.clone(),
                    pos: 0,
                    step: 0,
                };
                let mut dec = PcmDecoder::new(reader, is_stereo, 44100, is_16_bit);
                let mut got = Vec::new();
                for &chunk_len in &[1usize, 7, 19, 256, 300, 1024] {
                    let mut buf = vec![[0i16; 2]; chunk_len];
                    let n = dec.fill_frames(&mut buf);
                    got.extend_from_slice(&buf[..n]);
                    if n < chunk_len {
                        break;
                    }
                }
                assert_eq!(
                    got, expected,
                    "PCM fill_frames mismatch 16bit={is_16_bit} stereo={is_stereo}"
                );
            }
        }
    }
}
