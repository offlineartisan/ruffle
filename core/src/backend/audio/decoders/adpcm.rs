use super::{Decoder, SeekableDecoder, SoundStreamInfo, Substream, SubstreamTagReader};
use bitstream_io::{BigEndian, BitRead, BitReader};
use ruffle_common::buffer::Slice;
use std::io::{Cursor, Read};
use swf::SoundFormat;
use thiserror::Error;

const INDEX_TABLE_2: [i8; 2] = [-1, 2];
const INDEX_TABLE_3: [i8; 4] = [-1, -1, 2, 4];
const INDEX_TABLE_4: [i8; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];
const INDEX_TABLE_5: [i8; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16];

const STEP_TABLE: [u16; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

#[inline(always)]
fn decode_delta<const BITS: u32>(step: u16, magnitude: u32) -> u16 {
    let m0 = 0u16.wrapping_sub((magnitude & 1) as u16);
    match BITS {
        2 => (step >> 1) + (step & m0),
        3 => {
            let m1 = 0u16.wrapping_sub(((magnitude >> 1) & 1) as u16);
            (step >> 2) + ((step >> 1) & m0) + (step & m1)
        }
        4 => {
            let m1 = 0u16.wrapping_sub(((magnitude >> 1) & 1) as u16);
            let m2 = 0u16.wrapping_sub(((magnitude >> 2) & 1) as u16);
            (step >> 3) + ((step >> 2) & m0) + ((step >> 1) & m1) + (step & m2)
        }
        _ => {
            let m1 = 0u16.wrapping_sub(((magnitude >> 1) & 1) as u16);
            let m2 = 0u16.wrapping_sub(((magnitude >> 2) & 1) as u16);
            let m3 = 0u16.wrapping_sub(((magnitude >> 3) & 1) as u16);
            (step >> 4) + ((step >> 3) & m0) + ((step >> 2) & m1) + ((step >> 1) & m2) + (step & m3)
        }
    }
}

#[inline(always)]
fn index_delta<const BITS: u32>(magnitude: u32) -> i16 {
    let idx = magnitude as usize;
    i16::from(match BITS {
        2 => INDEX_TABLE_2[idx & 1],
        3 => INDEX_TABLE_3[idx & 3],
        4 => INDEX_TABLE_4[idx & 7],
        _ => INDEX_TABLE_5[idx & 15],
    })
}

#[inline(always)]
fn decode_channel_step<const BITS: u32, R: Read>(
    inner: &mut BitReader<R, BigEndian>,
    sample: &mut i16,
    step_index: &mut u8,
) -> Option<i16> {
    let step = STEP_TABLE[usize::from(*step_index).min(STEP_TABLE.len() - 1)];
    // `data` is sign-magnitude, NOT two's complement.
    let data = inner.read::<BITS, u32>().ok()?;
    let sign_mask = 1u32 << (BITS - 1);
    let magnitude = data & !sign_mask;

    // (data + 0.5) * step / 2^(BITS - 2)
    let delta = decode_delta::<BITS>(step, magnitude);
    let signed_delta = if (data & sign_mask) != 0 {
        -i32::from(delta)
    } else {
        i32::from(delta)
    };
    let next_sample =
        (i32::from(*sample) + signed_delta).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    *sample = next_sample;

    let next_index = i16::from(*step_index) + index_delta::<BITS>(magnitude);
    *step_index = next_index.clamp(0, STEP_TABLE.len() as i16 - 1) as u8;
    Some(next_sample)
}

#[inline(always)]
fn advance_sample_num(sample_num: u16) -> u16 {
    let next = sample_num + 1;
    if next == 4095 { 0 } else { next }
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("Invalid ADPCM sound")]
    Invalid,
}

#[derive(Clone, Copy, Default)]
struct Channel {
    sample: i16,
    step_index: u8,
}

pub struct AdpcmDecoder<R: Read> {
    inner: BitReader<R, BigEndian>,
    sample_rate: u16,
    bits_per_sample: u8,
    is_stereo: bool,
    sample_num: u16,
    channels: [Channel; 2],
}

impl<R: Read> AdpcmDecoder<R> {
    pub fn new(inner: R, is_stereo: bool, sample_rate: u16) -> Result<Self, Error> {
        let mut reader = BitReader::new(inner);
        let bits_per_sample = reader.read::<2, u8>().map_err(|_| Error::Invalid)? + 2;

        Ok(Self {
            inner: reader,
            sample_rate,
            bits_per_sample,
            is_stereo,
            sample_num: 0,
            channels: [Channel::default(); 2],
        })
    }

    #[inline]
    fn read_block_header(&mut self) -> Option<()> {
        // The initial sample values are NOT byte-aligned.
        self.channels[0].sample = self.inner.read_signed::<16, i16>().ok()?;
        self.channels[0].step_index = self.inner.read::<6, u8>().ok()?;
        if self.is_stereo {
            self.channels[1].sample = self.inner.read_signed::<16, i16>().ok()?;
            self.channels[1].step_index = self.inner.read::<6, u8>().ok()?;
        }
        Some(())
    }

    #[inline]
    fn next_bits<const BITS: u32>(&mut self) -> Option<[i16; 2]> {
        if self.sample_num == 0 {
            self.read_block_header()?;
        }
        self.sample_num = advance_sample_num(self.sample_num);

        let left = decode_channel_step::<BITS, _>(
            &mut self.inner,
            &mut self.channels[0].sample,
            &mut self.channels[0].step_index,
        )?;
        let right = if self.is_stereo {
            decode_channel_step::<BITS, _>(
                &mut self.inner,
                &mut self.channels[1].sample,
                &mut self.channels[1].step_index,
            )?
        } else {
            left
        };
        Some([left, right])
    }

    fn fill_frames_bits<const BITS: u32>(&mut self, buf: &mut [[i16; 2]]) -> usize {
        let mut written = 0;
        let total = buf.len();
        while written < total {
            if self.sample_num == 0 && self.read_block_header().is_none() {
                break;
            }
            let remaining_in_block = (4095 - self.sample_num) as usize;
            let run = (total - written).min(remaining_in_block);

            let mut s0 = self.channels[0].sample;
            let mut idx0 = self.channels[0].step_index;

            if self.is_stereo {
                let mut s1 = self.channels[1].sample;
                let mut idx1 = self.channels[1].step_index;
                let mut done = 0;
                for dst in &mut buf[written..written + run] {
                    let Some(left) =
                        decode_channel_step::<BITS, _>(&mut self.inner, &mut s0, &mut idx0)
                    else {
                        break;
                    };
                    let Some(right) =
                        decode_channel_step::<BITS, _>(&mut self.inner, &mut s1, &mut idx1)
                    else {
                        break;
                    };
                    *dst = [left, right];
                    done += 1;
                }
                self.channels[0] = Channel {
                    sample: s0,
                    step_index: idx0,
                };
                self.channels[1] = Channel {
                    sample: s1,
                    step_index: idx1,
                };
                let advanced = if done < run { done + 1 } else { done };
                let next_num = self.sample_num + advanced as u16;
                self.sample_num = if next_num == 4095 { 0 } else { next_num };
                written += done;
                if done < run {
                    break;
                }
            } else {
                let mut done = 0;
                for dst in &mut buf[written..written + run] {
                    let Some(sample) =
                        decode_channel_step::<BITS, _>(&mut self.inner, &mut s0, &mut idx0)
                    else {
                        break;
                    };
                    *dst = [sample, sample];
                    done += 1;
                }
                self.channels[0] = Channel {
                    sample: s0,
                    step_index: idx0,
                };
                let advanced = if done < run { done + 1 } else { done };
                let next_num = self.sample_num + advanced as u16;
                self.sample_num = if next_num == 4095 { 0 } else { next_num };
                written += done;
                if done < run {
                    break;
                }
            }
        }
        written
    }
}

impl<R: Read> Iterator for AdpcmDecoder<R> {
    type Item = [i16; 2];

    fn next(&mut self) -> Option<Self::Item> {
        match self.bits_per_sample {
            2 => self.next_bits::<2>(),
            3 => self.next_bits::<3>(),
            4 => self.next_bits::<4>(),
            _ => self.next_bits::<5>(),
        }
    }
}

impl<R: std::io::Read + Send + Sync> Decoder for AdpcmDecoder<R> {
    #[inline]
    fn num_channels(&self) -> u8 {
        if self.is_stereo { 2 } else { 1 }
    }

    #[inline]
    fn sample_rate(&self) -> u16 {
        self.sample_rate
    }

    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        match self.bits_per_sample {
            2 => self.fill_frames_bits::<2>(buf),
            3 => self.fill_frames_bits::<3>(buf),
            4 => self.fill_frames_bits::<4>(buf),
            _ => self.fill_frames_bits::<5>(buf),
        }
    }
}

impl<R: AsRef<[u8]> + Default + Send + Sync> SeekableDecoder for AdpcmDecoder<Cursor<R>> {
    #[inline]
    fn reset(&mut self) {
        // TODO: This is funky.
        // I want to reset the `BitStream` and `Cursor` to their initial positions,
        // but have to work around the borrowing rules of Rust.
        let bit_stream = std::mem::replace(&mut self.inner, BitReader::new(Cursor::default()));
        let mut cursor = bit_stream.into_reader();
        cursor.set_position(0);
        *self = AdpcmDecoder::new(cursor, self.is_stereo, self.sample_rate())
            .expect("Existing valid decoder should be valid when recreated");
    }
}

/// ADPCM substream decoder.
///
/// Stream sounds encoded with ADPCM have an ADPCM header in each `SoundStreamBlock` tag, unlike
/// other compression formats that remain the same as if they were a single sound clip.
/// Therefore, we must recreate the decoder with each `SoundStreamBlock` to parse the additional
/// headers.
pub struct AdpcmSubstreamDecoder {
    format: SoundFormat,
    tag_reader: SubstreamTagReader,
    decoder: AdpcmDecoder<Slice>,
}

impl AdpcmSubstreamDecoder {
    pub fn new(stream_info: &SoundStreamInfo, data_stream: Substream) -> Result<Self, Error> {
        let empty_buffer = data_stream.buffer().to_empty_slice();
        let mut tag_reader = SubstreamTagReader::new(stream_info, data_stream);
        let audio_data = tag_reader.next().unwrap_or(empty_buffer);
        let decoder = AdpcmDecoder::new(
            audio_data,
            stream_info.stream_format.is_stereo,
            stream_info.stream_format.sample_rate,
        )?;
        Ok(Self {
            format: stream_info.stream_format.clone(),
            tag_reader,
            decoder,
        })
    }
}

impl Decoder for AdpcmSubstreamDecoder {
    fn num_channels(&self) -> u8 {
        self.decoder.num_channels()
    }
    fn sample_rate(&self) -> u16 {
        self.decoder.sample_rate()
    }
    fn fill_frames(&mut self, buf: &mut [[i16; 2]]) -> usize {
        let mut written = 0;
        while written < buf.len() {
            let n = self.decoder.fill_frames(&mut buf[written..]);
            written += n;
            if written == buf.len() {
                break;
            }
            if let Some(audio_data) = self.tag_reader.next() {
                let Ok(decoder) =
                    AdpcmDecoder::new(audio_data, self.format.is_stereo, self.format.sample_rate)
                else {
                    break;
                };
                self.decoder = decoder;
                let n = self.decoder.fill_frames(&mut buf[written..]);
                written += n;
                if n == 0 {
                    break;
                }
            } else {
                break;
            }
        }
        written
    }
}

impl Iterator for AdpcmSubstreamDecoder {
    type Item = [i16; 2];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(sample_frame) = self.decoder.next() {
            // Return sample frames until the decoder has exhausted
            // the SoundStreamBlock tag.
            Some(sample_frame)
        } else if let Some(audio_data) = self.tag_reader.next() {
            // We've reached the end of the sound stream block tag, so
            // read the next one and recreate the decoder.
            // `AdpcmDecoder` read the ADPCM header when it is created.
            self.decoder =
                AdpcmDecoder::new(audio_data, self.format.is_stereo, self.format.sample_rate)
                    .ok()?;
            self.decoder.next()
        } else {
            // No more SoundStreamBlock tags.
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_adpcm(bits_per_sample: u8, num_frames: usize, stereo: bool, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut next_u32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let mut bits = Vec::new();
        let push_bits = |bits: &mut Vec<u8>, val: u32, count: u8| {
            for shift in (0..count).rev() {
                bits.push(((val >> shift) & 1) as u8);
            }
        };
        push_bits(&mut bits, u32::from(bits_per_sample - 2), 2);
        let ch = if stereo { 2 } else { 1 };
        let mask = (1u32 << bits_per_sample) - 1;
        for f in 0..num_frames {
            if f % 4095 == 0 {
                for _ in 0..ch {
                    let init_sample = u32::from((next_u32() >> 16) as u16);
                    let init_index = next_u32() & 63;
                    push_bits(&mut bits, init_sample, 16);
                    push_bits(&mut bits, init_index, 6);
                }
            }
            for _ in 0..ch {
                push_bits(&mut bits, next_u32() & mask, bits_per_sample);
            }
        }
        let mut bytes = vec![0u8; bits.len().div_ceil(8)];
        for (i, &b) in bits.iter().enumerate() {
            bytes[i / 8] |= b << (7 - (i % 8));
        }
        bytes
    }

    fn ref_decode_adpcm(bytes: &[u8], stereo: bool) -> Vec<[i16; 2]> {
        const IDX_T: [&[i16]; 4] = [
            &[-1, 2],
            &[-1, -1, 2, 4],
            &[-1, -1, -1, -1, 2, 4, 6, 8],
            &[-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16],
        ];
        let mut bit_pos = 0usize;
        let total_bits = bytes.len() * 8;
        let mut read_u = |n: usize| -> Option<u32> {
            if bit_pos + n > total_bits {
                return None;
            }
            let mut v = 0u32;
            for _ in 0..n {
                let b = (bytes[bit_pos / 8] >> (7 - (bit_pos % 8))) & 1;
                v = (v << 1) | u32::from(b);
                bit_pos += 1;
            }
            Some(v)
        };
        let Some(code_size) = read_u(2) else {
            return Vec::new();
        };
        let bps = (code_size as usize) + 2;
        let ch = if stereo { 2 } else { 1 };
        let mut samples = [0i16; 2];
        let mut step_idx = [0i16; 2];
        let mut sample_num = 0u16;
        let mut out = Vec::new();
        loop {
            if sample_num == 0 {
                for c in 0..ch {
                    let Some(s) = read_u(16) else { return out };
                    let Some(si) = read_u(6) else { return out };
                    samples[c] = s as i16;
                    step_idx[c] = si as i16;
                }
            }
            sample_num = (sample_num + 1) % 4095;
            for c in 0..ch {
                let step = STEP_TABLE[step_idx[c] as usize];
                let Some(data) = read_u(bps) else { return out };
                let sign_mask = 1u32 << (bps - 1);
                let mag = data & !sign_mask;
                let mut delta = step >> (bps - 1);
                for bit in 0..(bps - 1) {
                    if (mag & (1u32 << bit)) != 0 {
                        delta += step >> (bps - 2 - bit);
                    }
                }
                let next_s = if (data & sign_mask) != 0 {
                    (i32::from(samples[c]) - i32::from(delta)).max(i32::from(i16::MIN))
                } else {
                    (i32::from(samples[c]) + i32::from(delta)).min(i32::from(i16::MAX))
                } as i16;
                samples[c] = next_s;
                step_idx[c] = (step_idx[c] + IDX_T[bps - 2][mag as usize]).clamp(0, 88);
            }
            let l = samples[0];
            let r = if stereo { samples[1] } else { l };
            out.push([l, r]);
        }
    }

    #[test]
    fn adpcm_decode_all_bit_depths_mono_and_stereo() {
        for bps in 2..=5u8 {
            for stereo in [false, true] {
                let data = encode_adpcm(
                    bps,
                    4500,
                    stereo,
                    100 + u64::from(bps) * 31 + u64::from(stereo),
                );
                let expected = ref_decode_adpcm(&data, stereo);
                assert!(expected.len() >= 4500);

                // Verify `Iterator::next()`
                let dec = AdpcmDecoder::new(Cursor::new(data.clone()), stereo, 44100).unwrap();
                let by_next: Vec<[i16; 2]> = dec.collect();
                assert_eq!(by_next, expected, "next mismatch bps={bps} stereo={stereo}");

                // Verify `fill_frames()` with irregular chunk sizes crossing 4095 boundary
                let mut dec_blk = AdpcmDecoder::new(Cursor::new(data), stereo, 44100).unwrap();
                let mut by_fill = Vec::new();
                let chunk_sizes = [1usize, 7, 13, 256, 513, 3305, 512];
                let mut ci = 0;
                loop {
                    let sz = chunk_sizes[ci % chunk_sizes.len()];
                    ci += 1;
                    let mut buf = vec![[0i16; 2]; sz];
                    let n = dec_blk.fill_frames(&mut buf);
                    by_fill.extend_from_slice(&buf[..n]);
                    if n < sz {
                        break;
                    }
                }
                assert_eq!(
                    by_fill, expected,
                    "fill_frames mismatch bps={bps} stereo={stereo}"
                );
            }
        }
    }

    #[test]
    fn adpcm_clamping_and_truncation() {
        // Construct a 4-bit mono stream that drives sample to i16::MAX then i16::MIN
        // and exercises step_index clamping at both 0 and 88.
        let mut bits = Vec::new();
        let push = |bits: &mut Vec<u8>, val: u32, count: u8| {
            for shift in (0..count).rev() {
                bits.push(((val >> shift) & 1) as u8);
            }
        };
        push(&mut bits, 2, 2); // 4-bit
        push(&mut bits, u32::from(32000i16 as u16), 16);
        push(&mut bits, 63, 6);
        for _ in 0..40 {
            push(&mut bits, 0b0111, 4); // +max delta, drives sample -> i16::MAX, idx -> 88
        }
        for _ in 0..40 {
            push(&mut bits, 0b1111, 4); // -max delta, drives sample -> i16::MIN
        }
        for _ in 0..100 {
            push(&mut bits, 0b0000, 4); // -1 index step repeatedly, drives idx -> 0
        }
        let mut bytes = vec![0u8; bits.len().div_ceil(8)];
        for (i, &b) in bits.iter().enumerate() {
            bytes[i / 8] |= b << (7 - (i % 8));
        }

        let expected = ref_decode_adpcm(&bytes, false);
        assert!(expected.iter().any(|&[l, _]| l == i16::MAX));
        assert!(expected.iter().any(|&[l, _]| l == i16::MIN));

        let mut dec = AdpcmDecoder::new(Cursor::new(bytes.clone()), false, 44100).unwrap();
        let mut buf = vec![[0i16; 2]; expected.len() + 16];
        let n = dec.fill_frames(&mut buf);
        assert_eq!(&buf[..n], expected.as_slice());

        // Truncated stereo stream ending mid-header and mid-frame
        let stereo_data = encode_adpcm(4, 20, true, 999);
        for cut in [1usize, 3, 5, 6, 7, 11] {
            let sliced = &stereo_data[..cut];
            let exp_cut = ref_decode_adpcm(sliced, true);
            let mut d1 = AdpcmDecoder::new(Cursor::new(sliced), true, 44100).unwrap();
            let mut out = vec![[0i16; 2]; 64];
            let got = d1.fill_frames(&mut out);
            assert_eq!(&out[..got], exp_cut.as_slice(), "truncated cut={cut}");
        }
    }

    #[test]
    fn adpcm_reset_and_seek_across_block_boundary() {
        let data = encode_adpcm(4, 4200, true, 42);
        let expected = ref_decode_adpcm(&data, true);
        let mut dec = AdpcmDecoder::new(Cursor::new(data), true, 44100).unwrap();

        dec.seek_to_sample_frame(4100);
        assert_eq!(dec.next(), Some(expected[4100]));
        assert_eq!(dec.next(), Some(expected[4101]));

        dec.reset();
        let mut head = [[0i16; 2]; 16];
        assert_eq!(dec.fill_frames(&mut head), 16);
        assert_eq!(&head[..], &expected[..16]);
    }
}
